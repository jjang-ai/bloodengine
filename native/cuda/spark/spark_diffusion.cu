/*
 * spark_diffusion.cu — Native Multi-Quant Omnimodal Diffusion Engine (CUDA / GB10 & Blackwell).
 *
 * Implements clean-room native C++17 / CUDA / cuBLASLt pipelines for:
 *   1. FLUX.2-Klein-4B Image Generation (`txt2img`) & Reference-Conditioned Image Editing (`edit`)
 *      - 27-layer Qwen3 Text Encoder (`[9, 18, 27]` layer taps -> `[L_txt, 7680]`)
 *      - 5 Double-Stream + 20 Single-Stream Parallel MMDiT Blocks (`dim=3072, heads=24, hd=128`)
 *      - 4D Complex RoPE (`axes=(32,32,32,32), theta=2000`, `T=10` reference image conditioning)
 *      - Full `AutoencoderKLFlux2` 2D VAE Encoder (for `edit`) & Decoder (`OHWI`/`OIHW` + 4-bit/BF16 mid-attn)
 *      - Native execution across MFLUX-Q4 (4-bit gs=64), MFLUX-Q8 (8-bit gs=64),
 *        TorchAO FP8 E4M3, TorchAO INT8, and BF16/F32
 *   2. Wan 2.1 T2V 1.3B Multi-Frame Video Generation (`txt2vid`)
 *      - Native 24-layer UMT5-XXL FP8 Text Encoder (`d_model=4096, 64 heads, 32-bucket relative bias`)
 *      - 30-block `WanTransformer3DModel` (`dim=1536, heads=12, hd=128, ffn=8960`, 3D RoPE `(44,42,42)`)
 *      - Full `WanVAE3D` 3D Causal Video VAE (`OITWH` causal 3D convs + frame-0-preserving `upsample3d`)
 *      - Native execution across BF16, FP8 E4M3, Symmetric INT8 (W8A16), and MFLUX-Q4 (4-bit gs=64)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if defined(BE_HAS_CUBLASLT)
#include <cublasLt.h>
#endif
#include "be_quant_math.cuh"
#include "spark_magi2.cuh"

#include <dirent.h>
#include <dlfcn.h>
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

namespace {

/* ============================================================================
 * 1. Portable Deterministic SplitMix64 + Box-Muller RNG & Host Conversion
 * ============================================================================ */
struct DetRng {
    uint64_t state;
    explicit DetRng(uint64_t seed) : state(seed ? seed : 42ULL) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_u01() {
        return ((next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    void fill_randn(float* dst, size_t n) {
        for (size_t i = 0; i < n; i += 2) {
            double u1 = next_u01();
            double u2 = next_u01();
            double r = std::sqrt(-2.0 * std::log(u1));
            double th = 6.28318530717958647692 * u2;
            dst[i] = static_cast<float>(r * std::cos(th));
            if (i + 1 < n) dst[i + 1] = static_cast<float>(r * std::sin(th));
        }
    }
};

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float host_fp16_to_f32(uint16_t h) {
    __half hv;
    std::memcpy(&hv, &h, 2);
    return __half2float(hv);
}

static inline float host_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24;
    uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    uint32_t m = static_cast<uint32_t>(b) & 0x07u;
    float out = 0.0f;
    if (e == 0u) {
        if (m == 0u) {
            std::memcpy(&out, &s, 4);
            return out;
        }
        uint32_t one = s | 0x3F800000u;
        std::memcpy(&out, &one, 4);
        return out * (static_cast<float>(m) * (1.0f / 512.0f));
    }
    if (e == 15u && m == 7u) return 0.0f;
    uint32_t f = s | ((e + 120u) << 23) | (m << 20);
    std::memcpy(&out, &f, 4);
    return out;
}

static inline uint8_t host_f32_to_fp8_e4m3(float v) {
    if (!std::isfinite(v) || v == 0.0f) return 0u;
    uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
    float a = std::min(std::fabs(v), 448.0f);
    if (a < (1.0f / 512.0f)) return sign;
    if (a < (1.0f / 64.0f)) {
        int m = static_cast<int>(std::lround(a * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | (1u << 3));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    int exp2 = 0;
    float frac = std::frexp(a, &exp2); /* a = frac * 2^exp2, frac in [0.5, 1) */
    int e = exp2 - 1 + 7;
    int m = static_cast<int>(std::lround((frac * 2.0f - 1.0f) * 8.0f));
    if (m >= 8) { m = 0; ++e; }
    if (e <= 0) return sign;
    if (e > 15 || (e == 15 && m >= 7)) return static_cast<uint8_t>(sign | (15u << 3) | 6u);
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3) | static_cast<uint8_t>(m));
}

static float host_elem_to_f32(const uint8_t* raw, const std::string& dt, size_t i) {
    if (dt == "F32") {
        float v = 0.0f;
        std::memcpy(&v, raw + i * 4, 4);
        return v;
    }
    if (dt == "BF16") {
        uint16_t b = 0;
        std::memcpy(&b, raw + i * 2, 2);
        return host_bf16_to_f32(b);
    }
    if (dt == "F16") {
        uint16_t h = 0;
        std::memcpy(&h, raw + i * 2, 2);
        return host_fp16_to_f32(h);
    }
    if (dt == "F8_E4M3") return host_fp8_e4m3_to_f32(raw[i]);
    if (dt == "I8") return static_cast<float>(reinterpret_cast<const int8_t*>(raw)[i]);
    return 0.0f;
}

/* ============================================================================
 * 2. Minimal Safetensors JSON Reader & Multi-Shard File Store
 * ============================================================================ */
struct JVal {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;
    const JVal* get(const std::string& k) const {
        if (kind != Obj) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    std::string get_str(const std::string& k, const std::string& d = "") const {
        const JVal* v = get(k);
        return (v && v->kind == Str) ? v->str : d;
    }
};

struct JsonParser {
    const char* s;
    size_t len;
    size_t pos = 0;
    void ws() { while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos; }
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
    bool pval(JVal& v) {
        ws();
        if (pos >= len) return false;
        char c = s[pos];
        if (c == '"') { v.kind = JVal::Str; return pstr(v.str); }
        if (c == '{') {
            v.kind = JVal::Obj;
            ++pos;
            ws();
            if (pos < len && s[pos] == '}') { ++pos; return true; }
            while (pos < len) {
                ws();
                std::string k;
                if (!pstr(k)) return false;
                ws();
                if (pos >= len || s[pos] != ':') return false;
                ++pos;
                JVal ch;
                if (!pval(ch)) return false;
                v.obj[std::move(k)] = std::move(ch);
                ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.kind = JVal::Arr;
            ++pos;
            ws();
            if (pos < len && s[pos] == ']') { ++pos; return true; }
            while (pos < len) {
                JVal ch;
                if (!pval(ch)) return false;
                v.arr.push_back(std::move(ch));
                ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && pos + 4 <= len && std::memcmp(s + pos, "true", 4) == 0) { v.kind = JVal::Bool; v.b = true; pos += 4; return true; }
        if (c == 'f' && pos + 5 <= len && std::memcmp(s + pos, "false", 5) == 0) { v.kind = JVal::Bool; v.b = false; pos += 5; return true; }
        if (c == 'n' && pos + 4 <= len && std::memcmp(s + pos, "null", 4) == 0) { v.kind = JVal::Null; pos += 4; return true; }
        char* ep = nullptr;
        v.num = std::strtod(s + pos, &ep);
        if (ep == s + pos) return false;
        v.kind = JVal::Num;
        pos = static_cast<size_t>(ep - s);
        return true;
    }
};

struct TensorEntry {
    std::string file;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off = 0;
    uint64_t len = 0;
};

struct SafetensorStore {
    std::unordered_map<std::string, TensorEntry> map;
    mutable std::unordered_map<std::string, int> fds;

    ~SafetensorStore() {
        for (auto& kv : fds) {
            if (kv.second >= 0) {
#if defined(__linux__)
                (void)posix_fadvise(kv.second, 0, 0, POSIX_FADV_DONTNEED);
#endif
                close(kv.second);
            }
        }
    }

    bool index_file(const std::string& fp) {
        FILE* f = std::fopen(fp.c_str(), "rb");
        if (!f) return false;
        uint64_t hlen = 0;
        if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (128ULL << 20)) { std::fclose(f); return false; }
        std::string htxt(hlen, '\0');
        if (std::fread(htxt.data(), 1, hlen, f) != hlen) { std::fclose(f); return false; }
        std::fclose(f);
        JVal hdr;
        JsonParser jp{ htxt.data(), htxt.size(), 0 };
        if (!jp.pval(hdr) || hdr.kind != JVal::Obj) return false;
        uint64_t base = 8ULL + hlen;
        for (const auto& kv : hdr.obj) {
            if (kv.first == "__metadata__" || kv.second.kind != JVal::Obj) continue;
            TensorEntry te;
            te.file = fp;
            te.dtype = kv.second.get_str("dtype");
            if (const JVal* sh = kv.second.get("shape")) {
                for (const auto& x : sh->arr) te.shape.push_back(static_cast<uint64_t>(std::llround(x.num)));
            }
            if (const JVal* ofs = kv.second.get("data_offsets")) {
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

    bool index_path(const std::string& path) {
        struct stat st{};
        if (stat(path.c_str(), &st) != 0) return false;
        if (S_ISREG(st.st_mode)) return index_file(path);
        if (!S_ISDIR(st.st_mode)) return false;
        std::vector<std::string> files;
        DIR* d = opendir(path.c_str());
        if (!d) return false;
        while (struct dirent* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") files.push_back(path + "/" + n);
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        if (files.empty()) return false;
        for (const auto& fp : files) if (!index_file(fp)) return false;
        return true;
    }

    bool has(const std::string& k) const { return map.find(k) != map.end(); }
    const TensorEntry* get(const std::string& k) const {
        auto it = map.find(k);
        return (it == map.end()) ? nullptr : &it->second;
    }

    bool read_raw(const TensorEntry& te, std::vector<uint8_t>& out) const {
        out.resize(te.len);
        if (te.len == 0) return true;
        auto it = fds.find(te.file);
        if (it == fds.end()) {
            int fd = open(te.file.c_str(), O_RDONLY);
            if (fd < 0) return false;
            it = fds.emplace(te.file, fd).first;
        }
        int fd = it->second;
        size_t done = 0;
        while (done < te.len) {
            ssize_t n = pread(fd, out.data() + done, te.len - done, static_cast<off_t>(te.off + done));
            if (n <= 0) return false;
            done += static_cast<size_t>(n);
        }
        return true;
    }
};

/* ============================================================================
 * 3. CUDA Kernels for Multi-Quant Dequant, GEMV/GEMM, Norms, RoPE, SDPA & Conv
 * ============================================================================ */
using bloodengine::cuda_math::be_launch_pdl;
using bloodengine::cuda_math::load_u32_l1_noalloc;
/* Explicit non-volatile streaming weight load helper for quantized FLUX.2 / Wan 2.2 DiT decode paths */
static __device__ __forceinline__ uint4 diff_ldg128_na(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint4 out;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(p));
    return out;
#else
    return __ldg(p);
#endif
}

/* Fused B=1..4 CFG / Multi-Image DiT Velocity Guidance Blend (`v_out[b] = v_uncond[b] + cfg_scale * (v_cond[b] - v_uncond[b])`) */
static __global__ __launch_bounds__(256, 4) void k_diff_cfg_batch_blend(
    const float* __restrict__ v_uncond,
    const float* __restrict__ v_cond,
    float*       __restrict__ v_out,
    float cfg_scale,
    uint32_t cfg_batch,
    size_t elems_per_item)
{
    const size_t total = static_cast<size_t>(cfg_batch) * elems_per_item;
    const size_t i = static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x;
    if (i < total) {
        const float vu = __ldg(&v_uncond[i]);
        const float vc = __ldg(&v_cond[i]);
        v_out[i] = fmaf(cfg_scale, vc - vu, vu);
    }
}

/* Coalesced L1::no_allocate MXFP4 quantized DiT decode kernel (`M = 1..16`, non-volatile LDG.128) */
static __global__ __launch_bounds__(256, 2) void k_diff_gemv_mxfp4_na(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_ue8m0,
    const float*   __restrict__ x,
    float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 8u + warp;
    if (row >= N || (K & 31u) != 0u) return;

    const uint32_t g32_cnt = K >> 5u;
    const uint4* wr4 = reinterpret_cast<const uint4*>(w_fp4 + static_cast<size_t>(row) * (K >> 1u));
    const uint8_t* sr = w_ue8m0 + static_cast<size_t>(row) * g32_cnt;

    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = x + static_cast<size_t>(m) * K;
        float acc = 0.0f;
        for (uint32_t g = lane; g < g32_cnt; g += 32u) {
            const uint8_t eb = __ldg(&sr[g]);
            const float sc = (eb == 0xFFu) ? 0.0f : __uint_as_float(eb == 0u ? 0x00400000u : (static_cast<uint32_t>(eb) << 23u));
            const uint4 pk = diff_ldg128_na(wr4 + g);
            const uint32_t words[4] = { pk.x, pk.y, pk.z, pk.w };
            const uint32_t k0 = g << 5u;
            #pragma unroll
            for (uint32_t wi = 0u; wi < 4u; ++wi) {
                const uint32_t w32 = words[wi];
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(xm + k0 + wi * 8u));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(xm + k0 + wi * 8u + 4u));
                auto e2m1 = [](uint32_t nib) -> float {
                    const uint32_t e = (nib >> 1u) & 3u;
                    const uint32_t m = nib & 1u;
                    const float mag = (e == 0u) ? (m ? 0.5f : 0.0f)
                                    : (static_cast<float>(2u + m) * static_cast<float>(1u << (e - 1u)) * 0.5f);
                    return (nib & 8u) ? -mag : mag;
                };
                float d = fmaf(e2m1((w32 >>  0u) & 15u), x0.x,
                          fmaf(e2m1((w32 >>  4u) & 15u), x0.y,
                          fmaf(e2m1((w32 >>  8u) & 15u), x0.z, e2m1((w32 >> 12u) & 15u) * x0.w)));
                d = fmaf(e2m1((w32 >> 16u) & 15u), x1.x,
                    fmaf(e2m1((w32 >> 20u) & 15u), x1.y,
                    fmaf(e2m1((w32 >> 24u) & 15u), x1.z, fmaf(e2m1((w32 >> 28u) & 15u), x1.w, d))));
                acc = fmaf(d, sc, acc);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0u) y[static_cast<size_t>(m) * N + row] = acc;
    }
}

using bloodengine::cuda_math::load_u4_l1_noalloc;

static inline bool diffusion_pdl_enabled() {
    static const bool enabled = []() {
        if (const char* no_pdl = std::getenv("BE_NO_PDL"); no_pdl != nullptr && no_pdl[0] != '\0' && no_pdl[0] != '0') {
            return false;
        }
        int dev = 0;
        int major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            return false;
        }
        if (const char* env = std::getenv("BE_DIFFUSION_PDL"); env != nullptr && env[0] != '\0') {
            return (env[0] != '0') && (major >= 9);
        }
        return major >= 12;
    }();
    return enabled;
}

static __device__ __forceinline__ float4 diff_ld_f4_stream(const float* base, size_t idx4) {
    const uint4 u = load_u4_l1_noalloc(reinterpret_cast<const uint4*>(base), idx4);
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                       __uint_as_float(u.z), __uint_as_float(u.w));
}

static __device__ __forceinline__ uint4 diff_ld_u4_ef(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm("ld.global.nc.L1::evict_first.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

static __device__ __forceinline__ uint32_t diff_ld_u32_ef(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::evict_first.u32 %0, [%1];\n" : "=r"(v) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<const uint32_t*>(ptr));
#endif
}

static __device__ __forceinline__ float4 diff_ld_f4_ef(const float* base, size_t idx4) {
    const uint4 u = diff_ld_u4_ef(base + (idx4 << 2u));
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y),
                       __uint_as_float(u.z), __uint_as_float(u.w));
}

static __device__ __forceinline__ void diff_st_f4_cs(float* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    *reinterpret_cast<float4*>(ptr) = v;
#endif
}

static __device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

static __device__ __forceinline__ float dev_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t s = (static_cast<uint32_t>(b) & 0x80u) << 24;
    uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
    uint32_t m = static_cast<uint32_t>(b) & 0x07u;
    if (e == 0u) return (m == 0u) ? __uint_as_float(s) : (__uint_as_float(s | 0x3F800000u) * (static_cast<float>(m) * (1.0f / 512.0f)));
    if (e == 15u && m == 7u) return 0.0f;
    return __uint_as_float(s | ((e + 120u) << 23) | (m << 20));
}

static __device__ __forceinline__ float dev_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float dev_gelu_tanh(float x) {
    float inner = fminf(fmaxf(0.7978845608f * (x + 0.044715f * x * x * x), -15.0f), 15.0f);
    return 0.5f * x * (1.0f + tanhf(inner));
}

static __device__ __forceinline__ uint4 pack_affine4_u32_to_bf16_u4(uint32_t w, float sc, float bi) {
    using bloodengine::cuda_math::pack_bf16x2_u32;
    uint4 out;
    out.x = pack_bf16x2_u32(fmaf(static_cast<float>(w & 15u), sc, bi),
                            fmaf(static_cast<float>((w >> 4u) & 15u), sc, bi));
    out.y = pack_bf16x2_u32(fmaf(static_cast<float>((w >> 8u) & 15u), sc, bi),
                            fmaf(static_cast<float>((w >> 12u) & 15u), sc, bi));
    out.z = pack_bf16x2_u32(fmaf(static_cast<float>((w >> 16u) & 15u), sc, bi),
                            fmaf(static_cast<float>((w >> 20u) & 15u), sc, bi));
    out.w = pack_bf16x2_u32(fmaf(static_cast<float>((w >> 24u) & 15u), sc, bi),
                            fmaf(static_cast<float>((w >> 28u) & 15u), sc, bi));
    return out;
}

static __device__ __forceinline__ uint2 pack_affine8_u32_to_bf16_u2(uint32_t w, float sc, float bi) {
    using bloodengine::cuda_math::pack_bf16x2_u32;
    uint2 out;
    out.x = pack_bf16x2_u32(fmaf(static_cast<float>(w & 255u), sc, bi),
                            fmaf(static_cast<float>((w >> 8u) & 255u), sc, bi));
    out.y = pack_bf16x2_u32(fmaf(static_cast<float>((w >> 16u) & 255u), sc, bi),
                            fmaf(static_cast<float>((w >> 24u) & 255u), sc, bi));
    return out;
}

static __device__ __forceinline__ uint2 pack_fp8_u32_to_bf16_u2(uint32_t w, float sc) {
    using bloodengine::cuda_math::pack_bf16x2_u32;
    uint2 out;
    out.x = pack_bf16x2_u32(dev_fp8_e4m3_to_f32(static_cast<uint8_t>(w & 255u)) * sc,
                            dev_fp8_e4m3_to_f32(static_cast<uint8_t>((w >> 8u) & 255u)) * sc);
    out.y = pack_bf16x2_u32(dev_fp8_e4m3_to_f32(static_cast<uint8_t>((w >> 16u) & 255u)) * sc,
                            dev_fp8_e4m3_to_f32(static_cast<uint8_t>((w >> 24u) & 255u)) * sc);
    return out;
}

static __device__ __forceinline__ uint2 pack_int8_u32_to_bf16_u2(uint32_t w, float sc) {
    using bloodengine::cuda_math::pack_bf16x2_u32;
    uint2 out;
    out.x = pack_bf16x2_u32(static_cast<float>(static_cast<int8_t>(w & 255u)) * sc,
                            static_cast<float>(static_cast<int8_t>((w >> 8u) & 255u)) * sc);
    out.y = pack_bf16x2_u32(static_cast<float>(static_cast<int8_t>((w >> 16u) & 255u)) * sc,
                            static_cast<float>(static_cast<int8_t>((w >> 24u) & 255u)) * sc);
    return out;
}

static __device__ __forceinline__ float dot_fp8_u32_f4(uint32_t w, float sc, float4 xv, float acc) {
    acc = fmaf(dev_fp8_e4m3_to_f32(static_cast<uint8_t>(w & 255u)) * sc, xv.x, acc);
    acc = fmaf(dev_fp8_e4m3_to_f32(static_cast<uint8_t>((w >> 8u) & 255u)) * sc, xv.y, acc);
    acc = fmaf(dev_fp8_e4m3_to_f32(static_cast<uint8_t>((w >> 16u) & 255u)) * sc, xv.z, acc);
    acc = fmaf(dev_fp8_e4m3_to_f32(static_cast<uint8_t>((w >> 24u) & 255u)) * sc, xv.w, acc);
    return acc;
}

static __device__ __forceinline__ float dot_int8_u32_f4(uint32_t w, float sc, float4 xv, float acc) {
    acc = fmaf(static_cast<float>(static_cast<int8_t>(w & 255u)) * sc, xv.x, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8u) & 255u)) * sc, xv.y, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16u) & 255u)) * sc, xv.z, acc);
    acc = fmaf(static_cast<float>(static_cast<int8_t>((w >> 24u) & 255u)) * sc, xv.w, acc);
    return acc;
}

static __device__ __forceinline__ float dot_affine4_u32_f4x2(
    uint32_t w, float sc, float bi, float4 x0, float4 x1, float acc)
{
    acc = fmaf(fmaf(static_cast<float>(w & 15u), sc, bi), x0.x, acc);
    acc = fmaf(fmaf(static_cast<float>((w >> 4u) & 15u), sc, bi), x0.y, acc);
    acc = fmaf(fmaf(static_cast<float>((w >> 8u) & 15u), sc, bi), x0.z, acc);
    acc = fmaf(fmaf(static_cast<float>((w >> 12u) & 15u), sc, bi), x0.w, acc);
    acc = fmaf(fmaf(static_cast<float>((w >> 16u) & 15u), sc, bi), x1.x, acc);
    acc = fmaf(fmaf(static_cast<float>((w >> 20u) & 15u), sc, bi), x1.y, acc);
    acc = fmaf(fmaf(static_cast<float>((w >> 24u) & 15u), sc, bi), x1.z, acc);
    acc = fmaf(fmaf(static_cast<float>((w >> 28u) & 15u), sc, bi), x1.w, acc);
    return acc;
}

static __device__ __forceinline__ float dot_affine8_u32_f4(
    uint32_t w, float sc, float bi, float4 xv, float acc)
{
    acc = fmaf(fmaf(static_cast<float>(w & 255u), sc, bi), xv.x, acc);
    acc = fmaf(fmaf(static_cast<float>((w >> 8u) & 255u), sc, bi), xv.y, acc);
    acc = fmaf(fmaf(static_cast<float>((w >> 16u) & 255u), sc, bi), xv.z, acc);
    acc = fmaf(fmaf(static_cast<float>((w >> 24u) & 255u), sc, bi), xv.w, acc);
    return acc;
}

enum WeightKind : uint32_t {
    WK_NONE   = 0,
    WK_BF16   = 1, /* uint16_t [N, K] */
    WK_F32    = 2, /* float    [N, K] */
    WK_AFFINE = 3, /* uint32_t [N, wpr], BF16 scales [N, K/gs], BF16 biases [N, K/gs] (4b/8b) */
    WK_FP8    = 4, /* uint8_t  [N, K] + float row_scale [N] */
    WK_INT8   = 5, /* int8_t   [N, K] + float row_scale [N] */
    WK_MXFP4  = 6, /* uint8_t  [N, (K+1)/2] E2M1 + uint8_t [N, (K+31)/32] UE8M0 g32 */
};

static inline uint8_t host_ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 1u;
    uint32_t bits = 0u;
    std::memcpy(&bits, &val, 4);
    int exp = static_cast<int>((bits >> 23u) & 0xFFu) - 127;
    int mant = static_cast<int>(bits & ((1u << 23u) - 1u));
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

static inline float host_decode_ue8m0_f32(uint8_t e) {
    if (e == 255u) return 0.0f;
    uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u);
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

static inline uint8_t host_f32_to_e2m1_nib(float x) {
    uint8_t s = (x < 0.0f) ? 8u : 0u;
    float a = std::fabs(x);
    uint8_t m = (a <= 0.25f) ? 0u : (a < 0.75f) ? 1u : (a <= 1.25f) ? 2u :
                (a < 1.75f) ? 3u : (a <= 2.50f) ? 4u : (a < 3.50f) ? 5u :
                (a <= 5.00f) ? 6u : 7u;
    return static_cast<uint8_t>(s | m);
}

static inline void host_quant_f32_to_mxfp4_matrix(
    const float* src, uint32_t N, uint32_t K,
    std::vector<uint8_t>& out_pk, std::vector<uint8_t>& out_sc)
{
    const uint32_t w_row_bytes = (K + 1u) >> 1u;
    const uint32_t s_row_bytes = (K + 31u) >> 5u;
    out_pk.assign(static_cast<size_t>(N) * w_row_bytes, 0u);
    out_sc.assign(static_cast<size_t>(N) * s_row_bytes, 127u);
    for (uint32_t r = 0u; r < N; ++r) {
        const float* row = src + static_cast<size_t>(r) * K;
        uint8_t* dpk = out_pk.data() + static_cast<size_t>(r) * w_row_bytes;
        uint8_t* dsc = out_sc.data() + static_cast<size_t>(r) * s_row_bytes;
        for (uint32_t kb = 0u; kb < s_row_bytes; ++kb) {
            const uint32_t c0 = kb << 5u;
            const uint32_t c1 = std::min(K, c0 + 32u);
            float amax = 0.0f;
            for (uint32_t c = c0; c < c1; ++c) amax = std::max(amax, std::fabs(row[c]));
            const uint8_t e = (amax > 0.0f) ? host_ceil_pow2_ue8m0(amax * (1.0f / 6.0f)) : 127u;
            dsc[kb] = e;
            const float sc = host_decode_ue8m0_f32(e);
            const float inv = (amax > 0.0f && sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (uint32_t c = c0; c < c1; c += 2u) {
                const uint8_t q0 = host_f32_to_e2m1_nib(row[c] * inv);
                const uint8_t q1 = (c + 1u < c1) ? host_f32_to_e2m1_nib(row[c + 1u] * inv) : 0u;
                dpk[c >> 1u] = static_cast<uint8_t>(q0 | (q1 << 4u));
            }
        }
    }
}

static __device__ __forceinline__ int diff_swz64_u4(int r, int c16) {
    return c16 ^ ((r >> 1) & 3);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
static __device__ __forceinline__ void diff_ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p)
{
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
#endif

/* Zero-SMEM F32 [M, K] -> OCP MXFP4 (E2M1 [M, K_pad/2] + UE8M0 g32 [M, K_pad/32]), K_pad = align128(K). */
static __global__ __launch_bounds__(256, 4) void k_diff_f32_to_mxfp4_pdl(
    const float* __restrict__ x,
    uint8_t*     __restrict__ x_fp4,
    uint8_t*     __restrict__ x_sc,
    uint32_t M, uint32_t K, uint32_t K_pad)
{
    BE_PDL_ENTRY();
    const size_t warp_g = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_blk128 = K_pad >> 7u;
    const size_t tot_blks = static_cast<size_t>(M) * n_blk128;
    if (warp_g < tot_blks) {
        const uint32_t row = static_cast<uint32_t>(warp_g / n_blk128);
        const uint32_t blk = static_cast<uint32_t>(warp_g - static_cast<size_t>(row) * n_blk128);
        const uint32_t c0  = (blk << 7u) + (lane << 2u);
        const float* xr = x + static_cast<size_t>(row) * K;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        const bool fast4 = ((K & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL);
        if (fast4 && (c0 + 3u < K)) {
            const float4 fv = diff_ld_f4_stream(xr, c0 >> 2u);
            v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
        } else {
            if (c0 + 0u < K) v0 = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(xr), c0 + 0u));
            if (c0 + 1u < K) v1 = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(xr), c0 + 1u));
            if (c0 + 2u < K) v2 = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(xr), c0 + 2u));
            if (c0 + 3u < K) v3 = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(xr), c0 + 3u));
        }
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

        const uint8_t e = (amax > 0.0f) ? bloodengine::cuda_math::ceil_pow2_ue8m0(amax * (1.0f / 6.0f)) : 127u;
        const float sc = bloodengine::cuda_math::decode_ue8m0_f32(e);
        const float inv = (amax > 0.0f && sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint32_t pk16 =
            bloodengine::cuda_math::cvt_f32x2_e2m1x2(v0 * inv, v1 * inv) |
            (bloodengine::cuda_math::cvt_f32x2_e2m1x2(v2 * inv, v3 * inv) << 8u);
        const uint32_t pk16_hi = __shfl_xor_sync(0xFFFFFFFFu, pk16, 1);
        if ((lane & 1u) == 0u) {
            const uint32_t pk32 = pk16 | (pk16_hi << 16u);
            *reinterpret_cast<uint32_t*>(x_fp4 + static_cast<size_t>(row) * (K_pad >> 1u) + (c0 >> 1u)) = pk32;
        }
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e), 0);
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e), 8);
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e), 16);
        const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e), 24);
        if (lane == 0u) {
            const uint32_t sc4 = s0 | (s1 << 8u) | (s2 << 16u) | (s3 << 24u);
            *reinterpret_cast<uint32_t*>(x_sc + static_cast<size_t>(row) * (K_pad >> 5u) + (blk << 2u)) = sc4;
        }
    }
    BE_PDL_TAIL();
}

/* Zero-expansion Native OCP MXFP4 (`OMMA.SF` m16n8k64 on sm_120a/sm_121a + HMMA BF16 register-unpack on
 * sm_100a/sm_103a) Dense DiT GEMM: Y[M, N] = X_fp4[M, K_pad/2] @ W_fp4[N, K/2]^T + bias[N].
 * Features GroupN=8 L2 weight-tile swizzle, L1::evict_first 128-bit loads, coalesced SMEM STG.128.CS
 * epilogue (prevents FP32 output writes from thrashing L2), ZERO cp.async, <= 35 KiB SMEM, 0 spills. */
template <int BM, int BN>
static __device__ __forceinline__ void diff_mxfp4_tc_gemm_body(
    const uint8_t* __restrict__ x_fp4, /* [M, K_pad/2] */
    const uint8_t* __restrict__ x_sc,  /* [M, K_pad/32] UE8M0 */
    const uint8_t* __restrict__ w_fp4, /* [N, (K+1)/2] */
    const uint8_t* __restrict__ w_sc,  /* [N, (K+31)/32] UE8M0 */
    const float*   __restrict__ bias,  /* [N] nullable */
    float*         __restrict__ y,     /* [M, N] */
    uint32_t M, uint32_t N, uint32_t K, uint32_t K_pad)
{
    BE_PDL_ENTRY();
    constexpr int BK_BYTES = 64;
    constexpr int WM_WARPS = 4;
    constexpr int WN_WARPS = 2;
    constexpr int WM_ROWS  = BM / WM_WARPS; /* 32 (BM=128) or 16 (BM=64) */
    constexpr int M_ITERS  = WM_ROWS / 16;  /* 2 or 1 */
    constexpr int WN_COLS  = BN / WN_WARPS; /* 64 */
    constexpr int WN_N8    = WN_COLS / 8;   /* 8 */

    __shared__ __align__(16) union {
        struct {
            uint8_t  s_x[2][BM][BK_BYTES];
            uint8_t  s_w[2][BN][BK_BYTES];
            uint32_t sA_sc[2][BM];
            uint32_t sB_sc[2][BN];
        } k;
        float epi[64][BN]; /* 32 KiB reused epilogue buffer for coalesced STG.128.CS */
    } sm;

    /* L2-friendly CTA swizzle (groups of 8 N-tiles swept along M to pin W tiles in L2) */
    constexpr int kGroupN = 8;
    const int num_m   = static_cast<int>(gridDim.y);
    const int num_n   = static_cast<int>(gridDim.x);
    const int pid     = static_cast<int>(blockIdx.y) * num_n + static_cast<int>(blockIdx.x);
    const int grp_sz  = kGroupN * num_m;
    const int grp_id  = pid / grp_sz;
    const int first_n = grp_id * kGroupN;
    const int grp_n   = min(num_n - first_n, kGroupN);
    const int rem     = pid - grp_id * grp_sz;
    const int tile_n  = first_n + (rem % grp_n);
    const int tile_m  = rem / grp_n;
    const int m0      = tile_m * BM;
    const int n0      = tile_n * BN;

    if (m0 < static_cast<int>(M) && n0 < static_cast<int>(N) && K > 0u) {
        const int tid  = static_cast<int>(threadIdx.x);
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wm   = warp >> 1;
        const int wn   = warp & 1;
        const int g    = lane >> 2;
        const int t    = lane & 3;
        const int la_row  = lane & 15;
        const int la_half = lane >> 4;
        const int lb_row  = lane & 7;
        const int lb_half = (lane >> 3) & 1;
        const int lb_pair = lane >> 4;

        const int cnt_m = min(BM, static_cast<int>(M) - m0);
        const int cnt_n = min(BN, static_cast<int>(N) - n0);
        const int w_row_bytes = static_cast<int>((K + 1u) >> 1u);
        const int s_row_bytes = static_cast<int>((K + 31u) >> 5u);
        const int x_row_bytes = static_cast<int>(K_pad >> 1u);
        const int x_sc_bytes  = static_cast<int>(K_pad >> 5u);
        const bool w_fast16   = ((K & 127u) == 0u) &&
                                ((reinterpret_cast<uintptr_t>(w_fp4) & 15ULL) == 0ULL) &&
                                ((reinterpret_cast<uintptr_t>(w_sc) & 3ULL) == 0ULL);
        const bool full_fast  = w_fast16 && (cnt_m == BM) && (cnt_n == BN);

        auto mma_ks = [&](int ks_idx, int st, float acc[M_ITERS][WN_N8][4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
            const uint32_t sa0 = (t < 2) ? sm.k.sA_sc[st][wm * WM_ROWS + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
            uint32_t a0_0, a0_1, a0_2, a0_3;
            const int ar0 = wm * WM_ROWS + la_row;
            diff_ldmatrix_x4_b16(a0_0, a0_1, a0_2, a0_3,
                                 &sm.k.s_x[st][ar0][diff_swz64_u4(ar0, ks_idx * 2 + la_half) * 16]);
            bool do_m1 = false;
            uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
            uint32_t sa1 = 0x7F7F7F7Fu;
            if constexpr (M_ITERS > 1) {
                do_m1 = (wm * WM_ROWS + 16 < cnt_m);
                if (do_m1) {
                    sa1 = (t < 2) ? sm.k.sA_sc[st][wm * WM_ROWS + 16 + (t & 1) * 8 + g] : 0x7F7F7F7Fu;
                    const int ar1 = ar0 + 16;
                    diff_ldmatrix_x4_b16(a1_0, a1_1, a1_2, a1_3,
                                         &sm.k.s_x[st][ar1][diff_swz64_u4(ar1, ks_idx * 2 + la_half) * 16]);
                }
            }
            constexpr int N_PAIRS = WN_N8 / 2;
            #pragma unroll
            for (int np = 0; np < N_PAIRS; ++np) {
                const int br_base = wn * WN_COLS + np * 16;
                const int br      = br_base + lb_pair * 8 + lb_row;
                uint32_t b0, b1, b2, b3;
                diff_ldmatrix_x4_b16(b0, b1, b2, b3,
                                     &sm.k.s_w[st][br][diff_swz64_u4(br, ks_idx * 2 + lb_half) * 16]);
                const uint32_t sb0 = sm.k.sB_sc[st][br_base + g];
                const uint32_t sb1 = sm.k.sB_sc[st][br_base + 8 + g];
                if (ks_idx == 0) {
                    bloodengine::cuda_math::mma_mxfp4_m16n8k64_sf<0, 0, 0, 0>(
                        acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                        a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, sb0);
                    bloodengine::cuda_math::mma_mxfp4_m16n8k64_sf<0, 0, 0, 0>(
                        acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                        a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, sb1);
                    if constexpr (M_ITERS > 1) {
                        if (do_m1) {
                            bloodengine::cuda_math::mma_mxfp4_m16n8k64_sf<0, 0, 0, 0>(
                                acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, sb0);
                            bloodengine::cuda_math::mma_mxfp4_m16n8k64_sf<0, 0, 0, 0>(
                                acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, sb1);
                        }
                    }
                } else {
                    bloodengine::cuda_math::mma_mxfp4_m16n8k64_sf<2, 0, 2, 0>(
                        acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3],
                        a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, sb0);
                    bloodengine::cuda_math::mma_mxfp4_m16n8k64_sf<2, 0, 2, 0>(
                        acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3],
                        a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, sb1);
                    if constexpr (M_ITERS > 1) {
                        if (do_m1) {
                            bloodengine::cuda_math::mma_mxfp4_m16n8k64_sf<2, 0, 2, 0>(
                                acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3],
                                a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, sb0);
                            bloodengine::cuda_math::mma_mxfp4_m16n8k64_sf<2, 0, 2, 0>(
                                acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3],
                                a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, sb1);
                        }
                    }
                }
            }
#else
            /* sm_100a / sm_103a zero-expansion register-unpack HMMA BF16 fallback (0 spills) */
            auto read_swz = [](const uint8_t row_buf[BK_BYTES], int row_idx, int byte_idx) -> uint8_t {
                const int c16 = byte_idx >> 4;
                const int swc = diff_swz64_u4(row_idx, c16);
                return row_buf[swc * 16 + (byte_idx & 15)];
            };
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * WM_ROWS + mi * 16 >= cnt_m) continue;
                const int ar0 = wm * WM_ROWS + mi * 16 + g;
                const int ar1 = ar0 + 8;
                const uint32_t sa_r0 = sm.k.sA_sc[st][ar0];
                const uint32_t sa_r1 = sm.k.sA_sc[st][ar1];
                #pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni) {
                    const int br = wn * WN_COLS + ni * 8 + g;
                    const uint32_t sb_r = sm.k.sB_sc[st][br];
                    #pragma unroll 1
                    for (int sub = 0; sub < 4; ++sub) {
                        const int sc_i  = ks_idx * 2 + (sub >> 1);
                        const float fa0 = bloodengine::cuda_math::decode_ue8m0_f32(static_cast<uint8_t>((sa_r0 >> (sc_i * 8)) & 0xFFu));
                        const float fa1 = bloodengine::cuda_math::decode_ue8m0_f32(static_cast<uint8_t>((sa_r1 >> (sc_i * 8)) & 0xFFu));
                        const float fb0 = bloodengine::cuda_math::decode_ue8m0_f32(static_cast<uint8_t>((sb_r  >> (sc_i * 8)) & 0xFFu));
                        const int k_b   = ks_idx * 64 + sub * 16;
                        const int b_lo  = (k_b + t * 2) >> 1;
                        const int b_hi  = (k_b + 8 + t * 2) >> 1;
                        const uint8_t xa0 = read_swz(sm.k.s_x[st][ar0], ar0, b_lo);
                        const uint8_t xa1 = read_swz(sm.k.s_x[st][ar1], ar1, b_lo);
                        const uint8_t xa2 = read_swz(sm.k.s_x[st][ar0], ar0, b_hi);
                        const uint8_t xa3 = read_swz(sm.k.s_x[st][ar1], ar1, b_hi);
                        const uint8_t xb0 = read_swz(sm.k.s_w[st][br],  br,  b_lo);
                        const uint8_t xb1 = read_swz(sm.k.s_w[st][br],  br,  b_hi);
                        bloodengine::cuda_math::mma_m16n8k16_bf16(
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            bloodengine::cuda_math::pack_bf16x2_u32(bloodengine::cuda_math::decode_e2m1_f32(xa0 & 15u) * fa0,
                                                                     bloodengine::cuda_math::decode_e2m1_f32(xa0 >> 4u) * fa0),
                            bloodengine::cuda_math::pack_bf16x2_u32(bloodengine::cuda_math::decode_e2m1_f32(xa1 & 15u) * fa1,
                                                                     bloodengine::cuda_math::decode_e2m1_f32(xa1 >> 4u) * fa1),
                            bloodengine::cuda_math::pack_bf16x2_u32(bloodengine::cuda_math::decode_e2m1_f32(xa2 & 15u) * fa0,
                                                                     bloodengine::cuda_math::decode_e2m1_f32(xa2 >> 4u) * fa0),
                            bloodengine::cuda_math::pack_bf16x2_u32(bloodengine::cuda_math::decode_e2m1_f32(xa3 & 15u) * fa1,
                                                                     bloodengine::cuda_math::decode_e2m1_f32(xa3 >> 4u) * fa1),
                            bloodengine::cuda_math::pack_bf16x2_u32(bloodengine::cuda_math::decode_e2m1_f32(xb0 & 15u) * fb0,
                                                                     bloodengine::cuda_math::decode_e2m1_f32(xb0 >> 4u) * fb0),
                            bloodengine::cuda_math::pack_bf16x2_u32(bloodengine::cuda_math::decode_e2m1_f32(xb1 & 15u) * fb0,
                                                                     bloodengine::cuda_math::decode_e2m1_f32(xb1 >> 4u) * fb0));
                    }
                }
            }
            (void)la_row; (void)la_half; (void)lb_row; (void)lb_half; (void)lb_pair;
#endif
        };

        float acc[M_ITERS][WN_N8][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
                acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;
            }
        }

        const bool do_wm = (wm * WM_ROWS < cnt_m);
        if (full_fast) {
            /* Zero-branch interior tile path (aligned K%128==0, full BMxBN tile -> 0 scalar loads, 0 spills!) */
            auto load_tile_fast = [&](int st, int k0) {
                const int kb_off = k0 >> 1;
                constexpr int TOT_X = BM * 4;
                #pragma unroll
                for (int idx = tid; idx < TOT_X; idx += 256) {
                    const int r = idx >> 2, c16 = idx & 3;
                    *reinterpret_cast<uint4*>(&sm.k.s_x[st][r][diff_swz64_u4(r, c16) * 16]) =
                        diff_ld_u4_ef(x_fp4 + static_cast<size_t>(m0 + r) * x_row_bytes + kb_off + c16 * 16);
                }
                constexpr int TOT_W = BN * 4;
                #pragma unroll
                for (int idx = tid; idx < TOT_W; idx += 256) {
                    const int r = idx >> 2, c16 = idx & 3;
                    *reinterpret_cast<uint4*>(&sm.k.s_w[st][r][diff_swz64_u4(r, c16) * 16]) =
                        diff_ld_u4_ef(w_fp4 + static_cast<size_t>(n0 + r) * w_row_bytes + kb_off + c16 * 16);
                }
                if (tid < BM) {
                    sm.k.sA_sc[st][tid] = diff_ld_u32_ef(x_sc + static_cast<size_t>(m0 + tid) * x_sc_bytes + (k0 >> 5));
                }
                if (tid < BN) {
                    sm.k.sB_sc[st][tid] = diff_ld_u32_ef(w_sc + static_cast<size_t>(n0 + tid) * s_row_bytes + (k0 >> 5));
                }
            };
            load_tile_fast(0, 0);
            __syncthreads();
            for (int k0 = 0; k0 < static_cast<int>(K_pad); k0 += 128) {
                const int st = (k0 >> 7) & 1;
                if (k0 + 128 < static_cast<int>(K_pad)) load_tile_fast(st ^ 1, k0 + 128);
                mma_ks(0, st, acc);
                mma_ks(1, st, acc);
                __syncthreads();
            }
        } else {
            /* General odd-M / odd-N / odd-K safe path */
            auto load_tile_gen = [&](int st, int k0) {
                const int kb_off = k0 >> 1;
                constexpr int TOT_X = BM * 4;
                #pragma unroll
                for (int idx = tid; idx < TOT_X; idx += 256) {
                    const int r = idx >> 2, c16 = idx & 3;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (r < cnt_m) {
                        v = diff_ld_u4_ef(x_fp4 + static_cast<size_t>(m0 + r) * x_row_bytes + kb_off + c16 * 16);
                    }
                    *reinterpret_cast<uint4*>(&sm.k.s_x[st][r][diff_swz64_u4(r, c16) * 16]) = v;
                }
                if (tid < BM) {
                    sm.k.sA_sc[st][tid] = (tid < cnt_m)
                        ? diff_ld_u32_ef(x_sc + static_cast<size_t>(m0 + tid) * x_sc_bytes + (k0 >> 5))
                        : 0x7F7F7F7Fu;
                }
                constexpr int TOT_W = BN * 4;
                #pragma unroll
                for (int idx = tid; idx < TOT_W; idx += 256) {
                    const int r = idx >> 2, c16 = idx & 3;
                    const int gr = n0 + r;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (gr < static_cast<int>(N)) {
                        if (w_fast16) {
                            v = diff_ld_u4_ef(w_fp4 + static_cast<size_t>(gr) * w_row_bytes + kb_off + c16 * 16);
                        } else {
                            const int b_start = kb_off + c16 * 16;
                            const uint8_t* wrow = w_fp4 + static_cast<size_t>(gr) * w_row_bytes;
                            uint32_t wv[4] = { 0u, 0u, 0u, 0u };
                            #pragma unroll
                            for (int j = 0; j < 16; ++j) {
                                const int bi = b_start + j;
                                if (bi < w_row_bytes) {
                                    uint8_t byte = __ldg(wrow + bi);
                                    if (bi * 2 + 1 >= static_cast<int>(K)) byte &= 0x0Fu;
                                    wv[j >> 2] |= (static_cast<uint32_t>(byte) << ((j & 3) * 8));
                                }
                            }
                            v = make_uint4(wv[0], wv[1], wv[2], wv[3]);
                        }
                    }
                    *reinterpret_cast<uint4*>(&sm.k.s_w[st][r][diff_swz64_u4(r, c16) * 16]) = v;
                }
                if (tid < BN) {
                    const int gr = n0 + tid;
                    uint32_t sv = 0x7F7F7F7Fu;
                    if (gr < static_cast<int>(N)) {
                        const int sb0 = k0 >> 5;
                        const uint8_t* sp = w_sc + static_cast<size_t>(gr) * s_row_bytes;
                        if (w_fast16 && ((reinterpret_cast<uintptr_t>(sp + sb0) & 3ULL) == 0ULL)) {
                            sv = diff_ld_u32_ef(sp + sb0);
                        } else {
                            const uint32_t b0 = (sb0 + 0 < s_row_bytes) ? __ldg(sp + sb0 + 0) : 127u;
                            const uint32_t b1 = (sb0 + 1 < s_row_bytes) ? __ldg(sp + sb0 + 1) : 127u;
                            const uint32_t b2 = (sb0 + 2 < s_row_bytes) ? __ldg(sp + sb0 + 2) : 127u;
                            const uint32_t b3 = (sb0 + 3 < s_row_bytes) ? __ldg(sp + sb0 + 3) : 127u;
                            sv = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
                        }
                    }
                    sm.k.sB_sc[st][tid] = sv;
                }
            };
            load_tile_gen(0, 0);
            __syncthreads();
            for (int k0 = 0; k0 < static_cast<int>(K_pad); k0 += 128) {
                const int st = (k0 >> 7) & 1;
                if (k0 + 128 < static_cast<int>(K_pad)) load_tile_gen(st ^ 1, k0 + 128);
                if (do_wm) {
                    mma_ks(0, st, acc);
                    mma_ks(1, st, acc);
                }
                __syncthreads();
            }
        }

        const bool smem_epi_ok = (cnt_m == BM) && (cnt_n == BN) &&
                                 ((N & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL);
        if (smem_epi_ok) {
            /* Coalesced 128-bit STG.128.CS epilogue via reused 32 KiB SMEM (prevents L2 weight eviction!) */
            constexpr int PASSES = (BM == 128) ? 2 : 1;
            #pragma unroll 1
            for (int pass = 0; pass < PASSES; ++pass) {
                const bool active_w = (PASSES == 1) ? true : ((wm >> 1) == pass);
                if (active_w) {
                    const int lr_base = (PASSES == 1) ? (wm * WM_ROWS) : ((wm & 1) * 32);
                    #pragma unroll
                    for (int mi = 0; mi < M_ITERS; ++mi) {
                        const int r0 = lr_base + mi * 16 + g;
                        const int r1 = r0 + 8;
                        #pragma unroll
                        for (int ni = 0; ni < WN_N8; ++ni) {
                            const int lc = wn * WN_COLS + ni * 8 + t * 2;
                            const float b0 = bias ? __ldg(&bias[n0 + lc]) : 0.0f;
                            const float b1 = bias ? __ldg(&bias[n0 + lc + 1]) : 0.0f;
                            *reinterpret_cast<float2*>(&sm.epi[r0][lc]) = make_float2(acc[mi][ni][0] + b0, acc[mi][ni][1] + b1);
                            *reinterpret_cast<float2*>(&sm.epi[r1][lc]) = make_float2(acc[mi][ni][2] + b0, acc[mi][ni][3] + b1);
                        }
                    }
                }
                __syncthreads();
                const int row_base = m0 + pass * 64;
                #pragma unroll
                for (int it = 0; it < 8; ++it) {
                    const int idx = it * 256 + tid;
                    const int r = idx >> 5;
                    const int c4 = idx & 31;
                    const float4 fv = *reinterpret_cast<const float4*>(&sm.epi[r][c4 * 4]);
                    diff_st_f4_cs(&y[static_cast<size_t>(row_base + r) * N + n0 + c4 * 4], fv);
                }
                if (PASSES > 1 && pass == 0) __syncthreads();
            }
        } else if (do_wm) {
            const bool y_f2 = ((N & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(y) & 7ULL) == 0ULL);
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                const int r0 = m0 + wm * WM_ROWS + mi * 16 + g;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni) {
                    const int c0 = n0 + wn * WN_COLS + ni * 8 + t * 2;
                    const float b0 = (bias && c0 < static_cast<int>(N)) ? __ldg(&bias[c0]) : 0.0f;
                    const float b1 = (bias && c0 + 1 < static_cast<int>(N)) ? __ldg(&bias[c0 + 1]) : 0.0f;
                    if (r0 < static_cast<int>(M)) {
                        if (y_f2 && c0 + 1 < static_cast<int>(N)) {
                            *reinterpret_cast<float2*>(&y[static_cast<size_t>(r0) * N + c0]) =
                                make_float2(acc[mi][ni][0] + b0, acc[mi][ni][1] + b1);
                        } else {
                            if (c0 < static_cast<int>(N))     y[static_cast<size_t>(r0) * N + c0]     = acc[mi][ni][0] + b0;
                            if (c0 + 1 < static_cast<int>(N)) y[static_cast<size_t>(r0) * N + c0 + 1] = acc[mi][ni][1] + b1;
                        }
                    }
                    if (r1 < static_cast<int>(M)) {
                        if (y_f2 && c0 + 1 < static_cast<int>(N)) {
                            *reinterpret_cast<float2*>(&y[static_cast<size_t>(r1) * N + c0]) =
                                make_float2(acc[mi][ni][2] + b0, acc[mi][ni][3] + b1);
                        } else {
                            if (c0 < static_cast<int>(N))     y[static_cast<size_t>(r1) * N + c0]     = acc[mi][ni][2] + b0;
                            if (c0 + 1 < static_cast<int>(N)) y[static_cast<size_t>(r1) * N + c0 + 1] = acc[mi][ni][3] + b1;
                        }
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

static __global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, 2)
#else
__launch_bounds__(256, 1)
#endif
void k_diff_mxfp4_tc_gemm_pdl(
    const uint8_t* __restrict__ x_fp4, const uint8_t* __restrict__ x_sc,
    const uint8_t* __restrict__ w_fp4, const uint8_t* __restrict__ w_sc,
    const float*   __restrict__ bias,  float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t K_pad)
{
    diff_mxfp4_tc_gemm_body<128, 128>(x_fp4, x_sc, w_fp4, w_sc, bias, y, M, N, K, K_pad);
}

static __global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, 2)
#else
__launch_bounds__(256, 1)
#endif
void k_diff_mxfp4_tc_gemm_m64_pdl(
    const uint8_t* __restrict__ x_fp4, const uint8_t* __restrict__ x_sc,
    const uint8_t* __restrict__ w_fp4, const uint8_t* __restrict__ w_sc,
    const float*   __restrict__ bias,  float*         __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t K_pad)
{
    diff_mxfp4_tc_gemm_body<64, 128>(x_fp4, x_sc, w_fp4, w_sc, bias, y, M, N, K, K_pad);
}

static __device__ __forceinline__ uint8_t diff_f32_to_e4m3_u8(float v) {
    __nv_fp8_e4m3 f(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&f);
}

static __device__ __forceinline__ uint32_t diff_pack4_fp8(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t lo, hi;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(lo) : "f"(a), "f"(b));
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(hi) : "f"(c), "f"(d));
    return lo | (hi << 16u);
#else
    return static_cast<uint32_t>(diff_f32_to_e4m3_u8(a))
         | (static_cast<uint32_t>(diff_f32_to_e4m3_u8(b)) << 8u)
         | (static_cast<uint32_t>(diff_f32_to_e4m3_u8(c)) << 16u)
         | (static_cast<uint32_t>(diff_f32_to_e4m3_u8(d)) << 24u);
#endif
}

static __device__ __forceinline__ uint2 pack_affine4_u32_to_fp8_u2(uint32_t w, float sc, float bi) {
    uint2 out;
    out.x = diff_pack4_fp8(
        fmaf(static_cast<float>(w & 15u), sc, bi),
        fmaf(static_cast<float>((w >> 4u) & 15u), sc, bi),
        fmaf(static_cast<float>((w >> 8u) & 15u), sc, bi),
        fmaf(static_cast<float>((w >> 12u) & 15u), sc, bi));
    out.y = diff_pack4_fp8(
        fmaf(static_cast<float>((w >> 16u) & 15u), sc, bi),
        fmaf(static_cast<float>((w >> 20u) & 15u), sc, bi),
        fmaf(static_cast<float>((w >> 24u) & 15u), sc, bi),
        fmaf(static_cast<float>((w >> 28u) & 15u), sc, bi));
    return out;
}

static __global__ __launch_bounds__(256, 4) void k_f32_to_bf16(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = ((n & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL);
    if (vec4) {
        const size_t n4 = n >> 2u;
        uint2* dst2 = reinterpret_cast<uint2*>(dst);
        for (size_t i = tid; i < n4; i += stride) {
            const float4 v = diff_ld_f4_stream(src, i);
            uint2 out2;
            out2.x = bloodengine::cuda_math::pack_bf16x2_u32(v.x, v.y);
            out2.y = bloodengine::cuda_math::pack_bf16x2_u32(v.z, v.w);
            dst2[i] = out2;
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = __float2bfloat16_rn(src[i]);
        }
    }
    BE_PDL_TAIL();
}

/* Row-scaled F32 -> FP8 E4M3 quantization (zero-pads rows [M..M_pad), 100% PDL, LDS.128, LDG.128.NA) */
static __global__ __launch_bounds__(256, 4) void k_f32_to_row_fp8_pad(
    const float*   __restrict__ x,
    __nv_fp8_e4m3* __restrict__ x_fp8,
    float*         __restrict__ s_x,
    uint32_t M, uint32_t M_pad, uint32_t K)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float sm[8];
    const uint32_t row = blockIdx.x;
    if (row < M_pad) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(x_fp8) + static_cast<size_t>(row) * K;
        if (row >= M) {
            if (threadIdx.x == 0u) s_x[row] = 1.0f;
            if (((K & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL)) {
                const uint32_t k16 = K >> 4u;
                uint4* dst4 = reinterpret_cast<uint4*>(dst);
                for (uint32_t i = threadIdx.x; i < k16; i += 256u) dst4[i] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                for (uint32_t i = threadIdx.x; i < K; i += 256u) dst[i] = 0u;
            }
        } else {
            const float* xr = x + static_cast<size_t>(row) * K;
            const bool vec4 = ((K & 3u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL) &&
                              ((reinterpret_cast<uintptr_t>(dst) & 3ULL) == 0ULL);
            const uint32_t k4 = K >> 2u;
            float amax = 0.0f;
            if (vec4) {
                for (uint32_t i = threadIdx.x; i < k4; i += 256u) {
                    const float4 v = diff_ld_f4_stream(xr, i);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
            } else {
                for (uint32_t i = threadIdx.x; i < K; i += 256u) amax = fmaxf(amax, fabsf(xr[i]));
            }
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp = threadIdx.x >> 5u;
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
            if (lane == 0u) sm[warp] = amax;
            __syncthreads();
            const float4 m_lo = *reinterpret_cast<const float4*>(&sm[0]);
            const float4 m_hi = *reinterpret_cast<const float4*>(&sm[4]);
            const float row_amax = fmaxf(fmaxf(fmaxf(m_lo.x, m_lo.y), fmaxf(m_lo.z, m_lo.w)),
                                         fmaxf(fmaxf(m_hi.x, m_hi.y), fmaxf(m_hi.z, m_hi.w)));
            const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
            if (threadIdx.x == 0u) s_x[row] = sc;
            if (vec4) {
                uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
                for (uint32_t i = threadIdx.x; i < k4; i += 256u) {
                    const float4 v = diff_ld_f4_stream(xr, i);
                    dst32[i] = diff_pack4_fp8(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
                }
            } else {
                for (uint32_t i = threadIdx.x; i < K; i += 256u) {
                    dst[i] = diff_f32_to_e4m3_u8(xr[i] * inv_s);
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused FP8 cuBLASLt BF16-accumulator output rescale + optional bias -> F32 [M, N] */
static __global__ __launch_bounds__(256, 4) void k_fp8_rescale_bf16_to_f32(
    const __nv_bfloat16* __restrict__ c_bf16,
    const float*         __restrict__ s_x,
    const float*         __restrict__ s_w,
    const float*         __restrict__ bias,
    float*               __restrict__ y,
    uint32_t M, uint32_t N)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec8 = ((N & 7u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(c_bf16) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL) &&
                      (!s_w || ((reinterpret_cast<uintptr_t>(s_w) & 15ULL) == 0ULL)) &&
                      (!bias || ((reinterpret_cast<uintptr_t>(bias) & 15ULL) == 0ULL));
    if (vec8) {
        const uint32_t n8 = N >> 3u;
        const size_t tot8 = static_cast<size_t>(M) * n8;
        const uint4* c4 = reinterpret_cast<const uint4*>(c_bf16);
        float4* y4 = reinterpret_cast<float4*>(y);
        for (size_t i8 = tid; i8 < tot8; i8 += stride) {
            const uint32_t m = static_cast<uint32_t>(i8 / n8);
            const uint32_t col8 = static_cast<uint32_t>(i8 - static_cast<size_t>(m) * n8);
            const uint32_t col4 = col8 << 1u;
            const float sx = __ldg(&s_x[m]);
            const uint4 cv = load_u4_l1_noalloc(c4, i8);
            const float4 sw0 = s_w ? diff_ld_f4_stream(s_w, col4)      : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 sw1 = s_w ? diff_ld_f4_stream(s_w, col4 + 1u) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 b0  = bias ? diff_ld_f4_stream(bias, col4)      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 b1  = bias ? diff_ld_f4_stream(bias, col4 + 1u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            y4[2u * i8 + 0u] = make_float4(
                fmaf(__uint_as_float(cv.x << 16),          sx * sw0.x, b0.x),
                fmaf(__uint_as_float(cv.x & 0xFFFF0000u),  sx * sw0.y, b0.y),
                fmaf(__uint_as_float(cv.y << 16),          sx * sw0.z, b0.z),
                fmaf(__uint_as_float(cv.y & 0xFFFF0000u),  sx * sw0.w, b0.w));
            y4[2u * i8 + 1u] = make_float4(
                fmaf(__uint_as_float(cv.z << 16),          sx * sw1.x, b1.x),
                fmaf(__uint_as_float(cv.z & 0xFFFF0000u),  sx * sw1.y, b1.y),
                fmaf(__uint_as_float(cv.w << 16),          sx * sw1.z, b1.z),
                fmaf(__uint_as_float(cv.w & 0xFFFF0000u),  sx * sw1.w, b1.w));
        }
    } else {
        const size_t tot = static_cast<size_t>(M) * N;
        const uint16_t* c16 = reinterpret_cast<const uint16_t*>(c_bf16);
        for (size_t idx = tid; idx < tot; idx += stride) {
            const uint32_t m = static_cast<uint32_t>(idx / N);
            const uint32_t col = static_cast<uint32_t>(idx - static_cast<size_t>(m) * N);
            const float sc = __ldg(&s_x[m]) * (s_w ? __ldg(&s_w[col]) : 1.0f);
            const float bv = bias ? __ldg(&bias[col]) : 0.0f;
            y[idx] = fmaf(dev_bf16_to_f32(c16[idx]), sc, bv);
        }
    }
    BE_PDL_TAIL();
}

/* L2-resident N-tile MFLUX-Q4 (4-bit affine) -> row-scaled FP8 E4M3 direct unpacker */
static __global__ __launch_bounds__(256, 4) void k_dequant_affine4_to_fp8_tile(
    const uint32_t* __restrict__ w,
    const uint16_t* __restrict__ s,
    const uint16_t* __restrict__ b,
    const float*    __restrict__ sw,
    __nv_fp8_e4m3*  __restrict__ dst,
    uint32_t nc, uint32_t K, uint32_t gs, uint32_t wpr)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t wpr4 = wpr >> 2u;
    const uint32_t gpr = K / gs;
    const size_t tot32 = static_cast<size_t>(nc) * wpr4;
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (size_t i = tid; i < tot32; i += stride) {
        const uint32_t r = static_cast<uint32_t>(i / wpr4);
        const uint32_t c32 = static_cast<uint32_t>(i - static_cast<size_t>(r) * wpr4);
        const uint32_t g = (c32 << 5u) / gs;
        const size_t gidx = static_cast<size_t>(r) * gpr + g;
        const float sw_r = __ldg(&sw[r]);
        const float inv_sw = (sw_r > 1e-12f) ? (1.0f / sw_r) : 0.0f;
        const float sc = dev_bf16_to_f32(__ldg(&s[gidx])) * inv_sw;
        const float bi = dev_bf16_to_f32(__ldg(&b[gidx])) * inv_sw;
        const uint4 u = load_u4_l1_noalloc(w4, i);
        const uint2 p0 = pack_affine4_u32_to_fp8_u2(u.x, sc, bi);
        const uint2 p1 = pack_affine4_u32_to_fp8_u2(u.y, sc, bi);
        const uint2 p2 = pack_affine4_u32_to_fp8_u2(u.z, sc, bi);
        const uint2 p3 = pack_affine4_u32_to_fp8_u2(u.w, sc, bi);
        d4[2u * i + 0u] = make_uint4(p0.x, p0.y, p1.x, p1.y);
        d4[2u * i + 1u] = make_uint4(p2.x, p2.y, p3.x, p3.y);
    }
    BE_PDL_TAIL();
}

/* Fused FLUX.2 single-stream F32 split(Q,K,V) + SwiGLU(gate, up -> ff1), eliminating d_ff2 & 4 launches/block */
static __global__ __launch_bounds__(256, 4) void k_flux2_sng_split_swiglu_f32(
    const float* __restrict__ sng_proj,
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v, float* __restrict__ ff1,
    uint32_t S_tot, uint32_t D, uint32_t MLP)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t d4 = D >> 2u;
    const uint32_t mlp4 = MLP >> 2u;
    const uint32_t sng4 = (3u * D + 2u * MLP) >> 2u;
    const uint32_t out4 = 3u * d4 + mlp4;
    const size_t tot4 = static_cast<size_t>(S_tot) * out4;
    float4* q4 = reinterpret_cast<float4*>(q);
    float4* k4 = reinterpret_cast<float4*>(k);
    float4* v4 = reinterpret_cast<float4*>(v);
    float4* f4 = reinterpret_cast<float4*>(ff1);
    for (size_t i4 = tid; i4 < tot4; i4 += stride) {
        const uint32_t m = static_cast<uint32_t>(i4 / out4);
        const uint32_t c4 = static_cast<uint32_t>(i4 - static_cast<size_t>(m) * out4);
        const size_t row4 = static_cast<size_t>(m) * sng4;
        if (c4 < d4) {
            q4[static_cast<size_t>(m) * d4 + c4] = diff_ld_f4_stream(sng_proj, row4 + c4);
        } else if (c4 < 2u * d4) {
            k4[static_cast<size_t>(m) * d4 + (c4 - d4)] = diff_ld_f4_stream(sng_proj, row4 + c4);
        } else if (c4 < 3u * d4) {
            v4[static_cast<size_t>(m) * d4 + (c4 - 2u * d4)] = diff_ld_f4_stream(sng_proj, row4 + c4);
        } else {
            const uint32_t u4 = c4 - 3u * d4;
            const float4 gv = diff_ld_f4_stream(sng_proj, row4 + 3u * d4 + u4);
            const float4 uv = diff_ld_f4_stream(sng_proj, row4 + 3u * d4 + mlp4 + u4);
            f4[static_cast<size_t>(m) * mlp4 + u4] = make_float4(
                dev_silu(gv.x) * uv.x, dev_silu(gv.y) * uv.y,
                dev_silu(gv.z) * uv.z, dev_silu(gv.w) * uv.w);
        }
    }
    BE_PDL_TAIL();
}

/* Fused FP8 FLUX.2 single-stream BF16-accum rescale + split(Q,K,V) + SwiGLU(gate, up -> ff1): ZERO d_sng_proj / d_ff2 DRAM! */
static __global__ __launch_bounds__(256, 4) void k_flux2_sng_rescale_split_swiglu_bf16(
    const __nv_bfloat16* __restrict__ c_bf16,
    const float*         __restrict__ s_x,
    const float*         __restrict__ s_w,
    const float*         __restrict__ bias,
    float* __restrict__ q, float* __restrict__ k, float* __restrict__ v, float* __restrict__ ff1,
    uint32_t S_tot, uint32_t D, uint32_t MLP)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint32_t d8 = D >> 3u;
    const uint32_t mlp8 = MLP >> 3u;
    const uint32_t sng8 = (3u * D + 2u * MLP) >> 3u;
    const uint32_t out8 = 3u * d8 + mlp8;
    const size_t tot8 = static_cast<size_t>(S_tot) * out8;
    const uint4* c4 = reinterpret_cast<const uint4*>(c_bf16);
    float4* q4 = reinterpret_cast<float4*>(q);
    float4* k4 = reinterpret_cast<float4*>(k);
    float4* v4 = reinterpret_cast<float4*>(v);
    float4* f4 = reinterpret_cast<float4*>(ff1);
    for (size_t i8 = tid; i8 < tot8; i8 += stride) {
        const uint32_t m = static_cast<uint32_t>(i8 / out8);
        const uint32_t c8 = static_cast<uint32_t>(i8 - static_cast<size_t>(m) * out8);
        const float sx = __ldg(&s_x[m]);
        const size_t row8 = static_cast<size_t>(m) * sng8;
        if (c8 < 3u * d8) {
            const uint32_t col4 = c8 << 1u;
            const uint4 cv = load_u4_l1_noalloc(c4, row8 + c8);
            const float4 sw0 = s_w ? diff_ld_f4_stream(s_w, col4)      : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 sw1 = s_w ? diff_ld_f4_stream(s_w, col4 + 1u) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 b0  = bias ? diff_ld_f4_stream(bias, col4)      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 b1  = bias ? diff_ld_f4_stream(bias, col4 + 1u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 o0 = make_float4(
                fmaf(__uint_as_float(cv.x << 16),          sx * sw0.x, b0.x),
                fmaf(__uint_as_float(cv.x & 0xFFFF0000u),  sx * sw0.y, b0.y),
                fmaf(__uint_as_float(cv.y << 16),          sx * sw0.z, b0.z),
                fmaf(__uint_as_float(cv.y & 0xFFFF0000u),  sx * sw0.w, b0.w));
            const float4 o1 = make_float4(
                fmaf(__uint_as_float(cv.z << 16),          sx * sw1.x, b1.x),
                fmaf(__uint_as_float(cv.z & 0xFFFF0000u),  sx * sw1.y, b1.y),
                fmaf(__uint_as_float(cv.w << 16),          sx * sw1.z, b1.z),
                fmaf(__uint_as_float(cv.w & 0xFFFF0000u),  sx * sw1.w, b1.w));
            if (c8 < d8) {
                const size_t dst4 = (static_cast<size_t>(m) * d8 + c8) << 1u;
                q4[dst4 + 0u] = o0; q4[dst4 + 1u] = o1;
            } else if (c8 < 2u * d8) {
                const size_t dst4 = (static_cast<size_t>(m) * d8 + (c8 - d8)) << 1u;
                k4[dst4 + 0u] = o0; k4[dst4 + 1u] = o1;
            } else {
                const size_t dst4 = (static_cast<size_t>(m) * d8 + (c8 - 2u * d8)) << 1u;
                v4[dst4 + 0u] = o0; v4[dst4 + 1u] = o1;
            }
        } else {
            const uint32_t u8 = c8 - 3u * d8;
            const uint32_t g_col8 = 3u * d8 + u8;
            const uint32_t u_col8 = 3u * d8 + mlp8 + u8;
            const uint32_t g_col4 = g_col8 << 1u;
            const uint32_t u_col4 = u_col8 << 1u;
            const uint4 gv = load_u4_l1_noalloc(c4, row8 + g_col8);
            const uint4 uv = load_u4_l1_noalloc(c4, row8 + u_col8);
            const float4 gsw0 = s_w ? diff_ld_f4_stream(s_w, g_col4)      : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 gsw1 = s_w ? diff_ld_f4_stream(s_w, g_col4 + 1u) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 usw0 = s_w ? diff_ld_f4_stream(s_w, u_col4)      : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 usw1 = s_w ? diff_ld_f4_stream(s_w, u_col4 + 1u) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 gb0  = bias ? diff_ld_f4_stream(bias, g_col4)      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 gb1  = bias ? diff_ld_f4_stream(bias, g_col4 + 1u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 ub0  = bias ? diff_ld_f4_stream(bias, u_col4)      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 ub1  = bias ? diff_ld_f4_stream(bias, u_col4 + 1u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float g0 = fmaf(__uint_as_float(gv.x << 16),          sx * gsw0.x, gb0.x);
            const float g1 = fmaf(__uint_as_float(gv.x & 0xFFFF0000u),  sx * gsw0.y, gb0.y);
            const float g2 = fmaf(__uint_as_float(gv.y << 16),          sx * gsw0.z, gb0.z);
            const float g3 = fmaf(__uint_as_float(gv.y & 0xFFFF0000u),  sx * gsw0.w, gb0.w);
            const float g4 = fmaf(__uint_as_float(gv.z << 16),          sx * gsw1.x, gb1.x);
            const float g5 = fmaf(__uint_as_float(gv.z & 0xFFFF0000u),  sx * gsw1.y, gb1.y);
            const float g6 = fmaf(__uint_as_float(gv.w << 16),          sx * gsw1.z, gb1.z);
            const float g7 = fmaf(__uint_as_float(gv.w & 0xFFFF0000u),  sx * gsw1.w, gb1.w);
            const float p0 = fmaf(__uint_as_float(uv.x << 16),          sx * usw0.x, ub0.x);
            const float p1 = fmaf(__uint_as_float(uv.x & 0xFFFF0000u),  sx * usw0.y, ub0.y);
            const float p2 = fmaf(__uint_as_float(uv.y << 16),          sx * usw0.z, ub0.z);
            const float p3 = fmaf(__uint_as_float(uv.y & 0xFFFF0000u),  sx * usw0.w, ub0.w);
            const float p4 = fmaf(__uint_as_float(uv.z << 16),          sx * usw1.x, ub1.x);
            const float p5 = fmaf(__uint_as_float(uv.z & 0xFFFF0000u),  sx * usw1.y, ub1.y);
            const float p6 = fmaf(__uint_as_float(uv.w << 16),          sx * usw1.z, ub1.z);
            const float p7 = fmaf(__uint_as_float(uv.w & 0xFFFF0000u),  sx * usw1.w, ub1.w);
            const size_t dst4 = (static_cast<size_t>(m) * mlp8 + u8) << 1u;
            f4[dst4 + 0u] = make_float4(dev_silu(g0) * p0, dev_silu(g1) * p1, dev_silu(g2) * p2, dev_silu(g3) * p3);
            f4[dst4 + 1u] = make_float4(dev_silu(g4) * p4, dev_silu(g5) * p5, dev_silu(g6) * p6, dev_silu(g7) * p7);
        }
    }
    BE_PDL_TAIL();
}

/* GPU-resident sinusoidal timestep embedding & Euler flow step (zero host syncs inside denoising loop!) */
static __global__ __launch_bounds__(128, 4) void k_timestep_sinusoidal_256(float* __restrict__ out256, float t_scaled) {
    BE_PDL_ENTRY();
    const uint32_t i = threadIdx.x;
    if (i < 128u) {
        const float freq = expf(-9.210340371976184f * static_cast<float>(i) * (1.0f / 128.0f));
        float s = 0.0f, c = 1.0f;
        bloodengine::cuda_math::be_sincosf_zerostack(t_scaled * freq, &s, &c);
        out256[i]        = c;
        out256[128u + i] = s;
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_euler_step(
    float* __restrict__ lat, const float* __restrict__ v_pred, float dt, size_t n)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = ((n & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(lat) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(v_pred) & 15ULL) == 0ULL);
    if (vec4) {
        const size_t n4 = n >> 2u;
        float4* l4 = reinterpret_cast<float4*>(lat);
        for (size_t i = tid; i < n4; i += stride) {
            const float4 lv = diff_ld_f4_stream(lat, i);
            const float4 vv = diff_ld_f4_stream(v_pred, i);
            l4[i] = make_float4(fmaf(dt, vv.x, lv.x), fmaf(dt, vv.y, lv.y),
                                fmaf(dt, vv.z, lv.z), fmaf(dt, vv.w, lv.w));
        }
    } else {
        for (size_t i = tid; i < n; i += stride) lat[i] = fmaf(dt, v_pred[i], lat[i]);
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_wan_patchify_64(
    const float* __restrict__ lat_cthw, float* __restrict__ out_p64,
    uint32_t T_lat, uint32_t H_lat, uint32_t W_lat)
{
    BE_PDL_ENTRY();
    const uint32_t Hp = H_lat >> 1u, Wp = W_lat >> 1u;
    const size_t tot = static_cast<size_t>(T_lat) * Hp * Wp * 64u;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < tot; idx += stride) {
        const uint32_t k = static_cast<uint32_t>(idx & 63u);
        const size_t tok = idx >> 6u;
        const uint32_t px = static_cast<uint32_t>(tok % Wp);
        const size_t tmp = tok / Wp;
        const uint32_t py = static_cast<uint32_t>(tmp % Hp);
        const uint32_t t  = static_cast<uint32_t>(tmp / Hp);
        const uint32_t c  = k >> 2u;
        const uint32_t dy = (k >> 1u) & 1u;
        const uint32_t dx = k & 1u;
        const size_t src_off = ((static_cast<size_t>(c) * T_lat + t) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx);
        out_p64[idx] = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(lat_cthw), src_off));
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_wan_unpatchify_euler_64(
    float* __restrict__ lat_cthw, const float* __restrict__ out64,
    float dt, uint32_t T_lat, uint32_t H_lat, uint32_t W_lat)
{
    BE_PDL_ENTRY();
    const uint32_t Hp = H_lat >> 1u, Wp = W_lat >> 1u;
    const size_t tot = static_cast<size_t>(T_lat) * Hp * Wp * 64u;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = tid; idx < tot; idx += stride) {
        const uint32_t k = static_cast<uint32_t>(idx & 63u);
        const size_t tok = idx >> 6u;
        const uint32_t px = static_cast<uint32_t>(tok % Wp);
        const size_t tmp = tok / Wp;
        const uint32_t py = static_cast<uint32_t>(tmp % Hp);
        const uint32_t t  = static_cast<uint32_t>(tmp / Hp);
        const uint32_t c  = k & 15u;
        const uint32_t q  = k >> 4u;
        const uint32_t dy = q >> 1u;
        const uint32_t dx = q & 1u;
        const size_t dst_off = ((static_cast<size_t>(c) * T_lat + t) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx);
        const float v = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(out64), idx));
        lat_cthw[dst_off] = fmaf(dt, v, lat_cthw[dst_off]);
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_dequant_to_bf16(
    uint32_t kind, const void* __restrict__ w, const void* __restrict__ s, const void* __restrict__ b,
    __nv_bfloat16* __restrict__ dst, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t tot = static_cast<size_t>(N) * K;
    const bool w_al16 = ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL);
    const bool d_al16 = ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL);
    const bool d_al8  = ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL);

    if (kind == WK_BF16 && w_al16 && d_al16 && ((tot & 7u) == 0u)) {
        const size_t tot8 = tot >> 3u;
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < tot8; i += stride) {
            d4[i] = load_u4_l1_noalloc(w4, i);
        }
    } else if (kind == WK_F32 && w_al16 && d_al8 && ((tot & 3u) == 0u)) {
        const size_t tot4 = tot >> 2u;
        const float* wf = reinterpret_cast<const float*>(w);
        uint2* d2 = reinterpret_cast<uint2*>(dst);
        for (size_t i = tid; i < tot4; i += stride) {
            const float4 v = diff_ld_f4_stream(wf, i);
            uint2 out2;
            out2.x = bloodengine::cuda_math::pack_bf16x2_u32(v.x, v.y);
            out2.y = bloodengine::cuda_math::pack_bf16x2_u32(v.z, v.w);
            d2[i] = out2;
        }
    } else if (kind == WK_FP8 && w_al16 && d_al16 && ((K & 15u) == 0u)) {
        const uint32_t k16 = K >> 4u;
        const size_t tot16 = static_cast<size_t>(N) * k16;
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        const float* sf = reinterpret_cast<const float*>(s);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < tot16; i += stride) {
            const uint32_t r = static_cast<uint32_t>(i / k16);
            const float sc = sf ? __ldg(&sf[r]) : 1.0f;
            const uint4 u = load_u4_l1_noalloc(w4, i);
            const uint2 p0 = pack_fp8_u32_to_bf16_u2(u.x, sc);
            const uint2 p1 = pack_fp8_u32_to_bf16_u2(u.y, sc);
            const uint2 p2 = pack_fp8_u32_to_bf16_u2(u.z, sc);
            const uint2 p3 = pack_fp8_u32_to_bf16_u2(u.w, sc);
            d4[2u * i]      = make_uint4(p0.x, p0.y, p1.x, p1.y);
            d4[2u * i + 1u] = make_uint4(p2.x, p2.y, p3.x, p3.y);
        }
    } else if (kind == WK_INT8 && w_al16 && d_al16 && ((K & 15u) == 0u)) {
        const uint32_t k16 = K >> 4u;
        const size_t tot16 = static_cast<size_t>(N) * k16;
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        const float* sf = reinterpret_cast<const float*>(s);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < tot16; i += stride) {
            const uint32_t r = static_cast<uint32_t>(i / k16);
            const float sc = sf ? __ldg(&sf[r]) : 1.0f;
            const uint4 u = load_u4_l1_noalloc(w4, i);
            const uint2 p0 = pack_int8_u32_to_bf16_u2(u.x, sc);
            const uint2 p1 = pack_int8_u32_to_bf16_u2(u.y, sc);
            const uint2 p2 = pack_int8_u32_to_bf16_u2(u.z, sc);
            const uint2 p3 = pack_int8_u32_to_bf16_u2(u.w, sc);
            d4[2u * i]      = make_uint4(p0.x, p0.y, p1.x, p1.y);
            d4[2u * i + 1u] = make_uint4(p2.x, p2.y, p3.x, p3.y);
        }
    } else if (kind == WK_AFFINE && bits == 4u && w_al16 && d_al16 &&
               ((wpr & 3u) == 0u) && ((K & 31u) == 0u) && gs >= 32u && ((gs & 31u) == 0u)) {
        const uint32_t wpr4 = wpr >> 2u;
        const uint32_t gpr = K / gs;
        const size_t tot32 = static_cast<size_t>(N) * wpr4;
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(s);
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(b);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < tot32; i += stride) {
            const uint32_t r = static_cast<uint32_t>(i / wpr4);
            const uint32_t c32 = static_cast<uint32_t>(i - static_cast<size_t>(r) * wpr4);
            const uint32_t g = (c32 << 5u) / gs;
            const size_t gidx = static_cast<size_t>(r) * gpr + g;
            const float sc = dev_bf16_to_f32(__ldg(&s16[gidx]));
            const float bi = dev_bf16_to_f32(__ldg(&b16[gidx]));
            const uint4 u = load_u4_l1_noalloc(w4, i);
            d4[4u * i + 0u] = pack_affine4_u32_to_bf16_u4(u.x, sc, bi);
            d4[4u * i + 1u] = pack_affine4_u32_to_bf16_u4(u.y, sc, bi);
            d4[4u * i + 2u] = pack_affine4_u32_to_bf16_u4(u.z, sc, bi);
            d4[4u * i + 3u] = pack_affine4_u32_to_bf16_u4(u.w, sc, bi);
        }
    } else if (kind == WK_AFFINE && bits == 8u && w_al16 && d_al16 &&
               ((wpr & 3u) == 0u) && ((K & 15u) == 0u) && gs >= 16u && ((gs & 15u) == 0u)) {
        const uint32_t wpr4 = wpr >> 2u;
        const uint32_t gpr = K / gs;
        const size_t tot16 = static_cast<size_t>(N) * wpr4;
        const uint4* w4 = reinterpret_cast<const uint4*>(w);
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(s);
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(b);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < tot16; i += stride) {
            const uint32_t r = static_cast<uint32_t>(i / wpr4);
            const uint32_t c16 = static_cast<uint32_t>(i - static_cast<size_t>(r) * wpr4);
            const uint32_t g = (c16 << 4u) / gs;
            const size_t gidx = static_cast<size_t>(r) * gpr + g;
            const float sc = dev_bf16_to_f32(__ldg(&s16[gidx]));
            const float bi = dev_bf16_to_f32(__ldg(&b16[gidx]));
            const uint4 u = load_u4_l1_noalloc(w4, i);
            const uint2 p0 = pack_affine8_u32_to_bf16_u2(u.x, sc, bi);
            const uint2 p1 = pack_affine8_u32_to_bf16_u2(u.y, sc, bi);
            const uint2 p2 = pack_affine8_u32_to_bf16_u2(u.z, sc, bi);
            const uint2 p3 = pack_affine8_u32_to_bf16_u2(u.w, sc, bi);
            d4[2u * i + 0u] = make_uint4(p0.x, p0.y, p1.x, p1.y);
            d4[2u * i + 1u] = make_uint4(p2.x, p2.y, p3.x, p3.y);
        }
    } else {
        for (size_t idx = tid; idx < tot; idx += stride) {
            if (kind == WK_BF16) {
                dst[idx] = reinterpret_cast<const __nv_bfloat16*>(w)[idx];
            } else {
                const uint32_t r = static_cast<uint32_t>(idx / K);
                const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(r) * K);
                float v = 0.0f;
                if (kind == WK_F32) {
                    v = reinterpret_cast<const float*>(w)[idx];
                } else if (kind == WK_FP8) {
                    const float sc = s ? reinterpret_cast<const float*>(s)[r] : 1.0f;
                    v = dev_fp8_e4m3_to_f32(reinterpret_cast<const uint8_t*>(w)[idx]) * sc;
                } else if (kind == WK_INT8) {
                    const float sc = s ? reinterpret_cast<const float*>(s)[r] : 1.0f;
                    v = static_cast<float>(reinterpret_cast<const int8_t*>(w)[idx]) * sc;
                } else if (kind == WK_AFFINE) {
                    const uint32_t* wr = reinterpret_cast<const uint32_t*>(w) + static_cast<size_t>(r) * wpr;
                    const uint32_t gpr = K / gs;
                    const uint32_t g = c / gs;
                    const uint32_t bit = c * bits;
                    const uint32_t word = wr[bit >> 5u] >> (bit & 31u);
                    const uint32_t q = word & ((1u << bits) - 1u);
                    const float sc = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(s)[static_cast<size_t>(r) * gpr + g]);
                    const float bi = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(b)[static_cast<size_t>(r) * gpr + g]);
                    v = fmaf(static_cast<float>(q), sc, bi);
                }
                dst[idx] = __float2bfloat16_rn(v);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Warp-reduced multi-row GEMM fallback (M < 4 or unaligned N/K) directly from any WeightKind */
static __global__ __launch_bounds__(256, 2) void k_diff_qgemm_direct(
    uint32_t kind, const void* __restrict__ w, const void* __restrict__ s, const void* __restrict__ b,
    const float* __restrict__ bias, const float* __restrict__ x, float* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 8u + warp;
    const uint32_t m = blockIdx.y;
    if (row < N && m < M) {
        const float* xm = x + static_cast<size_t>(m) * K;
        const bool xm_al16 = ((reinterpret_cast<uintptr_t>(xm) & 15ULL) == 0ULL);
        float acc = 0.0f;
        if (kind == WK_BF16) {
            const uint16_t* wr = reinterpret_cast<const uint16_t*>(w) + static_cast<size_t>(row) * K;
            if (((K & 7u) == 0u) && xm_al16 && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
                const uint32_t k8 = K >> 3u;
                const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
                for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
                    const uint4 wv = load_u4_l1_noalloc(wr4, c8);
                    const float4 x0 = diff_ld_f4_stream(xm, static_cast<size_t>(c8) * 2u);
                    const float4 x1 = diff_ld_f4_stream(xm, static_cast<size_t>(c8) * 2u + 1u);
                    acc = fmaf(__uint_as_float(wv.x << 16), x0.x, acc);
                    acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), x0.y, acc);
                    acc = fmaf(__uint_as_float(wv.y << 16), x0.z, acc);
                    acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), x0.w, acc);
                    acc = fmaf(__uint_as_float(wv.z << 16), x1.x, acc);
                    acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), x1.y, acc);
                    acc = fmaf(__uint_as_float(wv.w << 16), x1.z, acc);
                    acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), x1.w, acc);
                }
            } else {
                for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(dev_bf16_to_f32(wr[c]), xm[c], acc);
            }
        } else if (kind == WK_F32) {
            const float* wr = reinterpret_cast<const float*>(w) + static_cast<size_t>(row) * K;
            if (((K & 3u) == 0u) && xm_al16 && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
                const uint32_t k4 = K >> 2u;
                for (uint32_t c4 = lane; c4 < k4; c4 += 32u) {
                    const float4 wv = diff_ld_f4_stream(wr, c4);
                    const float4 xv = diff_ld_f4_stream(xm, c4);
                    acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
                }
            } else {
                for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(wr[c], xm[c], acc);
            }
        } else if (kind == WK_FP8) {
            const uint8_t* wr = reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(row) * K;
            const float sc = s ? __ldg(&reinterpret_cast<const float*>(s)[row]) : 1.0f;
            if (((K & 15u) == 0u) && xm_al16 && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
                const uint32_t k16 = K >> 4u;
                const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
                for (uint32_t c16 = lane; c16 < k16; c16 += 32u) {
                    const uint4 wv = load_u4_l1_noalloc(wr4, c16);
                    const size_t x4 = static_cast<size_t>(c16) * 4u;
                    acc = dot_fp8_u32_f4(wv.x, sc, diff_ld_f4_stream(xm, x4 + 0u), acc);
                    acc = dot_fp8_u32_f4(wv.y, sc, diff_ld_f4_stream(xm, x4 + 1u), acc);
                    acc = dot_fp8_u32_f4(wv.z, sc, diff_ld_f4_stream(xm, x4 + 2u), acc);
                    acc = dot_fp8_u32_f4(wv.w, sc, diff_ld_f4_stream(xm, x4 + 3u), acc);
                }
            } else {
                for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(dev_fp8_e4m3_to_f32(wr[c]) * sc, xm[c], acc);
            }
        } else if (kind == WK_INT8) {
            const int8_t* wr = reinterpret_cast<const int8_t*>(w) + static_cast<size_t>(row) * K;
            const float sc = s ? __ldg(&reinterpret_cast<const float*>(s)[row]) : 1.0f;
            if (((K & 15u) == 0u) && xm_al16 && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL)) {
                const uint32_t k16 = K >> 4u;
                const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
                for (uint32_t c16 = lane; c16 < k16; c16 += 32u) {
                    const uint4 wv = load_u4_l1_noalloc(wr4, c16);
                    const size_t x4 = static_cast<size_t>(c16) * 4u;
                    acc = dot_int8_u32_f4(wv.x, sc, diff_ld_f4_stream(xm, x4 + 0u), acc);
                    acc = dot_int8_u32_f4(wv.y, sc, diff_ld_f4_stream(xm, x4 + 1u), acc);
                    acc = dot_int8_u32_f4(wv.z, sc, diff_ld_f4_stream(xm, x4 + 2u), acc);
                    acc = dot_int8_u32_f4(wv.w, sc, diff_ld_f4_stream(xm, x4 + 3u), acc);
                }
            } else {
                for (uint32_t c = lane; c < K; c += 32u) acc = fmaf(static_cast<float>(wr[c]) * sc, xm[c], acc);
            }
        } else if (kind == WK_AFFINE) {
            const uint32_t* wr = reinterpret_cast<const uint32_t*>(w) + static_cast<size_t>(row) * wpr;
            const uint32_t gpr = K / gs;
            const uint16_t* sr = reinterpret_cast<const uint16_t*>(s) + static_cast<size_t>(row) * gpr;
            const uint16_t* br = reinterpret_cast<const uint16_t*>(b) + static_cast<size_t>(row) * gpr;
            if (bits == 4u && xm_al16 && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL) &&
                ((wpr & 3u) == 0u) && ((K & 31u) == 0u) && gs >= 32u && ((gs & 31u) == 0u)) {
                const uint32_t wpr4 = wpr >> 2u;
                const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
                for (uint32_t c32 = lane; c32 < wpr4; c32 += 32u) {
                    const uint32_t g = (c32 << 5u) / gs;
                    const float sc = dev_bf16_to_f32(__ldg(&sr[g]));
                    const float bi = dev_bf16_to_f32(__ldg(&br[g]));
                    const uint4 wv = load_u4_l1_noalloc(wr4, c32);
                    const size_t x4 = static_cast<size_t>(c32) * 8u;
                    acc = dot_affine4_u32_f4x2(wv.x, sc, bi, diff_ld_f4_stream(xm, x4 + 0u), diff_ld_f4_stream(xm, x4 + 1u), acc);
                    acc = dot_affine4_u32_f4x2(wv.y, sc, bi, diff_ld_f4_stream(xm, x4 + 2u), diff_ld_f4_stream(xm, x4 + 3u), acc);
                    acc = dot_affine4_u32_f4x2(wv.z, sc, bi, diff_ld_f4_stream(xm, x4 + 4u), diff_ld_f4_stream(xm, x4 + 5u), acc);
                    acc = dot_affine4_u32_f4x2(wv.w, sc, bi, diff_ld_f4_stream(xm, x4 + 6u), diff_ld_f4_stream(xm, x4 + 7u), acc);
                }
            } else if (bits == 8u && xm_al16 && ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL) &&
                       ((wpr & 3u) == 0u) && ((K & 15u) == 0u) && gs >= 16u && ((gs & 15u) == 0u)) {
                const uint32_t wpr4 = wpr >> 2u;
                const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
                for (uint32_t c16 = lane; c16 < wpr4; c16 += 32u) {
                    const uint32_t g = (c16 << 4u) / gs;
                    const float sc = dev_bf16_to_f32(__ldg(&sr[g]));
                    const float bi = dev_bf16_to_f32(__ldg(&br[g]));
                    const uint4 wv = load_u4_l1_noalloc(wr4, c16);
                    const size_t x4 = static_cast<size_t>(c16) * 4u;
                    acc = dot_affine8_u32_f4(wv.x, sc, bi, diff_ld_f4_stream(xm, x4 + 0u), acc);
                    acc = dot_affine8_u32_f4(wv.y, sc, bi, diff_ld_f4_stream(xm, x4 + 1u), acc);
                    acc = dot_affine8_u32_f4(wv.z, sc, bi, diff_ld_f4_stream(xm, x4 + 2u), acc);
                    acc = dot_affine8_u32_f4(wv.w, sc, bi, diff_ld_f4_stream(xm, x4 + 3u), acc);
                }
            } else {
                const uint32_t mask = (1u << bits) - 1u;
                for (uint32_t c = lane; c < K; c += 32u) {
                    const uint32_t bit = c * bits;
                    const uint32_t q = (wr[bit >> 5u] >> (bit & 31u)) & mask;
                    const uint32_t g = c / gs;
                    acc = fmaf(fmaf(static_cast<float>(q), dev_bf16_to_f32(sr[g]), dev_bf16_to_f32(br[g])), xm[c], acc);
                }
            }
        } else if (kind == WK_MXFP4) {
            const uint32_t w_row_bytes = (K + 1u) >> 1u;
            const uint32_t s_row_bytes = (K + 31u) >> 5u;
            const uint8_t* wr = reinterpret_cast<const uint8_t*>(w) + static_cast<size_t>(row) * w_row_bytes;
            const uint8_t* sr = reinterpret_cast<const uint8_t*>(s) + static_cast<size_t>(row) * s_row_bytes;
            for (uint32_t c = lane; c < K; c += 32u) {
                const uint8_t byte = __ldg(wr + (c >> 1u));
                const uint32_t nib = ((c & 1u) == 0u) ? (byte & 0x0Fu) : (byte >> 4u);
                const float sc = bloodengine::cuda_math::decode_ue8m0_f32(__ldg(sr + (c >> 5u)));
                acc = fmaf(bloodengine::cuda_math::decode_e2m1_f32(nib) * sc, xm[c], acc);
            }
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0u) y[static_cast<size_t>(m) * N + row] = acc + (bias ? bias[row] : 0.0f);
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_add_bias_rows(
    float* __restrict__ y, const float* __restrict__ bias, uint32_t M, uint32_t N)
{
    BE_PDL_ENTRY();
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * N;
    if (idx < tot) y[idx] += __ldg(&bias[idx % N]);
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_embed_lookup(
    uint32_t kind, const void* __restrict__ w, const void* __restrict__ s, const void* __restrict__ b,
    const int32_t* __restrict__ ids, float* __restrict__ out,
    uint32_t M, uint32_t H, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    BE_PDL_ENTRY();
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t m = blockIdx.y;
    if (c < H && m < M) {
        size_t tok = static_cast<size_t>(ids[m]);
        float v = 0.0f;
        if (kind == WK_BF16) {
            v = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(w)[tok * H + c]);
        } else if (kind == WK_F32) {
            v = reinterpret_cast<const float*>(w)[tok * H + c];
        } else if (kind == WK_AFFINE) {
            const uint32_t* wr = reinterpret_cast<const uint32_t*>(w) + tok * wpr;
            uint32_t gpr = H / gs, g = c / gs, bit = c * bits;
            uint32_t q = (wr[bit >> 5u] >> (bit & 31u)) & ((1u << bits) - 1u);
            float sc = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(s)[tok * gpr + g]);
            float bi = dev_bf16_to_f32(reinterpret_cast<const uint16_t*>(b)[tok * gpr + g]);
            v = fmaf(static_cast<float>(q), sc, bi);
        }
        out[static_cast<size_t>(m) * H + c] = v;
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_rmsnorm_rows(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    uint32_t M, uint32_t H, float eps)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float sm[8];
    uint32_t row = blockIdx.x;
    if (row < M) {
        const float* xr = x + static_cast<size_t>(row) * H;
        float* yr = out + static_cast<size_t>(row) * H;
        const bool vec4 = (x != out) && ((H & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(yr) & 15ULL) == 0ULL) &&
                          (!w || ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL));
        const uint32_t H4 = H >> 2u;
        float ss = 0.0f;
        if (vec4) {
            for (uint32_t i = threadIdx.x; i < H4; i += 256u) {
                const float4 v = diff_ld_f4_stream(xr, i);
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        } else {
            for (uint32_t i = threadIdx.x; i < H; i += 256u) { float v = xr[i]; ss = fmaf(v, v, ss); }
        }
        uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
        if (lane == 0u) sm[warp] = ss;
        __syncthreads();
        const float4 s_lo = *reinterpret_cast<const float4*>(&sm[0]);
        const float4 s_hi = *reinterpret_cast<const float4*>(&sm[4]);
        const float inv = rsqrtf((((s_lo.x + s_lo.y) + (s_lo.z + s_lo.w)) +
                                  ((s_hi.x + s_hi.y) + (s_hi.z + s_hi.w))) / static_cast<float>(H) + eps);
        if (vec4) {
            float4* yr4 = reinterpret_cast<float4*>(yr);
            for (uint32_t i = threadIdx.x; i < H4; i += 256u) {
                const float4 xv = diff_ld_f4_stream(xr, i);
                if (w) {
                    const float4 wv = diff_ld_f4_stream(w, i);
                    yr4[i] = make_float4(xv.x * inv * wv.x, xv.y * inv * wv.y,
                                         xv.z * inv * wv.z, xv.w * inv * wv.w);
                } else {
                    yr4[i] = make_float4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
                }
            }
        } else {
            for (uint32_t i = threadIdx.x; i < H; i += 256u) yr[i] = xr[i] * inv * (w ? w[i] : 1.0f);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(32, 16) void k_head_rmsnorm(
    float* __restrict__ x, const float* __restrict__ w, uint32_t M, uint32_t nh, uint32_t hd, float eps)
{
    BE_PDL_ENTRY();
    uint32_t h = blockIdx.x, m = blockIdx.y, lane = threadIdx.x;
    if (h < nh && m < M) {
        float* xp = x + (static_cast<size_t>(m) * nh + h) * hd;
        float ss = 0.0f;
        for (uint32_t d = lane; d < hd; d += 32u) { float v = xp[d]; ss = fmaf(v, v, ss); }
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
        float inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, ss, 0) / static_cast<float>(hd) + eps);
        for (uint32_t d = lane; d < hd; d += 32u) xp[d] *= inv * w[d];
    }
    BE_PDL_TAIL();
}

/* Fused per-head RMSNorm + Adjacent-pair Complex RoPE (1 warp/head, 1 float4 load+store for hd=128) */
static __global__ __launch_bounds__(32, 16) void k_head_rmsnorm_rope_pairs(
    float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    uint32_t S, uint32_t nh, uint32_t hd, float eps)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x, s = blockIdx.y, lane = threadIdx.x;
    if (h < nh && s < S) {
        float* xp = x + (static_cast<size_t>(s) * nh + h) * hd;
        const uint32_t pairs = hd >> 1u;
        const float* cp = cos_tab + static_cast<size_t>(s) * pairs;
        const float* sp = sin_tab + static_cast<size_t>(s) * pairs;
        if (hd == 128u && ((reinterpret_cast<uintptr_t>(xp) & 15ULL) == 0ULL) &&
            ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL)) {
            const float4 xv = diff_ld_f4_stream(xp, lane);
            const float4 wv = diff_ld_f4_stream(w, lane);
            float ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
            const float inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, ss, 0) * (1.0f / 128.0f) + eps);
            const float n0 = xv.x * inv * wv.x;
            const float n1 = xv.y * inv * wv.y;
            const float n2 = xv.z * inv * wv.z;
            const float n3 = xv.w * inv * wv.w;
            const uint32_t p0 = lane << 1u;
            const float c0 = __ldg(&cp[p0]),      s0 = __ldg(&sp[p0]);
            const float c1 = __ldg(&cp[p0 + 1u]), s1 = __ldg(&sp[p0 + 1u]);
            reinterpret_cast<float4*>(xp)[lane] = make_float4(
                n0 * c0 - n1 * s0, n0 * s0 + n1 * c0,
                n2 * c1 - n3 * s1, n2 * s1 + n3 * c1);
        } else {
            float ss = 0.0f;
            for (uint32_t d = lane; d < hd; d += 32u) { const float v = xp[d]; ss = fmaf(v, v, ss); }
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
            const float inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, ss, 0) / static_cast<float>(hd) + eps);
            for (uint32_t p = lane; p < pairs; p += 32u) {
                const float n0 = xp[2u * p]      * inv * w[2u * p];
                const float n1 = xp[2u * p + 1u] * inv * w[2u * p + 1u];
                const float c = cp[p], sn = sp[p];
                xp[2u * p]      = n0 * c - n1 * sn;
                xp[2u * p + 1u] = n0 * sn + n1 * c;
            }
        }
    }
    BE_PDL_TAIL();
}

/* LayerNorm with optional affine (w, b) OR AdaLN modulation (1 + mod_scale) * ln + mod_shift (LDS.128, 2-barrier) */
static __global__ __launch_bounds__(256, 4) void k_layernorm_mod(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    const float* __restrict__ mod_scale, const float* __restrict__ mod_shift,
    float* __restrict__ out, uint32_t M, uint32_t H, float eps)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float sm_sum[8];
    __shared__ __align__(16) float sm_sq[8];
    uint32_t row = blockIdx.x;
    if (row < M) {
        const float* xr = x + static_cast<size_t>(row) * H;
        float* yr = out + static_cast<size_t>(row) * H;
        const bool vec4 = (x != out) && ((H & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(yr) & 15ULL) == 0ULL) &&
                          (!w || ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL)) &&
                          (!b || ((reinterpret_cast<uintptr_t>(b) & 15ULL) == 0ULL)) &&
                          (!mod_scale || ((reinterpret_cast<uintptr_t>(mod_scale) & 15ULL) == 0ULL)) &&
                          (!mod_shift || ((reinterpret_cast<uintptr_t>(mod_shift) & 15ULL) == 0ULL));
        const uint32_t H4 = H >> 2u;
        float s1 = 0.0f;
        if (vec4) {
            for (uint32_t i = threadIdx.x; i < H4; i += 256u) {
                const float4 v = diff_ld_f4_stream(xr, i);
                s1 += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < H; i += 256u) s1 += xr[i];
        }
        uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
        for (int off = 16; off > 0; off >>= 1) s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off);
        if (lane == 0u) sm_sum[warp] = s1;
        __syncthreads();
        const float4 m_lo = *reinterpret_cast<const float4*>(&sm_sum[0]);
        const float4 m_hi = *reinterpret_cast<const float4*>(&sm_sum[4]);
        const float mean = (((m_lo.x + m_lo.y) + (m_lo.z + m_lo.w)) +
                            ((m_hi.x + m_hi.y) + (m_hi.z + m_hi.w))) / static_cast<float>(H);
        float s2 = 0.0f;
        if (vec4) {
            for (uint32_t i = threadIdx.x; i < H4; i += 256u) {
                const float4 v = diff_ld_f4_stream(xr, i);
                const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
                s2 = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, s2))));
            }
        } else {
            for (uint32_t i = threadIdx.x; i < H; i += 256u) { float d = xr[i] - mean; s2 = fmaf(d, d, s2); }
        }
        for (int off = 16; off > 0; off >>= 1) s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off);
        if (lane == 0u) sm_sq[warp] = s2;
        __syncthreads();
        const float4 v_lo = *reinterpret_cast<const float4*>(&sm_sq[0]);
        const float4 v_hi = *reinterpret_cast<const float4*>(&sm_sq[4]);
        const float inv = rsqrtf((((v_lo.x + v_lo.y) + (v_lo.z + v_lo.w)) +
                                  ((v_hi.x + v_hi.y) + (v_hi.z + v_hi.w))) / static_cast<float>(H) + eps);
        if (vec4) {
            float4* yr4 = reinterpret_cast<float4*>(yr);
            for (uint32_t i = threadIdx.x; i < H4; i += 256u) {
                const float4 xv = diff_ld_f4_stream(xr, i);
                float n0 = (xv.x - mean) * inv;
                float n1 = (xv.y - mean) * inv;
                float n2 = (xv.z - mean) * inv;
                float n3 = (xv.w - mean) * inv;
                if (w) {
                    const float4 wv = diff_ld_f4_stream(w, i);
                    if (b) {
                        const float4 bv = diff_ld_f4_stream(b, i);
                        n0 = fmaf(n0, wv.x, bv.x); n1 = fmaf(n1, wv.y, bv.y);
                        n2 = fmaf(n2, wv.z, bv.z); n3 = fmaf(n3, wv.w, bv.w);
                    } else {
                        n0 *= wv.x; n1 *= wv.y; n2 *= wv.z; n3 *= wv.w;
                    }
                }
                if (mod_scale) {
                    const float4 sv = diff_ld_f4_stream(mod_scale, i);
                    const float4 tv = diff_ld_f4_stream(mod_shift, i);
                    n0 = fmaf(n0, 1.0f + sv.x, tv.x);
                    n1 = fmaf(n1, 1.0f + sv.y, tv.y);
                    n2 = fmaf(n2, 1.0f + sv.z, tv.z);
                    n3 = fmaf(n3, 1.0f + sv.w, tv.w);
                }
                yr4[i] = make_float4(n0, n1, n2, n3);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < H; i += 256u) {
                float n = (xr[i] - mean) * inv;
                if (w) n = n * w[i] + (b ? b[i] : 0.0f);
                if (mod_scale) n = n * (1.0f + mod_scale[i]) + mod_shift[i];
                yr[i] = n;
            }
        }
    }
    BE_PDL_TAIL();
}

/* NeoX split-half RoPE for Qwen3 text encoder (with right-padding valid_len clamping!) */
static __global__ __launch_bounds__(64, 8) void k_qwen3_rope(
    float* __restrict__ x, uint32_t M, uint32_t m_off, uint32_t valid_len, uint32_t nh, uint32_t hd, float theta)
{
    BE_PDL_ENTRY();
    uint32_t h = blockIdx.x, m = blockIdx.y;
    if (h < nh && m < M) {
        uint32_t half_d = hd >> 1u;
        uint32_t m_abs = m_off + m;
        uint32_t pos = (m_abs < valid_len) ? m_abs : (valid_len > 0 ? valid_len - 1u : 0u);
        float* xp = x + (static_cast<size_t>(m) * nh + h) * hd;
        for (uint32_t p = threadIdx.x; p < half_d; p += 64u) {
            float ang = static_cast<float>(pos) * powf(theta, -static_cast<float>(2u * p) / static_cast<float>(hd));
            float s = 0.0f, c = 1.0f;
            bloodengine::cuda_math::be_sincosf_zerostack(ang, &s, &c);
            float x0 = xp[p], x1 = xp[p + half_d];
            xp[p] = x0 * c - x1 * s;
            xp[p + half_d] = x0 * s + x1 * c;
        }
    }
    BE_PDL_TAIL();
}

/* Adjacent-pair (2*p, 2*p+1) precomputed [S, hd/2] cos/sin RoPE for FLUX.2 4D & Wan 3D */
static __global__ __launch_bounds__(64, 8) void k_apply_rope_pairs(
    float* __restrict__ x, const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
    uint32_t S, uint32_t nh, uint32_t hd)
{
    BE_PDL_ENTRY();
    uint32_t h = blockIdx.x, s = blockIdx.y;
    if (h < nh && s < S) {
        uint32_t pairs = hd >> 1u;
        float* xp = x + (static_cast<size_t>(s) * nh + h) * hd;
        const float* cp = cos_tab + static_cast<size_t>(s) * pairs;
        const float* sp = sin_tab + static_cast<size_t>(s) * pairs;
        for (uint32_t p = threadIdx.x; p < pairs; p += 64u) {
            float c = cp[p], sn = sp[p];
            float x0 = xp[2u * p], x1 = xp[2u * p + 1u];
            xp[2u * p]     = x0 * c - x1 * sn;
            xp[2u * p + 1u] = x0 * sn + x1 * c;
        }
    }
    BE_PDL_TAIL();
}

static __device__ __forceinline__ float diff_rope3d_angle(
    uint32_t p, uint32_t t, uint32_t y, uint32_t x,
    uint32_t pT, uint32_t pH, uint32_t dT, uint32_t dH, uint32_t dW, float log_theta)
{
    float pos = 0.0f;
    float frac = 0.0f;
    if (p < pT) {
        pos = static_cast<float>(t);
        frac = static_cast<float>(p << 1u) / static_cast<float>(dT);
    } else if (p < pT + pH) {
        pos = static_cast<float>(y);
        frac = static_cast<float>((p - pT) << 1u) / static_cast<float>(dH);
    } else {
        pos = static_cast<float>(x);
        frac = static_cast<float>((p - pT - pH) << 1u) / static_cast<float>(dW);
    }
    return pos * expf(-log_theta * frac);
}

/* Fused 3D Factorized Video RoPE (T, H, W axes e.g. [44,42,42] or [48,40,40] across HD=128) +
 * per-head Q/K RMSNorm in ONE strict-PDL kernel (warp 0 = Q, warp 1 = K; 0 SMEM, 0 stack, 0 spills!). */
static __global__ __launch_bounds__(64, 8) void k_diff_rope3d_qk_pdl(
    float*       __restrict__ Q,       /* [S, nh, 128] */
    float*       __restrict__ K,       /* [S, nh, 128] (nullable for Q-only) */
    const float* __restrict__ w_q,     /* [128] or [nh * 128] (nullable) */
    const float* __restrict__ w_k,     /* [128] or [nh * 128] (nullable) */
    uint32_t S_chunk, uint32_t s_offset,
    uint32_t H_p, uint32_t W_p,
    uint32_t nh, uint32_t dT, uint32_t dH, uint32_t dW,
    float log_theta, float eps, uint32_t per_head_weight)
{
    BE_PDL_ENTRY();
    const uint32_t h = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    if (h < nh && s < S_chunk && (warp == 0u || K != nullptr)) {
        const uint32_t tok = s_offset + s;
        const uint32_t gx  = tok % W_p;
        const uint32_t tmp = tok / W_p;
        const uint32_t gy  = tmp % H_p;
        const uint32_t gt  = tmp / H_p;
        const uint32_t pT  = dT >> 1u;
        const uint32_t pH  = dH >> 1u;

        float* xp = (warp == 0u ? Q : K) + (static_cast<size_t>(s) * nh + h) * 128u;
        const float* wp_base = (warp == 0u) ? w_q : w_k;
        const float* wp = wp_base ? (wp_base + (per_head_weight ? 0u : (static_cast<size_t>(h) * 128u))) : nullptr;

        float4 xv;
        const bool x_al16 = ((reinterpret_cast<uintptr_t>(xp) & 15ULL) == 0ULL);
        if (x_al16) {
            xv = diff_ld_f4_stream(xp, lane);
        } else {
            const float* p = xp + (lane << 2u);
            xv = make_float4(p[0], p[1], p[2], p[3]);
        }
        float ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, xv.w * xv.w)));
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xFFFFFFFFu, ss, off);
        const float inv = rsqrtf(__shfl_sync(0xFFFFFFFFu, ss, 0) * (1.0f / 128.0f) + eps);

        float4 wv = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        if (wp) {
            if ((reinterpret_cast<uintptr_t>(wp) & 15ULL) == 0ULL) {
                wv = diff_ld_f4_stream(wp, lane);
            } else {
                const float* p = wp + (lane << 2u);
                wv = make_float4(p[0], p[1], p[2], p[3]);
            }
        }
        const float n0 = xv.x * inv * wv.x;
        const float n1 = xv.y * inv * wv.y;
        const float n2 = xv.z * inv * wv.z;
        const float n3 = xv.w * inv * wv.w;

        const uint32_t p0 = lane << 1u;
        const float ang0 = diff_rope3d_angle(p0,      gt, gy, gx, pT, pH, dT, dH, dW, log_theta);
        const float ang1 = diff_rope3d_angle(p0 + 1u, gt, gy, gx, pT, pH, dT, dH, dW, log_theta);
        float s0 = 0.0f, c0 = 1.0f, s1 = 0.0f, c1 = 1.0f;
        bloodengine::cuda_math::be_sincosf_zerostack(ang0, &s0, &c0);
        bloodengine::cuda_math::be_sincosf_zerostack(ang1, &s1, &c1);

        const float4 out = make_float4(
            fmaf(n0, c0, -n1 * s0), fmaf(n0, s0, n1 * c0),
            fmaf(n2, c1, -n3 * s1), fmaf(n2, s1, n3 * c1));
        if (x_al16) {
            reinterpret_cast<float4*>(xp)[lane] = out;
        } else {
            float* p = xp + (lane << 2u);
            p[0] = out.x; p[1] = out.y; p[2] = out.z; p[3] = out.w;
        }
    }
    BE_PDL_TAIL();
}

/* Fused Zero-Sync AdaLN Modulate: out = (1 + scale_a + scale_b) * LN(x) + (shift_a + shift_b).
 * Eliminates per-block d_bmod copies + adds; LDS.128 2-barrier, LDG.128.NA, strict PDL, 0 spills. */
static __global__ __launch_bounds__(256, 4) void k_diff_adaln_modulate_pdl(
    const float* __restrict__ x,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b, /* nullable */
    const float* __restrict__ shift_a,
    const float* __restrict__ shift_b, /* nullable */
    float*       __restrict__ out,
    uint32_t M, uint32_t H, float eps)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float sm_sum[8];
    __shared__ __align__(16) float sm_sq[8];
    const uint32_t row = blockIdx.x;
    if (row < M && H > 0u) {
        const float* xr = x + static_cast<size_t>(row) * H;
        float* yr = out + static_cast<size_t>(row) * H;
        const bool vec4 = (x != out) && ((H & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(yr) & 15ULL) == 0ULL) &&
                          (!scale_a || ((reinterpret_cast<uintptr_t>(scale_a) & 15ULL) == 0ULL)) &&
                          (!scale_b || ((reinterpret_cast<uintptr_t>(scale_b) & 15ULL) == 0ULL)) &&
                          (!shift_a || ((reinterpret_cast<uintptr_t>(shift_a) & 15ULL) == 0ULL)) &&
                          (!shift_b || ((reinterpret_cast<uintptr_t>(shift_b) & 15ULL) == 0ULL));
        const uint32_t H4 = H >> 2u;
        float s1 = 0.0f;
        if (vec4) {
            for (uint32_t i = threadIdx.x; i < H4; i += 256u) {
                const float4 v = diff_ld_f4_stream(xr, i);
                s1 += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            for (uint32_t i = threadIdx.x; i < H; i += 256u) s1 += xr[i];
        }
        const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
        for (int off = 16; off > 0; off >>= 1) s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off);
        if (lane == 0u) sm_sum[warp] = s1;
        __syncthreads();
        const float4 m_lo = *reinterpret_cast<const float4*>(&sm_sum[0]);
        const float4 m_hi = *reinterpret_cast<const float4*>(&sm_sum[4]);
        const float mean = (((m_lo.x + m_lo.y) + (m_lo.z + m_lo.w)) +
                            ((m_hi.x + m_hi.y) + (m_hi.z + m_hi.w))) / static_cast<float>(H);
        float s2 = 0.0f;
        if (vec4) {
            for (uint32_t i = threadIdx.x; i < H4; i += 256u) {
                const float4 v = diff_ld_f4_stream(xr, i);
                const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
                s2 = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, s2))));
            }
        } else {
            for (uint32_t i = threadIdx.x; i < H; i += 256u) { const float d = xr[i] - mean; s2 = fmaf(d, d, s2); }
        }
        for (int off = 16; off > 0; off >>= 1) s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off);
        if (lane == 0u) sm_sq[warp] = s2;
        __syncthreads();
        const float4 v_lo = *reinterpret_cast<const float4*>(&sm_sq[0]);
        const float4 v_hi = *reinterpret_cast<const float4*>(&sm_sq[4]);
        const float inv = rsqrtf((((v_lo.x + v_lo.y) + (v_lo.z + v_lo.w)) +
                                  ((v_hi.x + v_hi.y) + (v_hi.z + v_hi.w))) / static_cast<float>(H) + eps);
        if (vec4) {
            float4* yr4 = reinterpret_cast<float4*>(yr);
            for (uint32_t i = threadIdx.x; i < H4; i += 256u) {
                const float4 xv = diff_ld_f4_stream(xr, i);
                float4 sc = scale_a ? diff_ld_f4_stream(scale_a, i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (scale_b) {
                    const float4 sb = diff_ld_f4_stream(scale_b, i);
                    sc.x += sb.x; sc.y += sb.y; sc.z += sb.z; sc.w += sb.w;
                }
                float4 sh = shift_a ? diff_ld_f4_stream(shift_a, i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (shift_b) {
                    const float4 tb = diff_ld_f4_stream(shift_b, i);
                    sh.x += tb.x; sh.y += tb.y; sh.z += tb.z; sh.w += tb.w;
                }
                yr4[i] = make_float4(
                    fmaf((xv.x - mean) * inv, 1.0f + sc.x, sh.x),
                    fmaf((xv.y - mean) * inv, 1.0f + sc.y, sh.y),
                    fmaf((xv.z - mean) * inv, 1.0f + sc.z, sh.z),
                    fmaf((xv.w - mean) * inv, 1.0f + sc.w, sh.w));
            }
        } else {
            for (uint32_t i = threadIdx.x; i < H; i += 256u) {
                const float sc = (scale_a ? __ldg(&scale_a[i]) : 0.0f) + (scale_b ? __ldg(&scale_b[i]) : 0.0f);
                const float sh = (shift_a ? __ldg(&shift_a[i]) : 0.0f) + (shift_b ? __ldg(&shift_b[i]) : 0.0f);
                yr[i] = fmaf((xr[i] - mean) * inv, 1.0f + sc, sh);
            }
        }
    }
    BE_PDL_TAIL();
}

/* Fused Zero-Sync AdaLN Gated Residual: x += (gate_a + gate_b) * y (LDG.128.NA, strict PDL, 0 spills). */
static __global__ __launch_bounds__(256, 4) void k_diff_adaln_gate_residual_pdl(
    float*       __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ gate_a, /* nullable -> 1.0 */
    const float* __restrict__ gate_b, /* nullable */
    uint32_t M, uint32_t H)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = ((H & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL) &&
                      (!gate_a || ((reinterpret_cast<uintptr_t>(gate_a) & 15ULL) == 0ULL)) &&
                      (!gate_b || ((reinterpret_cast<uintptr_t>(gate_b) & 15ULL) == 0ULL));
    if (vec4) {
        const uint32_t H4 = H >> 2u;
        const size_t tot4 = static_cast<size_t>(M) * H4;
        float4* x4 = reinterpret_cast<float4*>(x);
        for (size_t i4 = tid; i4 < tot4; i4 += stride) {
            const float4 xv = diff_ld_f4_stream(x, i4);
            const float4 yv = diff_ld_f4_stream(y, i4);
            if (gate_a || gate_b) {
                const uint32_t c4 = static_cast<uint32_t>(i4 % H4);
                float4 gv = gate_a ? diff_ld_f4_stream(gate_a, c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (gate_b) {
                    const float4 gb = diff_ld_f4_stream(gate_b, c4);
                    gv.x += gb.x; gv.y += gb.y; gv.z += gb.z; gv.w += gb.w;
                }
                x4[i4] = make_float4(
                    fmaf(yv.x, gv.x, xv.x), fmaf(yv.y, gv.y, xv.y),
                    fmaf(yv.z, gv.z, xv.z), fmaf(yv.w, gv.w, xv.w));
            } else {
                x4[i4] = make_float4(xv.x + yv.x, xv.y + yv.y, xv.z + yv.z, xv.w + yv.w);
            }
        }
    } else {
        const size_t tot = static_cast<size_t>(M) * H;
        for (size_t idx = tid; idx < tot; idx += stride) {
            const uint32_t c = static_cast<uint32_t>(idx % H);
            const float g = (gate_a || gate_b)
                ? ((gate_a ? __ldg(&gate_a[c]) : 0.0f) + (gate_b ? __ldg(&gate_b[c]) : 0.0f))
                : 1.0f;
            x[idx] = fmaf(y[idx], g, x[idx]);
        }
    }
    BE_PDL_TAIL();
}

static __device__ __forceinline__ void diff_ldmatrix_x4(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

static __device__ __forceinline__ void diff_ldmatrix_x2(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

static __device__ __forceinline__ void diff_ldmatrix_x2_trans(uint32_t (&r)[2], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

static __device__ __forceinline__ void diff_ldmatrix_x4_trans(uint32_t (&r)[4], const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    (void)r; (void)p;
#endif
}

static __device__ __forceinline__ uint32_t diff_swz128_c8(uint32_t r, uint32_t c8) {
    return c8 ^ (r & 7u);
}

/* Blackwell Tensor-Core `mma.sync.aligned.m16n8k16` FlashAttention-2 body (HD in {64, 128}):
 *   - 128 threads/CTA (4 warps), BM = 64 queries/CTA (16/warp), BN = 32 keys/step
 *   - BF16 Q/K/V tiles in bank-conflict-free SMEM (`LD = HD + 8`), FP32 online softmax & accumulator
 *   - Supports arbitrary unaligned Sq, Sk, valid_k (e.g. 137, 317, 1025, 4097) and GQA (`kvh <= qh`)
 *   - Strict single-exit `BE_PDL_ENTRY()` / `BE_PDL_TAIL()`, 0 spills, 0 stack, 0 `__half2` */
template <uint32_t HD>
static __device__ __forceinline__ void diff_tc_flash_sdpa_body(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float*       __restrict__ O,
    uint32_t Sq, uint32_t Sk, uint32_t valid_k,
    uint32_t qh, uint32_t kvh, float scale)
{
    static_assert(HD == 64u || HD == 128u, "HD must be 64 or 128");
    constexpr uint32_t LD = HD + 8u;       /* 72 or 136 BF16: 16B aligned & 0-bank-conflict ldmatrix */
    constexpr uint32_t HD4 = HD >> 2u;     /* 16 or 32 float4s per row */
    constexpr uint32_t HD4_SHIFT = (HD == 128u) ? 5u : 4u;
    constexpr uint32_t D_TILES = HD >> 3u; /* 8 or 16 N-tiles of 8 */
    constexpr uint32_t K_STEPS = HD >> 4u; /* 4 or 8 K-steps of 16 */

    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_q[64][LD];
    __shared__ __align__(16) uint16_t s_k[32][LD];
    __shared__ __align__(16) uint16_t s_v[(HD == 64u) ? 32 : 1][LD];

    const uint32_t h = blockIdx.x;
    const uint32_t q_cta = blockIdx.y << 6u;
    if (h < qh && q_cta < Sq) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t warp  = tid >> 5u;
        const uint32_t lane  = tid & 31u;
        const uint32_t g     = lane >> 2u;
        const uint32_t t     = lane & 3u;
        const uint32_t kh    = (h * kvh) / qh;
        const uint32_t k_lim = (valid_k > 0u && valid_k < Sk) ? valid_k : Sk;
        const uint32_t q_stride = qh * HD;
        const uint32_t kv_stride = kvh * HD;
        const bool q_al16 = ((reinterpret_cast<uintptr_t>(Q) & 15ULL) == 0ULL);
        const bool k_al16 = ((reinterpret_cast<uintptr_t>(K) & 15ULL) == 0ULL);
        const bool v_al16 = ((reinterpret_cast<uintptr_t>(V) & 15ULL) == 0ULL);

        /* 1. Cooperatively stage Q[q_cta .. q_cta+63, HD] -> s_q[64][LD] as BF16 */
        for (uint32_t idx = tid; idx < (64u * HD4); idx += 128u) {
            const uint32_t qr  = idx >> HD4_SHIFT;
            const uint32_t qc4 = idx & (HD4 - 1u);
            const uint32_t gq  = q_cta + qr;
            uint2 pack = make_uint2(0u, 0u);
            if (gq < Sq) {
                const size_t base = static_cast<size_t>(gq) * q_stride + static_cast<size_t>(h) * HD;
                float4 fv;
                if (q_al16) {
                    fv = diff_ld_f4_stream(Q + base, qc4);
                } else {
                    const float* p = Q + base + (qc4 << 2u);
                    fv = make_float4(p[0], p[1], p[2], p[3]);
                }
                pack.x = bloodengine::cuda_math::pack_bf16x2_u32(fv.x, fv.y);
                pack.y = bloodengine::cuda_math::pack_bf16x2_u32(fv.z, fv.w);
            }
            *reinterpret_cast<uint2*>(&s_q[qr][qc4 << 2u]) = pack;
        }
        __syncthreads();

        float o0[D_TILES], o1[D_TILES], o2[D_TILES], o3[D_TILES];
        #pragma unroll
        for (uint32_t dd = 0u; dd < D_TILES; ++dd) {
            o0[dd] = 0.0f; o1[dd] = 0.0f; o2[dd] = 0.0f; o3[dd] = 0.0f;
        }
        float m_max0 = -1.0e30f, m_max1 = -1.0e30f;
        float l_sum0 = 0.0f,     l_sum1 = 0.0f;

        const uint32_t qr_base = warp << 4u;
        const uint32_t q_ldm_r = qr_base + (lane & 15u);
        const uint32_t q_ldm_c = (lane >> 4u) << 3u;
        const uint32_t k_ldm_r = lane & 7u;
        const uint32_t k_ldm_c = ((lane >> 3u) & 1u) << 3u;

        for (uint32_t k_base = 0u; k_base < k_lim; k_base += 32u) {
            const uint32_t bn = min(32u, k_lim - k_base);
            for (uint32_t idx = tid; idx < (32u * HD4); idx += 128u) {
                const uint32_t kr  = idx >> HD4_SHIFT;
                const uint32_t kc4 = idx & (HD4 - 1u);
                uint2 kp = make_uint2(0u, 0u);
                if (kr < bn) {
                    const size_t base = static_cast<size_t>(k_base + kr) * kv_stride + static_cast<size_t>(kh) * HD;
                    float4 kfv;
                    if (k_al16) {
                        kfv = diff_ld_f4_stream(K + base, kc4);
                    } else {
                        const float* p = K + base + (kc4 << 2u);
                        kfv = make_float4(p[0], p[1], p[2], p[3]);
                    }
                    kp.x = bloodengine::cuda_math::pack_bf16x2_u32(kfv.x, kfv.y);
                    kp.y = bloodengine::cuda_math::pack_bf16x2_u32(kfv.z, kfv.w);
                }
                *reinterpret_cast<uint2*>(&s_k[kr][kc4 << 2u]) = kp;
                if constexpr (HD == 64u) {
                    uint2 vp = make_uint2(0u, 0u);
                    if (kr < bn) {
                        const size_t base = static_cast<size_t>(k_base + kr) * kv_stride + static_cast<size_t>(kh) * HD;
                        float4 vfv;
                        if (v_al16) {
                            vfv = diff_ld_f4_stream(V + base, kc4);
                        } else {
                            const float* p = V + base + (kc4 << 2u);
                            vfv = make_float4(p[0], p[1], p[2], p[3]);
                        }
                        vp.x = bloodengine::cuda_math::pack_bf16x2_u32(vfv.x, vfv.y);
                        vp.y = bloodengine::cuda_math::pack_bf16x2_u32(vfv.z, vfv.w);
                    }
                    *reinterpret_cast<uint2*>(&s_v[kr][kc4 << 2u]) = vp;
                }
            }
            __syncthreads();

            /* 2. Tensor Core S[16, 32] = Q[16, HD] @ K[32, HD]^T */
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t kd = 0u; kd < K_STEPS; ++kd) {
                const uint32_t ko = kd << 4u;
                uint32_t qa[4];
                diff_ldmatrix_x4(qa, &s_q[q_ldm_r][ko + q_ldm_c]);
                #pragma unroll
                for (uint32_t ns = 0u; ns < 4u; ++ns) {
                    uint32_t kb[2];
                    diff_ldmatrix_x2(kb, &s_k[(ns << 3u) + k_ldm_r][ko + k_ldm_c]);
                    bloodengine::cuda_math::mma_m16n8k16_bf16(
                        s0[ns], s1[ns], s2[ns], s3[ns],
                        qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
                }
            }

            /* 3. Scale, bounds-mask, and FP32 online softmax across 4 threads per row */
            float rmax0 = -1.0e30f;
            float rmax1 = -1.0e30f;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t c0_k = (ns << 3u) + (t << 1u);
                const uint32_t c1_k = c0_k + 1u;
                s0[ns] = (c0_k < bn) ? (s0[ns] * scale) : -1.0e30f;
                s1[ns] = (c1_k < bn) ? (s1[ns] * scale) : -1.0e30f;
                s2[ns] = (c0_k < bn) ? (s2[ns] * scale) : -1.0e30f;
                s3[ns] = (c1_k < bn) ? (s3[ns] * scale) : -1.0e30f;
                rmax0 = fmaxf(rmax0, fmaxf(s0[ns], s1[ns]));
                rmax1 = fmaxf(rmax1, fmaxf(s2[ns], s3[ns]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

            const float m_new0 = fmaxf(m_max0, rmax0);
            const float m_new1 = fmaxf(m_max1, rmax1);
            const float alpha0 = (k_base == 0u) ? 0.0f : expf(m_max0 - m_new0);
            const float alpha1 = (k_base == 0u) ? 0.0f : expf(m_max1 - m_new1);

            float psum0 = 0.0f, psum1 = 0.0f;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t c0_k = (ns << 3u) + (t << 1u);
                const uint32_t c1_k = c0_k + 1u;
                s0[ns] = (c0_k < bn) ? expf(s0[ns] - m_new0) : 0.0f;
                s1[ns] = (c1_k < bn) ? expf(s1[ns] - m_new0) : 0.0f;
                s2[ns] = (c0_k < bn) ? expf(s2[ns] - m_new1) : 0.0f;
                s3[ns] = (c1_k < bn) ? expf(s3[ns] - m_new1) : 0.0f;
                psum0 += (s0[ns] + s1[ns]);
                psum1 += (s2[ns] + s3[ns]);
            }
            psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
            psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
            psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
            psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);

            l_sum0 = fmaf(l_sum0, alpha0, psum0);
            l_sum1 = fmaf(l_sum1, alpha1, psum1);
            m_max0 = m_new0;
            m_max1 = m_new1;

            #pragma unroll
            for (uint32_t dd = 0u; dd < D_TILES; ++dd) {
                o0[dd] *= alpha0; o1[dd] *= alpha0;
                o2[dd] *= alpha1; o3[dd] *= alpha1;
            }

            if constexpr (HD == 128u) {
                /* Reuse s_k SMEM for V -> 26.1 KiB SMEM (3 CTAs/SM = +50% Blackwell occupancy!) */
                __syncthreads();
                for (uint32_t idx = tid; idx < (32u * HD4); idx += 128u) {
                    const uint32_t kr  = idx >> HD4_SHIFT;
                    const uint32_t kc4 = idx & (HD4 - 1u);
                    uint2 vp = make_uint2(0u, 0u);
                    if (kr < bn) {
                        const size_t base = static_cast<size_t>(k_base + kr) * kv_stride + static_cast<size_t>(kh) * HD;
                        float4 vfv;
                        if (v_al16) {
                            vfv = diff_ld_f4_stream(V + base, kc4);
                        } else {
                            const float* p = V + base + (kc4 << 2u);
                            vfv = make_float4(p[0], p[1], p[2], p[3]);
                        }
                        vp.x = bloodengine::cuda_math::pack_bf16x2_u32(vfv.x, vfv.y);
                        vp.y = bloodengine::cuda_math::pack_bf16x2_u32(vfv.z, vfv.w);
                    }
                    *reinterpret_cast<uint2*>(&s_k[kr][kc4 << 2u]) = vp;
                }
                __syncthreads();
            }

            /* 4. Tensor Core O[16, HD] += P[16, 32] @ V[32, HD] (register-resident P -> m16n8k16) */
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t ns0 = ks << 1u;
                const uint32_t ns1 = ns0 + 1u;
                const uint32_t pa0 = bloodengine::cuda_math::pack_bf16x2_u32(s0[ns0], s1[ns0]);
                const uint32_t pa1 = bloodengine::cuda_math::pack_bf16x2_u32(s2[ns0], s3[ns0]);
                const uint32_t pa2 = bloodengine::cuda_math::pack_bf16x2_u32(s0[ns1], s1[ns1]);
                const uint32_t pa3 = bloodengine::cuda_math::pack_bf16x2_u32(s2[ns1], s3[ns1]);
                const uint32_t v_r = (ks << 4u) + (lane & 15u);
                #pragma unroll
                for (uint32_t dd = 0u; dd < D_TILES; ++dd) {
                    uint32_t vb[2];
                    const uint16_t* v_ptr = (HD == 64u) ? &s_v[v_r][dd << 3u] : &s_k[v_r][dd << 3u];
                    diff_ldmatrix_x2_trans(vb, v_ptr);
                    bloodengine::cuda_math::mma_m16n8k16_bf16(
                        o0[dd], o1[dd], o2[dd], o3[dd],
                        pa0, pa1, pa2, pa3, vb[0], vb[1]);
                }
            }
            __syncthreads();
        }

        const float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
        const float inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
        const uint32_t gq0 = q_cta + qr_base + g;
        const uint32_t gq1 = gq0 + 8u;
        const size_t o_base0 = static_cast<size_t>(gq0) * q_stride + static_cast<size_t>(h) * HD;
        const size_t o_base1 = static_cast<size_t>(gq1) * q_stride + static_cast<size_t>(h) * HD;
        #pragma unroll
        for (uint32_t dd = 0u; dd < D_TILES; ++dd) {
            const uint32_t dc = (dd << 3u) + (t << 1u);
            if (gq0 < Sq) {
                O[o_base0 + dc + 0u] = o0[dd] * inv0;
                O[o_base0 + dc + 1u] = o1[dd] * inv0;
            }
            if (gq1 < Sq) {
                O[o_base1 + dc + 0u] = o2[dd] * inv1;
                O[o_base1 + dc + 1u] = o3[dd] * inv1;
            }
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(128, 3) void k_diff_tc_flash_sdpa_d128(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    float* __restrict__ O, uint32_t Sq, uint32_t Sk, uint32_t valid_k,
    uint32_t qh, uint32_t kvh, float scale)
{
    diff_tc_flash_sdpa_body<128u>(Q, K, V, O, Sq, Sk, valid_k, qh, kvh, scale);
}

static __global__ __launch_bounds__(128, 4) void k_diff_tc_flash_sdpa_d64(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    float* __restrict__ O, uint32_t Sq, uint32_t Sk, uint32_t valid_k,
    uint32_t qh, uint32_t kvh, float scale)
{
    diff_tc_flash_sdpa_body<64u>(Q, K, V, O, Sq, Sk, valid_k, qh, kvh, scale);
}

/* Upgraded Blackwell TC FlashAttention-2 (HD=128) for long video sequences (S up to 32,760+):
 *   - BM = 128 queries/CTA (256 threads = 8 warps, 16 queries/warp -> 2x arithmetic intensity & 16 warps/SM!)
 *   - Head-coherent grid dim3((Sq+127)/128, qh): all SMs share K/V of the active head inside L2/L1!
 *   - XOR-swizzled bank-conflict-free SMEM: s_q[128][128] (32 KiB) + s_k[32][128] (8 KiB) + s_v[32][128] (8 KiB)
 *     = 48 KiB -> 2 CTAs/SM = 16 warps/SM on GB10, ONLY 2 __syncthreads()/tile!
 *   - Hardware MUFU.EX2 (`exp2f`) online softmax + ldmatrix.x4 / ldmatrix.x4.trans + mma.m16n8k16.bf16
 *   - Strict single-exit PDL, 0 spills, 0 stack across sm_100a/103a/120a/121a */
static __global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(256, 2)
#else
__launch_bounds__(256, 1)
#endif
void k_diff_tc_flash_attn_hd128_pdl(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float*       __restrict__ O,
    uint32_t Sq, uint32_t Sk, uint32_t valid_k,
    uint32_t qh, uint32_t kvh, float scale)
{
    constexpr uint32_t HD = 128u;
    constexpr uint32_t D_TILES = 16u;
    constexpr uint32_t K_STEPS = 8u;
    constexpr float kLog2E = 1.4426950408889634f;

    BE_PDL_ENTRY();
    __shared__ __align__(16) uint16_t s_q[128][HD];
    __shared__ __align__(16) uint16_t s_k[32][HD];
    __shared__ __align__(16) uint16_t s_v[32][HD];

    const uint32_t q_cta = blockIdx.x << 7u;
    const uint32_t h     = blockIdx.y;
    if (h < qh && q_cta < Sq) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t warp  = tid >> 5u;
        const uint32_t lane  = tid & 31u;
        const uint32_t g     = lane >> 2u;
        const uint32_t t     = lane & 3u;
        const uint32_t kh    = (h * kvh) / qh;
        const uint32_t k_lim = (valid_k > 0u && valid_k < Sk) ? valid_k : Sk;
        const uint32_t q_stride = qh * HD;
        const uint32_t kv_stride = kvh * HD;
        const float scale_log2 = scale * kLog2E;
        const bool q_al16 = ((reinterpret_cast<uintptr_t>(Q) & 15ULL) == 0ULL);
        const bool k_al16 = ((reinterpret_cast<uintptr_t>(K) & 15ULL) == 0ULL);
        const bool v_al16 = ((reinterpret_cast<uintptr_t>(V) & 15ULL) == 0ULL);
        const bool o_al8  = ((reinterpret_cast<uintptr_t>(O) & 7ULL) == 0ULL);

        auto load_f4_cached = [](const float* base, uint32_t idx4, bool al16) -> float4 {
            if (al16) return diff_ld_f4_ef(base, idx4);
            const float* p = base + (idx4 << 2u);
            return make_float4(p[0], p[1], p[2], p[3]);
        };

        /* Stage Q[128, 128] -> XOR-swizzled s_q[128][128] as BF16 (8 uint4/thread) */
        for (uint32_t idx = tid; idx < 128u * 16u; idx += 256u) {
            const uint32_t qr = idx >> 4u;
            const uint32_t c8 = idx & 15u;
            const uint32_t gq = q_cta + qr;
            uint4 pack = make_uint4(0u, 0u, 0u, 0u);
            if (gq < Sq) {
                const float* bp = Q + static_cast<size_t>(gq) * q_stride + static_cast<size_t>(h) * HD;
                const float4 f0 = load_f4_cached(bp, c8 * 2u,      q_al16);
                const float4 f1 = load_f4_cached(bp, c8 * 2u + 1u, q_al16);
                pack.x = bloodengine::cuda_math::pack_bf16x2_u32(f0.x, f0.y);
                pack.y = bloodengine::cuda_math::pack_bf16x2_u32(f0.z, f0.w);
                pack.z = bloodengine::cuda_math::pack_bf16x2_u32(f1.x, f1.y);
                pack.w = bloodengine::cuda_math::pack_bf16x2_u32(f1.z, f1.w);
            }
            *reinterpret_cast<uint4*>(&s_q[qr][diff_swz128_c8(qr, c8) << 3u]) = pack;
        }
        __syncthreads();

        float o0[D_TILES], o1[D_TILES], o2[D_TILES], o3[D_TILES];
        #pragma unroll
        for (uint32_t dd = 0u; dd < D_TILES; ++dd) {
            o0[dd] = 0.0f; o1[dd] = 0.0f; o2[dd] = 0.0f; o3[dd] = 0.0f;
        }
        float m_max0 = -1.0e30f, m_max1 = -1.0e30f;
        float l_sum0 = 0.0f,     l_sum1 = 0.0f;

        const uint32_t qr_base  = warp << 4u;
        const uint32_t q_ldm_r  = qr_base + (lane & 15u);
        const uint32_t q_ldm_c8 = lane >> 4u;
        const uint32_t k_ldm_r  = lane & 7u;
        const uint32_t k_ldm_c8 = (lane >> 3u) & 1u;
        const uint32_t k_ldm_p  = lane >> 4u;

        for (uint32_t k_base = 0u; k_base < k_lim; k_base += 32u) {
            const uint32_t bn = min(32u, k_lim - k_base);
            for (uint32_t idx = tid; idx < 32u * 16u; idx += 256u) {
                const uint32_t kr = idx >> 4u;
                const uint32_t c8 = idx & 15u;
                uint4 kp = make_uint4(0u, 0u, 0u, 0u);
                uint4 vp = make_uint4(0u, 0u, 0u, 0u);
                if (kr < bn) {
                    const size_t base = static_cast<size_t>(k_base + kr) * kv_stride + static_cast<size_t>(kh) * HD;
                    const float4 kf0 = load_f4_cached(K + base, c8 * 2u,      k_al16);
                    const float4 kf1 = load_f4_cached(K + base, c8 * 2u + 1u, k_al16);
                    const float4 vf0 = load_f4_cached(V + base, c8 * 2u,      v_al16);
                    const float4 vf1 = load_f4_cached(V + base, c8 * 2u + 1u, v_al16);
                    kp.x = bloodengine::cuda_math::pack_bf16x2_u32(kf0.x, kf0.y);
                    kp.y = bloodengine::cuda_math::pack_bf16x2_u32(kf0.z, kf0.w);
                    kp.z = bloodengine::cuda_math::pack_bf16x2_u32(kf1.x, kf1.y);
                    kp.w = bloodengine::cuda_math::pack_bf16x2_u32(kf1.z, kf1.w);
                    vp.x = bloodengine::cuda_math::pack_bf16x2_u32(vf0.x, vf0.y);
                    vp.y = bloodengine::cuda_math::pack_bf16x2_u32(vf0.z, vf0.w);
                    vp.z = bloodengine::cuda_math::pack_bf16x2_u32(vf1.x, vf1.y);
                    vp.w = bloodengine::cuda_math::pack_bf16x2_u32(vf1.z, vf1.w);
                }
                const uint32_t swc = diff_swz128_c8(kr, c8) << 3u;
                *reinterpret_cast<uint4*>(&s_k[kr][swc]) = kp;
                *reinterpret_cast<uint4*>(&s_v[kr][swc]) = vp;
            }
            __syncthreads();

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t kd = 0u; kd < K_STEPS; ++kd) {
                uint32_t qa[4];
                diff_ldmatrix_x4(qa, &s_q[q_ldm_r][diff_swz128_c8(q_ldm_r, kd * 2u + q_ldm_c8) << 3u]);
                #pragma unroll
                for (uint32_t np = 0u; np < 2u; ++np) {
                    const uint32_t kr = (np << 4u) + (k_ldm_p << 3u) + k_ldm_r;
                    uint32_t kb[4];
                    diff_ldmatrix_x4(kb, &s_k[kr][diff_swz128_c8(kr, kd * 2u + k_ldm_c8) << 3u]);
                    bloodengine::cuda_math::mma_m16n8k16_bf16(
                        s0[np * 2u + 0u], s1[np * 2u + 0u], s2[np * 2u + 0u], s3[np * 2u + 0u],
                        qa[0], qa[1], qa[2], qa[3], kb[0], kb[1]);
                    bloodengine::cuda_math::mma_m16n8k16_bf16(
                        s0[np * 2u + 1u], s1[np * 2u + 1u], s2[np * 2u + 1u], s3[np * 2u + 1u],
                        qa[0], qa[1], qa[2], qa[3], kb[2], kb[3]);
                }
            }

            float rmax0 = -1.0e30f;
            float rmax1 = -1.0e30f;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t c0_k = (ns << 3u) + (t << 1u);
                const uint32_t c1_k = c0_k + 1u;
                s0[ns] = (c0_k < bn) ? (s0[ns] * scale_log2) : -1.0e30f;
                s1[ns] = (c1_k < bn) ? (s1[ns] * scale_log2) : -1.0e30f;
                s2[ns] = (c0_k < bn) ? (s2[ns] * scale_log2) : -1.0e30f;
                s3[ns] = (c1_k < bn) ? (s3[ns] * scale_log2) : -1.0e30f;
                rmax0 = fmaxf(rmax0, fmaxf(s0[ns], s1[ns]));
                rmax1 = fmaxf(rmax1, fmaxf(s2[ns], s3[ns]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

            const float m_new0 = fmaxf(m_max0, rmax0);
            const float m_new1 = fmaxf(m_max1, rmax1);
            const float alpha0 = (k_base == 0u) ? 0.0f : exp2f(m_max0 - m_new0);
            const float alpha1 = (k_base == 0u) ? 0.0f : exp2f(m_max1 - m_new1);

            float psum0 = 0.0f, psum1 = 0.0f;
            #pragma unroll
            for (uint32_t ns = 0u; ns < 4u; ++ns) {
                const uint32_t c0_k = (ns << 3u) + (t << 1u);
                const uint32_t c1_k = c0_k + 1u;
                s0[ns] = (c0_k < bn) ? exp2f(s0[ns] - m_new0) : 0.0f;
                s1[ns] = (c1_k < bn) ? exp2f(s1[ns] - m_new0) : 0.0f;
                s2[ns] = (c0_k < bn) ? exp2f(s2[ns] - m_new1) : 0.0f;
                s3[ns] = (c1_k < bn) ? exp2f(s3[ns] - m_new1) : 0.0f;
                psum0 += (s0[ns] + s1[ns]);
                psum1 += (s2[ns] + s3[ns]);
            }
            psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 1);
            psum0 += __shfl_xor_sync(0xFFFFFFFFu, psum0, 2);
            psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 1);
            psum1 += __shfl_xor_sync(0xFFFFFFFFu, psum1, 2);

            l_sum0 = fmaf(l_sum0, alpha0, psum0);
            l_sum1 = fmaf(l_sum1, alpha1, psum1);
            m_max0 = m_new0;
            m_max1 = m_new1;

            #pragma unroll
            for (uint32_t dd = 0u; dd < D_TILES; ++dd) {
                o0[dd] *= alpha0; o1[dd] *= alpha0;
                o2[dd] *= alpha1; o3[dd] *= alpha1;
            }

            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t ns0 = ks << 1u;
                const uint32_t ns1 = ns0 + 1u;
                const uint32_t pa0 = bloodengine::cuda_math::pack_bf16x2_u32(s0[ns0], s1[ns0]);
                const uint32_t pa1 = bloodengine::cuda_math::pack_bf16x2_u32(s2[ns0], s3[ns0]);
                const uint32_t pa2 = bloodengine::cuda_math::pack_bf16x2_u32(s0[ns1], s1[ns1]);
                const uint32_t pa3 = bloodengine::cuda_math::pack_bf16x2_u32(s2[ns1], s3[ns1]);
                const uint32_t v_r = (ks << 4u) + (lane & 15u);
                const uint32_t v_c = lane >> 4u;
                #pragma unroll
                for (uint32_t dp = 0u; dp < 8u; ++dp) {
                    uint32_t vb[4];
                    diff_ldmatrix_x4_trans(vb, &s_v[v_r][diff_swz128_c8(v_r, dp * 2u + v_c) << 3u]);
                    bloodengine::cuda_math::mma_m16n8k16_bf16(
                        o0[dp * 2u + 0u], o1[dp * 2u + 0u], o2[dp * 2u + 0u], o3[dp * 2u + 0u],
                        pa0, pa1, pa2, pa3, vb[0], vb[1]);
                    bloodengine::cuda_math::mma_m16n8k16_bf16(
                        o0[dp * 2u + 1u], o1[dp * 2u + 1u], o2[dp * 2u + 1u], o3[dp * 2u + 1u],
                        pa0, pa1, pa2, pa3, vb[2], vb[3]);
                }
            }
            __syncthreads();
        }

        const float inv0 = (l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f;
        const float inv1 = (l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f;
        const uint32_t gq0 = q_cta + qr_base + g;
        const uint32_t gq1 = gq0 + 8u;
        const size_t o_base0 = static_cast<size_t>(gq0) * q_stride + static_cast<size_t>(h) * HD;
        const size_t o_base1 = static_cast<size_t>(gq1) * q_stride + static_cast<size_t>(h) * HD;
        #pragma unroll
        for (uint32_t dd = 0u; dd < D_TILES; ++dd) {
            const uint32_t dc = (dd << 3u) + (t << 1u);
            if (gq0 < Sq) {
                if (o_al8) {
                    *reinterpret_cast<float2*>(&O[o_base0 + dc]) = make_float2(o0[dd] * inv0, o1[dd] * inv0);
                } else {
                    O[o_base0 + dc + 0u] = o0[dd] * inv0;
                    O[o_base0 + dc + 1u] = o1[dd] * inv0;
                }
            }
            if (gq1 < Sq) {
                if (o_al8) {
                    *reinterpret_cast<float2*>(&O[o_base1 + dc]) = make_float2(o2[dd] * inv1, o3[dd] * inv1);
                } else {
                    O[o_base1 + dc + 0u] = o2[dd] * inv1;
                    O[o_base1 + dc + 1u] = o3[dd] * inv1;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Online-softmax Multi-Head / GQA SDPA (supports bidirectional, right-padded causal, cross-attn, and T5 rel-bias!) */
static __global__ __launch_bounds__(32, 8) void k_sdpa_general(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ rel_bias, /* optional [Sq, Sk, qh] */
    float* __restrict__ O, uint32_t Sq, uint32_t Sk, uint32_t valid_k,
    uint32_t qh, uint32_t kvh, uint32_t hd, float scale, uint32_t causal_mode)
{
    BE_PDL_ENTRY();
    uint32_t h = blockIdx.x, q = blockIdx.y, lane = threadIdx.x;
    if (h < qh && q < Sq) {
        uint32_t kh = (h * kvh) / qh;
        const float* qp = Q + (static_cast<size_t>(q) * qh + h) * hd;
        float* op = O + (static_cast<size_t>(q) * qh + h) * hd;

        uint32_t k_lim = Sk;
        if (causal_mode == 1u) {
            uint32_t vmax = (valid_k > 0u) ? (valid_k - 1u) : 0u;
            k_lim = ((q < vmax) ? q : vmax) + 1u;
            if (k_lim > Sk) k_lim = Sk;
        } else if (valid_k > 0u && valid_k < Sk) {
            k_lim = valid_k;
        }

        __shared__ float sqv[512];
        __shared__ float sacc[512];
        const uint32_t hd_cap = (hd < 512u) ? hd : 512u;
        for (uint32_t d = lane; d < hd_cap; d += 32u) {
            sqv[d] = qp[d];
            sacc[d] = 0.0f;
        }
        float m_max = -1e30f, l_sum = 0.0f;

        for (uint32_t k = 0; k < k_lim; ++k) {
            const float* kp = K + (static_cast<size_t>(k) * kvh + kh) * hd;
            float dot = 0.0f;
            for (uint32_t d = lane; d < hd_cap; d += 32u) {
                dot = fmaf(sqv[d], kp[d], dot);
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
            float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
            if (rel_bias) score += rel_bias[(static_cast<size_t>(q) * Sk + k) * qh + h];
            float m_new = fmaxf(m_max, score);
            float alpha = expf(m_max - m_new);
            float p = expf(score - m_new);
            l_sum = l_sum * alpha + p;
            m_max = m_new;
            const float* vp = V + (static_cast<size_t>(k) * kvh + kh) * hd;
            for (uint32_t d = lane; d < hd_cap; d += 32u) {
                sacc[d] = fmaf(p, vp[d], sacc[d] * alpha);
            }
        }
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (uint32_t d = lane; d < hd_cap; d += 32u) {
            op[d] = sacc[d] * inv_l;
        }
    }
    BE_PDL_TAIL();
}

/* Single-head self-attention over [S, C] for the VAE middle blocks. One block per query row: CUDA allows
 * 65535 blocks in y, and a 2048x2048 image has S = 65536, so longer inputs take more than one launch. */
static void run_vae_sdpa(const float* d_q, const float* d_k, const float* d_v, float* d_o, uint32_t S, uint32_t C) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(C));
    for (uint32_t q = 0; q < S; q += 65535u) {
        const uint32_t n = std::min(S - q, 65535u);
        const size_t off = static_cast<size_t>(q) * C;
#if defined(__CUDACC__)
        be_launch_pdl(nullptr, dim3(1u, n), dim3(32u), 0, diffusion_pdl_enabled(), k_sdpa_general,
                      d_q + off, d_k, d_v, static_cast<const float*>(nullptr), d_o + off,
                      n, S, S, 1u, 1u, C, scale, 0u);
#else
        k_sdpa_general<<<dim3(1u, n), 32u>>>(d_q + off, d_k, d_v, nullptr, d_o + off, n, S, S, 1u, 1u, C, scale, 0u);
#endif
    }
}

/* Chunked DiT helpers capping gridDim.y <= 65535 for 2048x2048+ image gen/edit and 720p+ 3D video. */
static void run_head_rmsnorm(float* d_x, const float* d_w, uint32_t M, uint32_t nh, uint32_t hd, float eps) {
    const size_t row_el = static_cast<size_t>(nh) * hd;
    const bool pdl_on = diffusion_pdl_enabled();
    for (uint32_t m0 = 0; m0 < M; m0 += 65535u) {
        const uint32_t n = std::min(M - m0, 65535u);
        be_launch_pdl(nullptr, dim3(nh, n), dim3(32u), 0, pdl_on, k_head_rmsnorm,
                      d_x + static_cast<size_t>(m0) * row_el, d_w, n, nh, hd, eps);
    }
}
static void run_qwen3_rope(float* d_x, uint32_t M, uint32_t valid_len, uint32_t nh, uint32_t hd, float theta) {
    const size_t row_el = static_cast<size_t>(nh) * hd;
    const bool pdl_on = diffusion_pdl_enabled();
    for (uint32_t m0 = 0; m0 < M; m0 += 65535u) {
        const uint32_t n = std::min(M - m0, 65535u);
        be_launch_pdl(nullptr, dim3(nh, n), dim3(64u), 0, pdl_on, k_qwen3_rope,
                      d_x + static_cast<size_t>(m0) * row_el, n, m0, valid_len, nh, hd, theta);
    }
}
static void run_rope_pairs(float* d_x, const float* d_cos, const float* d_sin, uint32_t S, uint32_t nh, uint32_t hd) {
    const size_t row_el = static_cast<size_t>(nh) * hd;
    const size_t pairs = hd >> 1u;
    const bool pdl_on = diffusion_pdl_enabled();
    for (uint32_t s0 = 0; s0 < S; s0 += 65535u) {
        const uint32_t n = std::min(S - s0, 65535u);
        be_launch_pdl(nullptr, dim3(nh, n), dim3(64u), 0, pdl_on, k_apply_rope_pairs,
                      d_x + static_cast<size_t>(s0) * row_el,
                      d_cos + static_cast<size_t>(s0) * pairs,
                      d_sin + static_cast<size_t>(s0) * pairs, n, nh, hd);
    }
}
static void run_head_rmsnorm_rope_pairs(
    float* d_x, const float* d_w, const float* d_cos, const float* d_sin,
    uint32_t S, uint32_t nh, uint32_t hd, float eps)
{
    if (S == 0u || nh == 0u || hd == 0u) return;
    const size_t row_el = static_cast<size_t>(nh) * hd;
    const size_t pairs = hd >> 1u;
    const bool pdl_on = diffusion_pdl_enabled();
    for (uint32_t s0 = 0u; s0 < S; s0 += 65535u) {
        const uint32_t n = std::min(S - s0, 65535u);
        be_launch_pdl(nullptr, dim3(nh, n), dim3(32u), 0, pdl_on, k_head_rmsnorm_rope_pairs,
                      d_x + static_cast<size_t>(s0) * row_el, d_w,
                      d_cos + static_cast<size_t>(s0) * pairs,
                      d_sin + static_cast<size_t>(s0) * pairs, n, nh, hd, eps);
    }
}
static void run_sdpa_general(
    const float* d_q, const float* d_k, const float* d_v, float* d_o,
    uint32_t Sq, uint32_t Sk, uint32_t valid_k, uint32_t qh, uint32_t kvh, uint32_t hd, float scale, uint32_t causal,
    const float* d_rel_bias = nullptr)
{
    if (Sq == 0u || Sk == 0u || qh == 0u || kvh == 0u || hd == 0u) return;
    const size_t q_row_el = static_cast<size_t>(qh) * hd;
    const bool pdl_on = diffusion_pdl_enabled();
    if ((hd == 128u || hd == 64u) && causal == 0u && d_rel_bias == nullptr) {
        if (hd == 128u) {
            constexpr uint32_t kMaxGridX = 65535u;
            const uint32_t max_q_chunk = kMaxGridX * 128u;
            for (uint32_t q0 = 0u; q0 < Sq; q0 += max_q_chunk) {
                const uint32_t n = std::min(Sq - q0, max_q_chunk);
                const uint32_t nx = std::min<uint32_t>((n + 127u) >> 7u, kMaxGridX);
                be_launch_pdl(nullptr, dim3(nx, qh), dim3(256u), 0, pdl_on, k_diff_tc_flash_attn_hd128_pdl,
                              d_q + static_cast<size_t>(q0) * q_row_el, d_k, d_v,
                              d_o + static_cast<size_t>(q0) * q_row_el, n, Sk, valid_k, qh, kvh, scale);
            }
        } else {
            constexpr uint32_t kMaxGridY = 65535u;
            const uint32_t max_q_chunk = kMaxGridY * 64u;
            for (uint32_t q0 = 0u; q0 < Sq; q0 += max_q_chunk) {
                const uint32_t n = std::min(Sq - q0, max_q_chunk);
                const uint32_t ny = std::min<uint32_t>((n + 63u) >> 6u, kMaxGridY);
                be_launch_pdl(nullptr, dim3(qh, ny), dim3(128u), 0, pdl_on, k_diff_tc_flash_sdpa_d64,
                              d_q + static_cast<size_t>(q0) * q_row_el, d_k, d_v,
                              d_o + static_cast<size_t>(q0) * q_row_el, n, Sk, valid_k, qh, kvh, scale);
            }
        }
        return;
    }
    for (uint32_t q0 = 0; q0 < Sq; q0 += 65535u) {
        const uint32_t n = std::min(Sq - q0, 65535u);
        const float* rb = d_rel_bias ? (d_rel_bias + static_cast<size_t>(q0) * Sk * qh) : static_cast<const float*>(nullptr);
        be_launch_pdl(nullptr, dim3(qh, n), dim3(32u), 0, pdl_on, k_sdpa_general,
                      d_q + static_cast<size_t>(q0) * q_row_el, d_k, d_v, rb,
                      d_o + static_cast<size_t>(q0) * q_row_el, n, Sk, valid_k, qh, kvh, hd, scale, causal);
    }
}

/* Elementwise ops: SwiGLU, GeGLU, Flux2SwiGLU (split [M, 2*I]), gated residual add, Unary act */
static __global__ __launch_bounds__(256, 4) void k_elem_act_pair(
    const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out,
    size_t n, uint32_t kind /* 0=silu, 1=gelu_tanh */)
{
    BE_PDL_ENTRY();
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = ((kind == 1u) ? dev_gelu_tanh(g) : dev_silu(g)) * up[i];
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_flux2_swiglu_split(
    const float* __restrict__ x2, float* __restrict__ out, uint32_t M, uint32_t I)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = (x2 != out) && ((I & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x2) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(out) & 15ULL) == 0ULL);
    if (vec4) {
        const uint32_t I4 = I >> 2u;
        const size_t tot4 = static_cast<size_t>(M) * I4;
        float4* out4 = reinterpret_cast<float4*>(out);
        for (size_t i4 = tid; i4 < tot4; i4 += stride) {
            const uint32_t m = static_cast<uint32_t>(i4 / I4);
            const uint32_t c4 = static_cast<uint32_t>(i4 - static_cast<size_t>(m) * I4);
            const float* row = x2 + static_cast<size_t>(m) * (2u * I);
            const float4 gv = diff_ld_f4_stream(row, c4);
            const float4 uv = diff_ld_f4_stream(row, static_cast<size_t>(I4) + c4);
            out4[i4] = make_float4(dev_silu(gv.x) * uv.x, dev_silu(gv.y) * uv.y,
                                   dev_silu(gv.z) * uv.z, dev_silu(gv.w) * uv.w);
        }
    } else {
        const size_t tot = static_cast<size_t>(M) * I;
        for (size_t idx = tid; idx < tot; idx += stride) {
            const uint32_t m = static_cast<uint32_t>(idx / I);
            const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * I);
            const float* row = x2 + static_cast<size_t>(m) * (2u * I);
            out[idx] = dev_silu(row[c]) * row[I + c];
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_unary_act(
    float* __restrict__ x, size_t n, uint32_t kind /* 0=silu, 1=gelu_tanh */)
{
    BE_PDL_ENTRY();
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (kind == 1u) ? dev_gelu_tanh(x[i]) : dev_silu(x[i]);
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_residual_gated(
    float* __restrict__ x, const float* __restrict__ delta, const float* __restrict__ gate,
    uint32_t M, uint32_t H)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = ((H & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(delta) & 15ULL) == 0ULL) &&
                      (!gate || ((reinterpret_cast<uintptr_t>(gate) & 15ULL) == 0ULL));
    if (vec4) {
        const uint32_t H4 = H >> 2u;
        const size_t tot4 = static_cast<size_t>(M) * H4;
        float4* x4 = reinterpret_cast<float4*>(x);
        for (size_t i4 = tid; i4 < tot4; i4 += stride) {
            const float4 xv = diff_ld_f4_stream(x, i4);
            const float4 dv = diff_ld_f4_stream(delta, i4);
            if (gate) {
                const uint32_t c4 = static_cast<uint32_t>(i4 % H4);
                const float4 gv = diff_ld_f4_stream(gate, c4);
                x4[i4] = make_float4(fmaf(dv.x, gv.x, xv.x), fmaf(dv.y, gv.y, xv.y),
                                     fmaf(dv.z, gv.z, xv.z), fmaf(dv.w, gv.w, xv.w));
            } else {
                x4[i4] = make_float4(xv.x + dv.x, xv.y + dv.y, xv.z + dv.z, xv.w + dv.w);
            }
        }
    } else {
        const size_t tot = static_cast<size_t>(M) * H;
        for (size_t idx = tid; idx < tot; idx += stride) {
            const uint32_t c = static_cast<uint32_t>(idx % H);
            x[idx] += delta[idx] * (gate ? __ldg(&gate[c]) : 1.0f);
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_slice_cols(
    const float* __restrict__ src, float* __restrict__ dst,
    uint32_t M, uint32_t src_stride, uint32_t col_off, uint32_t dst_cols)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = (src != dst) && ((src_stride & 3u) == 0u) && ((col_off & 3u) == 0u) &&
                      ((dst_cols & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL);
    if (vec4) {
        const uint32_t d4 = dst_cols >> 2u;
        const uint32_t s4 = src_stride >> 2u;
        const uint32_t o4 = col_off >> 2u;
        const size_t tot4 = static_cast<size_t>(M) * d4;
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (size_t i4 = tid; i4 < tot4; i4 += stride) {
            const uint32_t m = static_cast<uint32_t>(i4 / d4);
            const uint32_t c4 = static_cast<uint32_t>(i4 - static_cast<size_t>(m) * d4);
            dst4[i4] = diff_ld_f4_stream(src, static_cast<size_t>(m) * s4 + o4 + c4);
        }
    } else {
        const size_t tot = static_cast<size_t>(M) * dst_cols;
        for (size_t idx = tid; idx < tot; idx += stride) {
            const uint32_t m = static_cast<uint32_t>(idx / dst_cols);
            const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * dst_cols);
            dst[idx] = src[static_cast<size_t>(m) * src_stride + col_off + c];
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_concat_cols(
    const float* __restrict__ a, uint32_t ca, const float* __restrict__ b, uint32_t cb,
    float* __restrict__ dst, uint32_t M)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = (a != dst) && (b != dst) && ((ca & 3u) == 0u) && ((cb & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(a) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(b) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL);
    if (vec4) {
        const uint32_t ca4 = ca >> 2u, cb4 = cb >> 2u, tot4_c = ca4 + cb4;
        const size_t tot4 = static_cast<size_t>(M) * tot4_c;
        float4* dst4 = reinterpret_cast<float4*>(dst);
        for (size_t i4 = tid; i4 < tot4; i4 += stride) {
            const uint32_t m = static_cast<uint32_t>(i4 / tot4_c);
            const uint32_t c4 = static_cast<uint32_t>(i4 - static_cast<size_t>(m) * tot4_c);
            dst4[i4] = (c4 < ca4)
                ? diff_ld_f4_stream(a, static_cast<size_t>(m) * ca4 + c4)
                : diff_ld_f4_stream(b, static_cast<size_t>(m) * cb4 + (c4 - ca4));
        }
    } else {
        const uint32_t tot_c = ca + cb;
        const size_t tot = static_cast<size_t>(M) * tot_c;
        for (size_t idx = tid; idx < tot; idx += stride) {
            const uint32_t m = static_cast<uint32_t>(idx / tot_c);
            const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(m) * tot_c);
            dst[idx] = (c < ca) ? a[static_cast<size_t>(m) * ca + c]
                                : b[static_cast<size_t>(m) * cb + (c - ca)];
        }
    }
    BE_PDL_TAIL();
}

/* Fused concat_cols(a[M, ca], b[M, cb]) -> row-scaled FP8 E4M3 [M_pad, ca+cb]: eliminates d_cat DRAM bounce! */
static __global__ __launch_bounds__(256, 4) void k_concat_cols_to_row_fp8_pad(
    const float* __restrict__ a, uint32_t ca,
    const float* __restrict__ b, uint32_t cb,
    __nv_fp8_e4m3* __restrict__ x_fp8, float* __restrict__ s_x,
    uint32_t M, uint32_t M_pad)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float sm[8];
    const uint32_t row = blockIdx.x;
    const uint32_t K = ca + cb;
    if (row < M_pad) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(x_fp8) + static_cast<size_t>(row) * K;
        if (row >= M) {
            if (threadIdx.x == 0u) s_x[row] = 1.0f;
            const uint32_t k16 = K >> 4u;
            uint4* dst4 = reinterpret_cast<uint4*>(dst);
            for (uint32_t i = threadIdx.x; i < k16; i += 256u) dst4[i] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const uint32_t ca4 = ca >> 2u;
            const uint32_t cb4 = cb >> 2u;
            const uint32_t k4  = ca4 + cb4;
            const float* ar = a + static_cast<size_t>(row) * ca;
            const float* br = b + static_cast<size_t>(row) * cb;
            float amax = 0.0f;
            for (uint32_t i = threadIdx.x; i < k4; i += 256u) {
                const float4 v = (i < ca4) ? diff_ld_f4_stream(ar, i) : diff_ld_f4_stream(br, i - ca4);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp = threadIdx.x >> 5u;
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xFFFFFFFFu, amax, off));
            if (lane == 0u) sm[warp] = amax;
            __syncthreads();
            const float4 m_lo = *reinterpret_cast<const float4*>(&sm[0]);
            const float4 m_hi = *reinterpret_cast<const float4*>(&sm[4]);
            const float row_amax = fmaxf(fmaxf(fmaxf(m_lo.x, m_lo.y), fmaxf(m_lo.z, m_lo.w)),
                                         fmaxf(fmaxf(m_hi.x, m_hi.y), fmaxf(m_hi.z, m_hi.w)));
            const float sc    = (row_amax > 1e-12f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_s = (row_amax > 1e-12f) ? (448.0f / row_amax) : 0.0f;
            if (threadIdx.x == 0u) s_x[row] = sc;
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
            for (uint32_t i = threadIdx.x; i < k4; i += 256u) {
                const float4 v = (i < ca4) ? diff_ld_f4_stream(ar, i) : diff_ld_f4_stream(br, i - ca4);
                dst32[i] = diff_pack4_fp8(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
            }
        }
    }
    BE_PDL_TAIL();
}

/* 2D GroupNorm (num_groups=32) on [C, H*W] with optional fused SiLU (LDS.128, 2-barrier) */
static __global__ __launch_bounds__(256, 4) void k_groupnorm_2d(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    float* __restrict__ y, uint32_t C, uint32_t HW, uint32_t groups, float eps, uint32_t apply_silu)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float sm1[8];
    __shared__ __align__(16) float sm2[8];
    uint32_t g = blockIdx.x;
    if (g < groups) {
        uint32_t cpg = C / groups;
        size_t off = static_cast<size_t>(g) * cpg * HW;
        size_t cnt = static_cast<size_t>(cpg) * HW;
        const float* xg = x + off;
        float* yg = y + off;
        const bool vec4 = (x != y) && ((HW & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(xg) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(yg) & 15ULL) == 0ULL);
        const size_t cnt4 = cnt >> 2u;
        float s1 = 0.0f;
        if (vec4) {
            for (size_t i4 = threadIdx.x; i4 < cnt4; i4 += 256u) {
                const float4 v = diff_ld_f4_stream(xg, i4);
                s1 += (v.x + v.y) + (v.z + v.w);
            }
        } else {
            for (size_t i = threadIdx.x; i < cnt; i += 256u) s1 += xg[i];
        }
        uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
        for (int o = 16; o > 0; o >>= 1) s1 += __shfl_down_sync(0xFFFFFFFFu, s1, o);
        if (lane == 0u) sm1[warp] = s1;
        __syncthreads();
        const float4 m_lo = *reinterpret_cast<const float4*>(&sm1[0]);
        const float4 m_hi = *reinterpret_cast<const float4*>(&sm1[4]);
        const float mean = (((m_lo.x + m_lo.y) + (m_lo.z + m_lo.w)) +
                            ((m_hi.x + m_hi.y) + (m_hi.z + m_hi.w))) / static_cast<float>(cnt);
        float s2 = 0.0f;
        if (vec4) {
            for (size_t i4 = threadIdx.x; i4 < cnt4; i4 += 256u) {
                const float4 v = diff_ld_f4_stream(xg, i4);
                const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
                s2 = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, s2))));
            }
        } else {
            for (size_t i = threadIdx.x; i < cnt; i += 256u) { float d = xg[i] - mean; s2 = fmaf(d, d, s2); }
        }
        for (int o = 16; o > 0; o >>= 1) s2 += __shfl_down_sync(0xFFFFFFFFu, s2, o);
        if (lane == 0u) sm2[warp] = s2;
        __syncthreads();
        const float4 v_lo = *reinterpret_cast<const float4*>(&sm2[0]);
        const float4 v_hi = *reinterpret_cast<const float4*>(&sm2[4]);
        const float inv = rsqrtf((((v_lo.x + v_lo.y) + (v_lo.z + v_lo.w)) +
                                  ((v_hi.x + v_hi.y) + (v_hi.z + v_hi.w))) / static_cast<float>(cnt) + eps);
        if (vec4) {
            float4* yg4 = reinterpret_cast<float4*>(yg);
            for (size_t i4 = threadIdx.x; i4 < cnt4; i4 += 256u) {
                const uint32_t c = g * cpg + static_cast<uint32_t>((i4 << 2u) / HW);
                const float wc = __ldg(&w[c]);
                const float bc = __ldg(&b[c]);
                const float4 xv = diff_ld_f4_stream(xg, i4);
                float v0 = fmaf((xv.x - mean) * inv, wc, bc);
                float v1 = fmaf((xv.y - mean) * inv, wc, bc);
                float v2 = fmaf((xv.z - mean) * inv, wc, bc);
                float v3 = fmaf((xv.w - mean) * inv, wc, bc);
                if (apply_silu) {
                    v0 = dev_silu(v0); v1 = dev_silu(v1); v2 = dev_silu(v2); v3 = dev_silu(v3);
                }
                yg4[i4] = make_float4(v0, v1, v2, v3);
            }
        } else {
            for (size_t i = threadIdx.x; i < cnt; i += 256u) {
                uint32_t c = g * cpg + static_cast<uint32_t>(i / HW);
                float v = (xg[i] - mean) * inv * w[c] + b[c];
                yg[i] = apply_silu ? dev_silu(v) : v;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Accumulate Voronoi-owned rectangular sub-region (sum, sq_sum) per group for exact Tiled 2D VAE Global GroupNorm */
static __global__ __launch_bounds__(256, 4) void k_groupnorm_2d_rect_stats(
    const float* __restrict__ x, float* __restrict__ out_sum, float* __restrict__ out_sq,
    uint32_t C, uint32_t H, uint32_t W, uint32_t groups,
    uint32_t y0, uint32_t y1, uint32_t x0, uint32_t x1)
{
    BE_PDL_ENTRY();
    __shared__ __align__(16) float sm1[8];
    __shared__ __align__(16) float sm2[8];
    const uint32_t g = blockIdx.x;
    if (g < groups && y1 > y0 && x1 > x0) {
        const uint32_t cpg = C / groups;
        const uint32_t rh = y1 - y0;
        const uint32_t rw = x1 - x0;
        const size_t HW = static_cast<size_t>(H) * W;
        const size_t c0 = static_cast<size_t>(g) * cpg;
        const size_t tot = static_cast<size_t>(cpg) * rh * rw;
        float s1 = 0.0f, s2 = 0.0f;
        for (size_t i = threadIdx.x; i < tot; i += 256u) {
            const uint32_t lx = static_cast<uint32_t>(i % rw);
            const size_t t = i / rw;
            const uint32_t ly = static_cast<uint32_t>(t % rh);
            const uint32_t lc = static_cast<uint32_t>(t / rh);
            const size_t off = (c0 + lc) * HW + static_cast<size_t>(y0 + ly) * W + (x0 + lx);
            const float v = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(x), off));
            s1 += v;
            s2 = fmaf(v, v, s2);
        }
        const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
        for (int o = 16; o > 0; o >>= 1) {
            s1 += __shfl_down_sync(0xFFFFFFFFu, s1, o);
            s2 += __shfl_down_sync(0xFFFFFFFFu, s2, o);
        }
        if (lane == 0u) { sm1[warp] = s1; sm2[warp] = s2; }
        __syncthreads();
        if (threadIdx.x == 0u) {
            const float4 a_lo = *reinterpret_cast<const float4*>(&sm1[0]);
            const float4 a_hi = *reinterpret_cast<const float4*>(&sm1[4]);
            const float4 b_lo = *reinterpret_cast<const float4*>(&sm2[0]);
            const float4 b_hi = *reinterpret_cast<const float4*>(&sm2[4]);
            out_sum[g] += ((a_lo.x + a_lo.y) + (a_lo.z + a_lo.w)) + ((a_hi.x + a_hi.y) + (a_hi.z + a_hi.w));
            out_sq[g]  += ((b_lo.x + b_lo.y) + (b_lo.z + b_lo.w)) + ((b_hi.x + b_hi.y) + (b_hi.z + b_hi.w));
        }
    }
    BE_PDL_TAIL();
}

/* Single-pass 2D GroupNorm applying precomputed global (mean[g], inv_std[g]) + optional fused SiLU */
static __global__ __launch_bounds__(256, 4) void k_groupnorm_2d_apply_ext(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    const float* __restrict__ ext_mean, const float* __restrict__ ext_inv,
    float* __restrict__ y, uint32_t C, uint32_t HW, uint32_t groups, uint32_t apply_silu)
{
    BE_PDL_ENTRY();
    const uint32_t g = blockIdx.x;
    if (g < groups) {
        const uint32_t cpg = C / groups;
        const size_t off = static_cast<size_t>(g) * cpg * HW;
        const size_t cnt = static_cast<size_t>(cpg) * HW;
        const float* xg = x + off;
        float* yg = y + off;
        const float mean = __ldg(&ext_mean[g]);
        const float inv  = __ldg(&ext_inv[g]);
        const bool vec4 = (x != y) && ((HW & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(xg) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(yg) & 15ULL) == 0ULL);
        if (vec4) {
            const size_t cnt4 = cnt >> 2u;
            float4* yg4 = reinterpret_cast<float4*>(yg);
            for (size_t i4 = threadIdx.x; i4 < cnt4; i4 += 256u) {
                const uint32_t c = g * cpg + static_cast<uint32_t>((i4 << 2u) / HW);
                const float wc = __ldg(&w[c]);
                const float bc = __ldg(&b[c]);
                const float4 xv = diff_ld_f4_stream(xg, i4);
                float v0 = fmaf((xv.x - mean) * inv, wc, bc);
                float v1 = fmaf((xv.y - mean) * inv, wc, bc);
                float v2 = fmaf((xv.z - mean) * inv, wc, bc);
                float v3 = fmaf((xv.w - mean) * inv, wc, bc);
                if (apply_silu) {
                    v0 = dev_silu(v0); v1 = dev_silu(v1); v2 = dev_silu(v2); v3 = dev_silu(v3);
                }
                yg4[i4] = make_float4(v0, v1, v2, v3);
            }
        } else {
            for (size_t i = threadIdx.x; i < cnt; i += 256u) {
                const uint32_t c = g * cpg + static_cast<uint32_t>(i / HW);
                float v = fmaf((xg[i] - mean) * inv, w[c], b[c]);
                yg[i] = apply_silu ? dev_silu(v) : v;
            }
        }
    }
    BE_PDL_TAIL();
}

/* WanRMS_norm over channel dim C on [C, S] (where S = T*H*W or H*W) + optional SiLU */
static __global__ __launch_bounds__(256, 4) void k_wan_rmsnorm_cs(
    const float* __restrict__ x, const float* __restrict__ gamma, float* __restrict__ y,
    uint32_t C, size_t S, uint32_t apply_silu)
{
    BE_PDL_ENTRY();
    size_t s = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (s < S) {
        float ss = 0.0f;
        for (uint32_t c = 0; c < C; ++c) {
            float v = x[static_cast<size_t>(c) * S + s];
            ss = fmaf(v, v, ss);
        }
        float inv = rsqrtf(fmaxf(ss, 1e-24f) / static_cast<float>(C));
        for (uint32_t c = 0; c < C; ++c) {
            float v = x[static_cast<size_t>(c) * S + s] * inv * gamma[c];
            y[static_cast<size_t>(c) * S + s] = apply_silu ? dev_silu(v) : v;
        }
    }
    BE_PDL_TAIL();
}

/* Vectorized 3D WanRMS_norm + optional SiLU on [C, T*H*W]: LDG.128.NA float4 path + odd-S fallback, strict PDL! */
static __global__ __launch_bounds__(256, 4) void k_diff_rmsnorm3d_silu_pdl(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float*       __restrict__ y,
    uint32_t C, size_t S, uint32_t apply_silu)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = ((S & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL);
    const float inv_c = 1.0f / static_cast<float>(C);
    if (vec4) {
        const size_t S4 = S >> 2u;
        float4* y4 = reinterpret_cast<float4*>(y);
        for (size_t s4 = tid; s4 < S4; s4 += stride) {
            float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
            for (uint32_t c = 0u; c < C; ++c) {
                const float4 v = diff_ld_f4_stream(x, static_cast<size_t>(c) * S4 + s4);
                ss0 = fmaf(v.x, v.x, ss0);
                ss1 = fmaf(v.y, v.y, ss1);
                ss2 = fmaf(v.z, v.z, ss2);
                ss3 = fmaf(v.w, v.w, ss3);
            }
            const float inv0 = rsqrtf(fmaxf(ss0, 1e-24f) * inv_c);
            const float inv1 = rsqrtf(fmaxf(ss1, 1e-24f) * inv_c);
            const float inv2 = rsqrtf(fmaxf(ss2, 1e-24f) * inv_c);
            const float inv3 = rsqrtf(fmaxf(ss3, 1e-24f) * inv_c);
            for (uint32_t c = 0u; c < C; ++c) {
                const float gc = gamma ? __ldg(&gamma[c]) : 1.0f;
                const size_t off4 = static_cast<size_t>(c) * S4 + s4;
                const float4 v = diff_ld_f4_stream(x, off4);
                float o0 = v.x * inv0 * gc;
                float o1 = v.y * inv1 * gc;
                float o2 = v.z * inv2 * gc;
                float o3 = v.w * inv3 * gc;
                if (apply_silu) {
                    o0 = dev_silu(o0); o1 = dev_silu(o1);
                    o2 = dev_silu(o2); o3 = dev_silu(o3);
                }
                y4[off4] = make_float4(o0, o1, o2, o3);
            }
        }
    } else {
        for (size_t s = tid; s < S; s += stride) {
            float ss = 0.0f;
            for (uint32_t c = 0u; c < C; ++c) {
                const float v = __uint_as_float(load_u32_l1_noalloc(
                    reinterpret_cast<const uint32_t*>(x), static_cast<size_t>(c) * S + s));
                ss = fmaf(v, v, ss);
            }
            const float inv = rsqrtf(fmaxf(ss, 1e-24f) * inv_c);
            for (uint32_t c = 0u; c < C; ++c) {
                const float gc = gamma ? __ldg(&gamma[c]) : 1.0f;
                const size_t off = static_cast<size_t>(c) * S + s;
                const float v = __uint_as_float(load_u32_l1_noalloc(
                    reinterpret_cast<const uint32_t*>(x), off)) * inv * gc;
                y[off] = apply_silu ? dev_silu(v) : v;
            }
        }
    }
    BE_PDL_TAIL();
}

/* Causal 3D Conv Tile im2col -> BF16 with explicit 2-frame temporal causal ring cache (0 DRAM F32 bounce, strict PDL!) */
static __global__ __launch_bounds__(256, 4) void k_diff_conv3d_causal_tile_pdl(
    const float*   __restrict__ vol,        /* [C_in, T_chunk, H, W] */
    const float*   __restrict__ cache,      /* [C_in, cache_cap, H, W] chronological [oldest..newest], nullable */
    __nv_bfloat16* __restrict__ col_bf16,   /* [m_cnt, K_pad] */
    uint32_t C_in, uint32_t T_chunk, uint32_t H, uint32_t W,
    uint32_t kT, uint32_t kH, uint32_t kW, int32_t pad_h, int32_t pad_w,
    uint32_t t_min, uint32_t cache_cap, uint32_t cache_valid,
    uint32_t K_pad, uint32_t m_start, uint32_t m_cnt)
{
    BE_PDL_ENTRY();
    const uint32_t K_orig = C_in * kT * kH * kW;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t tot = static_cast<size_t>(m_cnt) * K_pad;
    const uint32_t HW = H * W;
    for (size_t idx = tid; idx < tot; idx += stride) {
        const uint32_t m_loc = static_cast<uint32_t>(idx / K_pad);
        const uint32_t k = static_cast<uint32_t>(idx - static_cast<size_t>(m_loc) * K_pad);
        float v = 0.0f;
        if (k < K_orig) {
            const uint32_t m = m_start + m_loc;
            const uint32_t ot = t_min + (m / HW);
            const uint32_t rem = m - (ot - t_min) * HW;
            const uint32_t oy = rem / W;
            const uint32_t ox = rem - oy * W;

            const uint32_t kw = k % kW, t1 = k / kW;
            const uint32_t kh = t1 % kH, t2 = t1 / kH;
            const uint32_t kt = t2 % kT, ci = t2 / kT;

            const int32_t iy = static_cast<int32_t>(oy) + static_cast<int32_t>(kh) - pad_h;
            const int32_t ix = static_cast<int32_t>(ox) + static_cast<int32_t>(kw) - pad_w;
            if (iy >= 0 && iy < static_cast<int32_t>(H) && ix >= 0 && ix < static_cast<int32_t>(W)) {
                const int32_t it = static_cast<int32_t>(ot) - static_cast<int32_t>(kT - 1u) + static_cast<int32_t>(kt);
                const size_t pix = static_cast<size_t>(static_cast<uint32_t>(iy)) * W + static_cast<uint32_t>(ix);
                if (it >= static_cast<int32_t>(t_min) && it < static_cast<int32_t>(T_chunk)) {
                    const size_t off = (static_cast<size_t>(ci) * T_chunk + static_cast<uint32_t>(it)) * HW + pix;
                    v = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(vol), off));
                } else if (it < static_cast<int32_t>(t_min) && cache != nullptr && cache_valid > 0u) {
                    const uint32_t past = static_cast<uint32_t>(static_cast<int32_t>(t_min) - it);
                    if (past <= cache_valid) {
                        const uint32_t ct = cache_valid - past;
                        const size_t off = (static_cast<size_t>(ci) * cache_cap + ct) * HW + pix;
                        v = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(cache), off));
                    }
                }
            }
        }
        col_bf16[idx] = __float2bfloat16_rn(v);
    }
    BE_PDL_TAIL();
}

/* F32 im2col fallback for tiny CausalConv3d chunks (m_cnt < 4) with causal ring cache, strict PDL */
static __global__ __launch_bounds__(256, 4) void k_diff_conv3d_causal_tile_f32_pdl(
    const float* __restrict__ vol,
    const float* __restrict__ cache,
    float*       __restrict__ col_f32,
    uint32_t C_in, uint32_t T_chunk, uint32_t H, uint32_t W,
    uint32_t kT, uint32_t kH, uint32_t kW, int32_t pad_h, int32_t pad_w,
    uint32_t t_min, uint32_t cache_cap, uint32_t cache_valid,
    uint32_t K_pad, uint32_t m_start, uint32_t m_cnt)
{
    BE_PDL_ENTRY();
    const uint32_t K_orig = C_in * kT * kH * kW;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t tot = static_cast<size_t>(m_cnt) * K_pad;
    const uint32_t HW = H * W;
    for (size_t idx = tid; idx < tot; idx += stride) {
        const uint32_t m_loc = static_cast<uint32_t>(idx / K_pad);
        const uint32_t k = static_cast<uint32_t>(idx - static_cast<size_t>(m_loc) * K_pad);
        float v = 0.0f;
        if (k < K_orig) {
            const uint32_t m = m_start + m_loc;
            const uint32_t ot = t_min + (m / HW);
            const uint32_t rem = m - (ot - t_min) * HW;
            const uint32_t oy = rem / W;
            const uint32_t ox = rem - oy * W;

            const uint32_t kw = k % kW, t1 = k / kW;
            const uint32_t kh = t1 % kH, t2 = t1 / kH;
            const uint32_t kt = t2 % kT, ci = t2 / kT;

            const int32_t iy = static_cast<int32_t>(oy) + static_cast<int32_t>(kh) - pad_h;
            const int32_t ix = static_cast<int32_t>(ox) + static_cast<int32_t>(kw) - pad_w;
            if (iy >= 0 && iy < static_cast<int32_t>(H) && ix >= 0 && ix < static_cast<int32_t>(W)) {
                const int32_t it = static_cast<int32_t>(ot) - static_cast<int32_t>(kT - 1u) + static_cast<int32_t>(kt);
                const size_t pix = static_cast<size_t>(static_cast<uint32_t>(iy)) * W + static_cast<uint32_t>(ix);
                if (it >= static_cast<int32_t>(t_min) && it < static_cast<int32_t>(T_chunk)) {
                    const size_t off = (static_cast<size_t>(ci) * T_chunk + static_cast<uint32_t>(it)) * HW + pix;
                    v = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(vol), off));
                } else if (it < static_cast<int32_t>(t_min) && cache != nullptr && cache_valid > 0u) {
                    const uint32_t past = static_cast<uint32_t>(static_cast<int32_t>(t_min) - it);
                    if (past <= cache_valid) {
                        const uint32_t ct = cache_valid - past;
                        const size_t off = (static_cast<size_t>(ci) * cache_cap + ct) * HW + pix;
                        v = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(cache), off));
                    }
                }
            }
        }
        col_f32[idx] = v;
    }
    BE_PDL_TAIL();
}

/* Race-free in-place GPU update of 2-frame causal ring cache [C, cache_cap, HW] from vol[C, T_chunk, HW]. */
static __global__ __launch_bounds__(256, 4) void k_diff_causal3d_cache_update_pdl(
    const float* __restrict__ vol,
    float*       __restrict__ cache,
    uint32_t C, uint32_t T_chunk, uint32_t HW,
    uint32_t t_min, uint32_t cache_cap, uint32_t old_valid)
{
    BE_PDL_ENTRY();
    const uint32_t t_avail = (T_chunk > t_min) ? (T_chunk - t_min) : 0u;
    if (t_avail > 0u && cache_cap > 0u) {
        const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
        const bool vec4 = ((HW & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(vol) & 15ULL) == 0ULL) &&
                          ((reinterpret_cast<uintptr_t>(cache) & 15ULL) == 0ULL);
        if (vec4) {
            const uint32_t HW4 = HW >> 2u;
            const size_t tot4 = static_cast<size_t>(C) * HW4;
            float4* c4 = reinterpret_cast<float4*>(cache);
            for (size_t i4 = tid; i4 < tot4; i4 += stride) {
                const uint32_t c = static_cast<uint32_t>(i4 / HW4);
                const uint32_t p4 = static_cast<uint32_t>(i4 - static_cast<size_t>(c) * HW4);
                const size_t cb = static_cast<size_t>(c) * cache_cap * HW4 + p4;
                const size_t vb = static_cast<size_t>(c) * T_chunk * HW4 + p4;
                if (t_avail >= cache_cap) {
                    const uint32_t s0 = T_chunk - cache_cap;
                    for (uint32_t j = 0u; j < cache_cap; ++j) {
                        c4[cb + static_cast<size_t>(j) * HW4] = diff_ld_f4_stream(vol, vb + static_cast<size_t>(s0 + j) * HW4);
                    }
                } else if (cache_cap == 2u && t_avail == 1u) {
                    const float4 nv = diff_ld_f4_stream(vol, vb + static_cast<size_t>(t_min) * HW4);
                    if (old_valid == 0u) {
                        c4[cb] = nv;
                    } else {
                        const float4 prev = diff_ld_f4_stream(cache, cb + static_cast<size_t>(old_valid - 1u) * HW4);
                        c4[cb] = prev;
                        c4[cb + HW4] = nv;
                    }
                }
            }
        } else {
            const size_t tot = static_cast<size_t>(C) * HW;
            for (size_t idx = tid; idx < tot; idx += stride) {
                const uint32_t c = static_cast<uint32_t>(idx / HW);
                const uint32_t p = static_cast<uint32_t>(idx - static_cast<size_t>(c) * HW);
                const size_t cb = static_cast<size_t>(c) * cache_cap * HW + p;
                const size_t vb = static_cast<size_t>(c) * T_chunk * HW + p;
                if (t_avail >= cache_cap) {
                    const uint32_t s0 = T_chunk - cache_cap;
                    for (uint32_t j = 0u; j < cache_cap; ++j) {
                        cache[cb + static_cast<size_t>(j) * HW] = vol[vb + static_cast<size_t>(s0 + j) * HW];
                    }
                } else if (cache_cap == 2u && t_avail == 1u) {
                    const float nv = vol[vb + static_cast<size_t>(t_min) * HW];
                    if (old_valid == 0u) {
                        cache[cb] = nv;
                    } else {
                        const float prev = cache[cb + static_cast<size_t>(old_valid - 1u) * HW];
                        cache[cb] = prev;
                        cache[cb + HW] = nv;
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* GPU temporal upsample unpack: optional frame-0 bypass + interleaved [2*C, T_rest, HW] -> [C, T_new, HW] */
static __global__ __launch_bounds__(256, 4) void k_diff_upsample3d_time_unpack_pdl(
    const float* __restrict__ in_cthw,  /* [C, T_in, HW] (for frame-0 bypass when has_f0) */
    const float* __restrict__ tc_cthw,  /* [2*C, T_rest, HW] */
    float*       __restrict__ out_cthw, /* [C, T_new, HW] */
    uint32_t C, uint32_t T_in, uint32_t T_rest, uint32_t HW, uint32_t has_f0)
{
    BE_PDL_ENTRY();
    const uint32_t T_new = (has_f0 ? 1u : 0u) + 2u * T_rest;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = ((HW & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(in_cthw) & 15ULL) == 0ULL) &&
                      (!tc_cthw || ((reinterpret_cast<uintptr_t>(tc_cthw) & 15ULL) == 0ULL)) &&
                      ((reinterpret_cast<uintptr_t>(out_cthw) & 15ULL) == 0ULL);
    if (vec4) {
        const uint32_t HW4 = HW >> 2u;
        const size_t tot4 = static_cast<size_t>(C) * T_new * HW4;
        float4* out4 = reinterpret_cast<float4*>(out_cthw);
        for (size_t i4 = tid; i4 < tot4; i4 += stride) {
            const uint32_t p4 = static_cast<uint32_t>(i4 % HW4);
            const size_t tmp = i4 / HW4;
            const uint32_t ot = static_cast<uint32_t>(tmp % T_new);
            const uint32_t c  = static_cast<uint32_t>(tmp / T_new);
            float4 v;
            if (has_f0 && ot == 0u) {
                v = diff_ld_f4_stream(in_cthw, (static_cast<size_t>(c) * T_in) * HW4 + p4);
            } else {
                const uint32_t idx_r = ot - (has_f0 ? 1u : 0u);
                const uint32_t tr = idx_r >> 1u;
                const uint32_t half_c = idx_r & 1u;
                v = diff_ld_f4_stream(tc_cthw, (static_cast<size_t>(c + half_c * C) * T_rest + tr) * HW4 + p4);
            }
            out4[i4] = v;
        }
    } else {
        const size_t tot = static_cast<size_t>(C) * T_new * HW;
        for (size_t idx = tid; idx < tot; idx += stride) {
            const uint32_t p = static_cast<uint32_t>(idx % HW);
            const size_t tmp = idx / HW;
            const uint32_t ot = static_cast<uint32_t>(tmp % T_new);
            const uint32_t c  = static_cast<uint32_t>(tmp / T_new);
            float v = 0.0f;
            if (has_f0 && ot == 0u) {
                v = in_cthw[(static_cast<size_t>(c) * T_in) * HW + p];
            } else {
                const uint32_t idx_r = ot - (has_f0 ? 1u : 0u);
                const uint32_t tr = idx_r >> 1u;
                const uint32_t half_c = idx_r & 1u;
                v = tc_cthw[(static_cast<size_t>(c + half_c * C) * T_rest + tr) * HW + p];
            }
            out_cthw[idx] = v;
        }
    }
    BE_PDL_TAIL();
}

/* Extract/Insert single frame t between [C, T, HW] and [C, HW] directly on GPU (zero D2H/H2D!) */
static __global__ __launch_bounds__(256, 4) void k_diff_extract_frame_cthw_pdl(
    const float* __restrict__ vol, float* __restrict__ frame,
    uint32_t C, uint32_t T, uint32_t HW, uint32_t t_idx)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = ((HW & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(vol) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(frame) & 15ULL) == 0ULL);
    if (vec4) {
        const uint32_t HW4 = HW >> 2u;
        const size_t tot4 = static_cast<size_t>(C) * HW4;
        float4* f4 = reinterpret_cast<float4*>(frame);
        for (size_t i4 = tid; i4 < tot4; i4 += stride) {
            const uint32_t c = static_cast<uint32_t>(i4 / HW4);
            const uint32_t p4 = static_cast<uint32_t>(i4 - static_cast<size_t>(c) * HW4);
            f4[i4] = diff_ld_f4_stream(vol, (static_cast<size_t>(c) * T + t_idx) * HW4 + p4);
        }
    } else {
        const size_t tot = static_cast<size_t>(C) * HW;
        for (size_t idx = tid; idx < tot; idx += stride) {
            const uint32_t c = static_cast<uint32_t>(idx / HW);
            const uint32_t p = static_cast<uint32_t>(idx - static_cast<size_t>(c) * HW);
            frame[idx] = vol[(static_cast<size_t>(c) * T + t_idx) * HW + p];
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_diff_insert_frame_cthw_pdl(
    const float* __restrict__ frame, float* __restrict__ vol,
    uint32_t C, uint32_t T, uint32_t HW, uint32_t t_idx)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = ((HW & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(frame) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(vol) & 15ULL) == 0ULL);
    if (vec4) {
        const uint32_t HW4 = HW >> 2u;
        const size_t tot4 = static_cast<size_t>(C) * HW4;
        float4* v4 = reinterpret_cast<float4*>(vol);
        for (size_t i4 = tid; i4 < tot4; i4 += stride) {
            const uint32_t c = static_cast<uint32_t>(i4 / HW4);
            const uint32_t p4 = static_cast<uint32_t>(i4 - static_cast<size_t>(c) * HW4);
            v4[(static_cast<size_t>(c) * T + t_idx) * HW4 + p4] = diff_ld_f4_stream(frame, i4);
        }
    } else {
        const size_t tot = static_cast<size_t>(C) * HW;
        for (size_t idx = tid; idx < tot; idx += stride) {
            const uint32_t c = static_cast<uint32_t>(idx / HW);
            const uint32_t p = static_cast<uint32_t>(idx - static_cast<size_t>(c) * HW);
            vol[(static_cast<size_t>(c) * T + t_idx) * HW + p] = frame[idx];
        }
    }
    BE_PDL_TAIL();
}

/* Smooth 3D Tile Overlap-Feathering Accumulator: blends tile [C, T_tile, th, tw] -> acc [C, T_out, H_out, W_out]. */
static __global__ __launch_bounds__(256, 4) void k_diff_tile3d_blend_pdl(
    const float* __restrict__ tile_cthw,
    const float* __restrict__ wt, /* [T_tile] nullable -> 1.0 */
    const float* __restrict__ wy, /* [th] */
    const float* __restrict__ wx, /* [tw] */
    float*       __restrict__ acc_cthw,
    float*       __restrict__ w_acc, /* [H_out, W_out] if w_is_2d else [T_out, H_out, W_out] */
    uint32_t C, uint32_t T_tile, uint32_t th, uint32_t tw,
    uint32_t T_out, uint32_t H_out, uint32_t W_out,
    uint32_t t0, uint32_t y0, uint32_t x0,
    uint32_t add_w, uint32_t w_is_2d)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t tile_vox = static_cast<size_t>(T_tile) * th * tw;
    const size_t out_vox  = static_cast<size_t>(T_out) * H_out * W_out;
    const size_t out_hw   = static_cast<size_t>(H_out) * W_out;
    const size_t tile_hw  = static_cast<size_t>(th) * tw;
    for (size_t idx = tid; idx < tile_vox; idx += stride) {
        const uint32_t lt = static_cast<uint32_t>(idx / tile_hw);
        const uint32_t rem = static_cast<uint32_t>(idx - static_cast<size_t>(lt) * tile_hw);
        const uint32_t ly = rem / tw;
        const uint32_t lx = rem - ly * tw;
        const float w_sp = __ldg(&wy[ly]) * __ldg(&wx[lx]);
        const float ww = (wt ? __ldg(&wt[lt]) : 1.0f) * w_sp;
        const size_t g_hw = static_cast<size_t>(y0 + ly) * W_out + (x0 + lx);
        const size_t g_vox = static_cast<size_t>(t0 + lt) * out_hw + g_hw;
        if (ww > 0.0f) {
            for (uint32_t c = 0u; c < C; ++c) {
                const float tv = __uint_as_float(load_u32_l1_noalloc(
                    reinterpret_cast<const uint32_t*>(tile_cthw), static_cast<size_t>(c) * tile_vox + idx));
                acc_cthw[static_cast<size_t>(c) * out_vox + g_vox] = fmaf(ww, tv, acc_cthw[static_cast<size_t>(c) * out_vox + g_vox]);
            }
            if (add_w && w_acc) {
                if (w_is_2d) {
                    if (lt == 0u) w_acc[g_hw] += w_sp;
                } else {
                    w_acc[g_vox] += ww;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

/* Finalize blended [3, T_out_tot, H_out, W_out] frames [t_start .. t_start+t_cnt) -> [t_cnt, H_out, W_out, 3] RGB! */
static __global__ __launch_bounds__(256, 4) void k_diff_tile3d_finalize_thwc_pdl(
    const float* __restrict__ acc_cthw,
    const float* __restrict__ w_acc, /* nullable -> 1.0 */
    float*       __restrict__ out_thwc,
    uint32_t T_out_tot, uint32_t t_start, uint32_t t_cnt,
    uint32_t H_out, uint32_t W_out, uint32_t w_is_2d)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t out_hw = static_cast<size_t>(H_out) * W_out;
    const size_t tot_vox = static_cast<size_t>(T_out_tot) * out_hw;
    const size_t chunk_vox = static_cast<size_t>(t_cnt) * out_hw;
    const size_t base_vox = static_cast<size_t>(t_start) * out_hw;
    for (size_t lv = tid; lv < chunk_vox; lv += stride) {
        const size_t gv = base_vox + lv;
        float inv = 1.0f;
        if (w_acc) {
            const float den = w_is_2d ? __ldg(&w_acc[lv % out_hw]) : __ldg(&w_acc[gv]);
            inv = (den > 1e-8f) ? (1.0f / den) : 0.0f;
        }
        const float r = fminf(fmaxf(acc_cthw[0ULL * tot_vox + gv] * inv, -1.0f), 1.0f) * 0.5f + 0.5f;
        const float g = fminf(fmaxf(acc_cthw[1ULL * tot_vox + gv] * inv, -1.0f), 1.0f) * 0.5f + 0.5f;
        const float b = fminf(fmaxf(acc_cthw[2ULL * tot_vox + gv] * inv, -1.0f), 1.0f) * 0.5f + 0.5f;
        out_thwc[lv * 3ULL + 0ULL] = r;
        out_thwc[lv * 3ULL + 1ULL] = g;
        out_thwc[lv * 3ULL + 2ULL] = b;
    }
    BE_PDL_TAIL();
}

/* Chunked im2col for 2D Conv (supports pad_l/pad_t/stride & optional K_pad for TC alignment) */
static __global__ __launch_bounds__(256, 4) void k_im2col_2d_chunk(
    const float* __restrict__ img, float* __restrict__ col,
    uint32_t C_in, uint32_t H, uint32_t W, uint32_t kH, uint32_t kW,
    int32_t pad_t, int32_t pad_l, uint32_t stride, uint32_t out_W,
    uint32_t K_pad, uint32_t m_start, uint32_t m_cnt)
{
    BE_PDL_ENTRY();
    const uint32_t K_orig = C_in * kH * kW;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<size_t>(m_cnt) * K_pad) {
        const uint32_t m_loc = static_cast<uint32_t>(idx / K_pad);
        const uint32_t k = static_cast<uint32_t>(idx - static_cast<size_t>(m_loc) * K_pad);
        float v = 0.0f;
        if (k < K_orig) {
            const uint32_t m = m_start + m_loc;
            const uint32_t oy = m / out_W, ox = m % out_W;
            const uint32_t kw = k % kW, tmp = k / kW;
            const uint32_t kh = tmp % kH, ci = tmp / kH;
            const int32_t iy = static_cast<int32_t>(oy * stride + kh) - pad_t;
            const int32_t ix = static_cast<int32_t>(ox * stride + kw) - pad_l;
            if (iy >= 0 && iy < static_cast<int32_t>(H) && ix >= 0 && ix < static_cast<int32_t>(W)) {
                const size_t img_off = (static_cast<size_t>(ci) * H + static_cast<uint32_t>(iy)) * W + static_cast<uint32_t>(ix);
                v = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(img), img_off));
            }
        }
        col[idx] = v;
    }
    BE_PDL_TAIL();
}

/* Fused chunked im2col -> BF16 directly into cuBLASLt input buffer (eliminates FP32 im2col DRAM bounce!) */
static __global__ __launch_bounds__(256, 4) void k_im2col_2d_chunk_bf16(
    const float* __restrict__ img, __nv_bfloat16* __restrict__ col,
    uint32_t C_in, uint32_t H, uint32_t W, uint32_t kH, uint32_t kW,
    int32_t pad_t, int32_t pad_l, uint32_t stride, uint32_t out_W,
    uint32_t K_pad, uint32_t m_start, uint32_t m_cnt)
{
    BE_PDL_ENTRY();
    const uint32_t K_orig = C_in * kH * kW;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<size_t>(m_cnt) * K_pad) {
        const uint32_t m_loc = static_cast<uint32_t>(idx / K_pad);
        const uint32_t k = static_cast<uint32_t>(idx - static_cast<size_t>(m_loc) * K_pad);
        float v = 0.0f;
        if (k < K_orig) {
            const uint32_t m = m_start + m_loc;
            const uint32_t oy = m / out_W, ox = m % out_W;
            const uint32_t kw = k % kW, tmp = k / kW;
            const uint32_t kh = tmp % kH, ci = tmp / kH;
            const int32_t iy = static_cast<int32_t>(oy * stride + kh) - pad_t;
            const int32_t ix = static_cast<int32_t>(ox * stride + kw) - pad_l;
            if (iy >= 0 && iy < static_cast<int32_t>(H) && ix >= 0 && ix < static_cast<int32_t>(W)) {
                const size_t img_off = (static_cast<size_t>(ci) * H + static_cast<uint32_t>(iy)) * W + static_cast<uint32_t>(ix);
                v = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(img), img_off));
            }
        }
        col[idx] = __float2bfloat16_rn(v);
    }
    BE_PDL_TAIL();
}

/* Chunked im2col for 3D Causal Conv on [C_in, T, H, W] (causal temporal pad = kT - 1 zeros at t < t_min!) */
static __global__ __launch_bounds__(256, 4) void k_im2col_causal3d_chunk(
    const float* __restrict__ vol, float* __restrict__ col,
    uint32_t C_in, uint32_t T, uint32_t H, uint32_t W,
    uint32_t kT, uint32_t kH, uint32_t kW, int32_t pad_h, int32_t pad_w,
    uint32_t t_min, /* 0 for normal causal conv, 1 for WanResample time_conv on frames[1..T-1] */
    uint32_t m_start, uint32_t m_cnt)
{
    BE_PDL_ENTRY();
    uint32_t K = C_in * kT * kH * kW;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<size_t>(m_cnt) * K) {
        uint32_t m_loc = static_cast<uint32_t>(idx / K);
        uint32_t k = static_cast<uint32_t>(idx - static_cast<size_t>(m_loc) * K);
        uint32_t m = m_start + m_loc;
        uint32_t HW = H * W;
        uint32_t ot = t_min + (m / HW), rem = m % HW;
        uint32_t oy = rem / W, ox = rem % W;

        uint32_t kw = k % kW, t1 = k / kW;
        uint32_t kh = t1 % kH, t2 = t1 / kH;
        uint32_t kt = t2 % kT, ci = t2 / kT;

        int32_t it = static_cast<int32_t>(ot) - static_cast<int32_t>(kT - 1u) + static_cast<int32_t>(kt);
        int32_t iy = static_cast<int32_t>(oy) + static_cast<int32_t>(kh) - pad_h;
        int32_t ix = static_cast<int32_t>(ox) + static_cast<int32_t>(kw) - pad_w;
        float v = 0.0f;
        if (it >= static_cast<int32_t>(t_min) && it < static_cast<int32_t>(T) &&
            iy >= 0 && iy < static_cast<int32_t>(H) && ix >= 0 && ix < static_cast<int32_t>(W)) {
            const size_t vol_off = ((static_cast<size_t>(ci) * T + static_cast<uint32_t>(it)) * H + static_cast<uint32_t>(iy)) * W + static_cast<uint32_t>(ix);
            v = __uint_as_float(load_u32_l1_noalloc(reinterpret_cast<const uint32_t*>(vol), vol_off));
        }
        col[idx] = v;
    }
    BE_PDL_TAIL();
}

/* Scatter GEMM tile [m_cnt, src_stride] (keeping 0..C_out-1) into [C_out, M_tot] at column offset m_start */
static __global__ __launch_bounds__(256, 4) void k_scatter_mc_to_cm(
    const float* __restrict__ src, float* __restrict__ dst,
    uint32_t C_out, uint32_t src_stride, uint32_t M_tot, uint32_t m_start, uint32_t m_cnt)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = (src != dst) && (src_stride == C_out) && ((C_out & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);
    if (vec4) {
        const uint32_t c4 = C_out >> 2u;
        const size_t tot4 = static_cast<size_t>(m_cnt) * c4;
        for (size_t i4 = tid; i4 < tot4; i4 += stride) {
            const uint32_t m_loc = static_cast<uint32_t>(i4 / c4);
            const uint32_t co = static_cast<uint32_t>(i4 - static_cast<size_t>(m_loc) * c4) << 2u;
            const float4 v = diff_ld_f4_stream(src, i4);
            const size_t col_idx = static_cast<size_t>(m_start) + m_loc;
            dst[static_cast<size_t>(co + 0u) * M_tot + col_idx] = v.x;
            dst[static_cast<size_t>(co + 1u) * M_tot + col_idx] = v.y;
            dst[static_cast<size_t>(co + 2u) * M_tot + col_idx] = v.z;
            dst[static_cast<size_t>(co + 3u) * M_tot + col_idx] = v.w;
        }
    } else {
        const size_t tot = static_cast<size_t>(m_cnt) * C_out;
        for (size_t idx = tid; idx < tot; idx += stride) {
            const uint32_t m_loc = static_cast<uint32_t>(idx / C_out);
            const uint32_t co = static_cast<uint32_t>(idx - static_cast<size_t>(m_loc) * C_out);
            dst[static_cast<size_t>(co) * M_tot + (m_start + m_loc)] = src[static_cast<size_t>(m_loc) * src_stride + co];
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_transpose_2d(
    const float* __restrict__ src, float* __restrict__ dst, uint32_t R, uint32_t C)
{
    BE_PDL_ENTRY();
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const bool vec4 = (src != dst) && ((C & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);
    if (vec4) {
        const uint32_t c4 = C >> 2u;
        const size_t tot4 = static_cast<size_t>(R) * c4;
        for (size_t i4 = tid; i4 < tot4; i4 += stride) {
            const uint32_t r = static_cast<uint32_t>(i4 / c4);
            const uint32_t c = static_cast<uint32_t>(i4 - static_cast<size_t>(r) * c4) << 2u;
            const float4 v = diff_ld_f4_stream(src, i4);
            dst[static_cast<size_t>(c + 0u) * R + r] = v.x;
            dst[static_cast<size_t>(c + 1u) * R + r] = v.y;
            dst[static_cast<size_t>(c + 2u) * R + r] = v.z;
            dst[static_cast<size_t>(c + 3u) * R + r] = v.w;
        }
    } else {
        const size_t tot = static_cast<size_t>(R) * C;
        for (size_t idx = tid; idx < tot; idx += stride) {
            const uint32_t r = static_cast<uint32_t>(idx / C), c = static_cast<uint32_t>(idx % C);
            dst[static_cast<size_t>(c) * R + r] = src[idx];
        }
    }
    BE_PDL_TAIL();
}

static __global__ __launch_bounds__(256, 4) void k_upsample_nearest2x(
    const float* __restrict__ src, float* __restrict__ dst, uint32_t B_C, uint32_t H, uint32_t W)
{
    BE_PDL_ENTRY();
    uint32_t H2 = H * 2u, W2 = W * 2u;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<size_t>(B_C) * H2 * W2) {
        uint32_t ox = static_cast<uint32_t>(idx % W2);
        size_t t = idx / W2;
        uint32_t oy = static_cast<uint32_t>(t % H2);
        uint32_t bc = static_cast<uint32_t>(t / H2);
        dst[idx] = src[(static_cast<size_t>(bc) * H + (oy >> 1u)) * W + (ox >> 1u)];
    }
    BE_PDL_TAIL();
}

/* Typed Blackwell PDL launch helpers (100% single-exit PDL, gridDim.y <= 65535 guarded). */
#if defined(BE_HAS_CUBLASLT)
static inline void run_f32_to_bf16(const float* src, __nv_bfloat16* dst, size_t n) {
    if (n == 0u) return;
    const bool vec4 = ((n & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL);
    const size_t work = vec4 ? (n >> 2u) : n;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_f32_to_bf16, src, dst, n);
}
#endif

static inline void run_dequant_to_bf16(
    uint32_t kind, const void* w, const void* s, const void* b, __nv_bfloat16* dst,
    uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    const size_t tot = static_cast<size_t>(N) * K;
    if (tot == 0u) return;
    const bool w_al16 = ((reinterpret_cast<uintptr_t>(w) & 15ULL) == 0ULL);
    const bool d_al16 = ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL);
    const bool d_al8  = ((reinterpret_cast<uintptr_t>(dst) & 7ULL) == 0ULL);
    size_t work = tot;
    if (kind == WK_BF16 && w_al16 && d_al16 && ((tot & 7u) == 0u)) work = tot >> 3u;
    else if (kind == WK_F32 && w_al16 && d_al8 && ((tot & 3u) == 0u)) work = tot >> 2u;
    else if ((kind == WK_FP8 || kind == WK_INT8) && w_al16 && d_al16 && ((K & 15u) == 0u)) work = tot >> 4u;
    else if (kind == WK_AFFINE && bits == 4u && w_al16 && d_al16 &&
             ((wpr & 3u) == 0u) && ((K & 31u) == 0u) && gs >= 32u && ((gs & 31u) == 0u)) work = static_cast<size_t>(N) * (wpr >> 2u);
    else if (kind == WK_AFFINE && bits == 8u && w_al16 && d_al16 &&
             ((wpr & 3u) == 0u) && ((K & 15u) == 0u) && gs >= 16u && ((gs & 15u) == 0u)) work = static_cast<size_t>(N) * (wpr >> 2u);
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_dequant_to_bf16, kind, w, s, b, dst, N, K, bits, gs, wpr);
}

static inline void run_diff_qgemm_direct(
    uint32_t kind, const void* w, const void* s, const void* b, const float* bias,
    const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    if (M == 0u || N == 0u || K == 0u) return;
    const bool pdl_on = diffusion_pdl_enabled();
    for (uint32_t m0 = 0u; m0 < M; m0 += 65535u) {
        const uint32_t mc = std::min(M - m0, 65535u);
        be_launch_pdl(nullptr, dim3((N + 7u) / 8u, mc), dim3(256u), 0, pdl_on, k_diff_qgemm_direct,
                      kind, w, s, b, bias,
                      x + static_cast<size_t>(m0) * K, y + static_cast<size_t>(m0) * N,
                      mc, N, K, bits, gs, wpr);
    }
}

#if defined(BE_HAS_CUBLASLT)
static inline void run_add_bias_rows(float* y, const float* bias, uint32_t M, uint32_t N) {
    const size_t yn = static_cast<size_t>(M) * N;
    if (yn == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((yn + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_add_bias_rows, y, bias, M, N);
}
#endif

static inline void run_embed_lookup(
    uint32_t kind, const void* w, const void* s, const void* b, const int32_t* ids, float* out,
    uint32_t M, uint32_t H, uint32_t bits, uint32_t gs, uint32_t wpr)
{
    if (M == 0u || H == 0u) return;
    const bool pdl_on = diffusion_pdl_enabled();
    for (uint32_t m0 = 0u; m0 < M; m0 += 65535u) {
        const uint32_t mc = std::min(M - m0, 65535u);
        be_launch_pdl(nullptr, dim3((H + 255u) / 256u, mc), dim3(256u), 0, pdl_on, k_embed_lookup,
                      kind, w, s, b, ids + m0, out + static_cast<size_t>(m0) * H, mc, H, bits, gs, wpr);
    }
}

static inline void run_rmsnorm_rows(const float* x, const float* w, float* out, uint32_t M, uint32_t H, float eps) {
    if (M == 0u || H == 0u) return;
    be_launch_pdl(nullptr, dim3(M), dim3(256u), 0, diffusion_pdl_enabled(), k_rmsnorm_rows, x, w, out, M, H, eps);
}

static inline void run_layernorm_mod(
    const float* x, const float* w, const float* b, const float* mod_scale, const float* mod_shift,
    float* out, uint32_t M, uint32_t H, float eps)
{
    if (M == 0u || H == 0u) return;
    be_launch_pdl(nullptr, dim3(M), dim3(256u), 0, diffusion_pdl_enabled(), k_layernorm_mod,
                  x, w, b, mod_scale, mod_shift, out, M, H, eps);
}

static inline void run_elem_act_pair(const float* gate, const float* up, float* out, size_t n, uint32_t kind) {
    if (n == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((n + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_elem_act_pair, gate, up, out, n, kind);
}

static inline void run_flux2_swiglu_split(const float* x2, float* out, uint32_t M, uint32_t I) {
    const size_t tot = static_cast<size_t>(M) * I;
    if (tot == 0u) return;
    const bool vec4 = (x2 != out) && ((I & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x2) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(out) & 15ULL) == 0ULL);
    const size_t work = vec4 ? (tot >> 2u) : tot;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_flux2_swiglu_split, x2, out, M, I);
}

static inline void run_unary_act(float* x, size_t n, uint32_t kind) {
    if (n == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((n + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_unary_act, x, n, kind);
}

static inline void run_residual_gated(float* x, const float* delta, const float* gate, uint32_t M, uint32_t H) {
    const size_t tot = static_cast<size_t>(M) * H;
    if (tot == 0u) return;
    const bool vec4 = ((H & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(delta) & 15ULL) == 0ULL) &&
                      (!gate || ((reinterpret_cast<uintptr_t>(gate) & 15ULL) == 0ULL));
    const size_t work = vec4 ? (tot >> 2u) : tot;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_residual_gated, x, delta, gate, M, H);
}

static inline void run_slice_cols(
    const float* src, float* dst, uint32_t M, uint32_t src_stride, uint32_t col_off, uint32_t dst_cols)
{
    const size_t tot = static_cast<size_t>(M) * dst_cols;
    if (tot == 0u) return;
    const bool vec4 = (src != dst) && ((src_stride & 3u) == 0u) && ((col_off & 3u) == 0u) &&
                      ((dst_cols & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL);
    const size_t work = vec4 ? (tot >> 2u) : tot;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_slice_cols, src, dst, M, src_stride, col_off, dst_cols);
}

static inline void run_concat_cols(
    const float* a, uint32_t ca, const float* b, uint32_t cb, float* dst, uint32_t M)
{
    const size_t tot = static_cast<size_t>(M) * (ca + cb);
    if (tot == 0u) return;
    const bool vec4 = (a != dst) && (b != dst) && ((ca & 3u) == 0u) && ((cb & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(a) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(b) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15ULL) == 0ULL);
    const size_t work = vec4 ? (tot >> 2u) : tot;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_concat_cols, a, ca, b, cb, dst, M);
}

static inline void run_concat_cols_to_row_fp8_pad(
    const float* a, uint32_t ca, const float* b, uint32_t cb,
    __nv_fp8_e4m3* x_fp8, float* s_x, uint32_t M, uint32_t M_pad)
{
    if (M_pad == 0u || (ca + cb) == 0u) return;
    be_launch_pdl(nullptr, dim3(M_pad), dim3(256u), 0, diffusion_pdl_enabled(),
                  k_concat_cols_to_row_fp8_pad, a, ca, b, cb, x_fp8, s_x, M, M_pad);
}

static inline void run_groupnorm_2d_rect_stats(
    const float* x, float* out_sum, float* out_sq,
    uint32_t C, uint32_t H, uint32_t W, uint32_t groups,
    uint32_t y0, uint32_t y1, uint32_t x0, uint32_t x1)
{
    if (groups == 0u || C == 0u || y1 <= y0 || x1 <= x0) return;
    be_launch_pdl(nullptr, dim3(groups), dim3(256u), 0, diffusion_pdl_enabled(),
                  k_groupnorm_2d_rect_stats, x, out_sum, out_sq, C, H, W, groups, y0, y1, x0, x1);
}

static inline void run_groupnorm_2d_apply_ext(
    const float* x, const float* w, const float* b, const float* ext_mean, const float* ext_inv,
    float* y, uint32_t C, uint32_t HW, uint32_t groups, uint32_t apply_silu)
{
    if (groups == 0u || C == 0u || HW == 0u) return;
    be_launch_pdl(nullptr, dim3(groups), dim3(256u), 0, diffusion_pdl_enabled(),
                  k_groupnorm_2d_apply_ext, x, w, b, ext_mean, ext_inv, y, C, HW, groups, apply_silu);
}

static inline void run_groupnorm_2d(
    const float* x, const float* w, const float* b, float* y,
    uint32_t C, uint32_t HW, uint32_t groups, float eps, uint32_t apply_silu)
{
    if (groups == 0u || C == 0u || HW == 0u) return;
    be_launch_pdl(nullptr, dim3(groups), dim3(256u), 0, diffusion_pdl_enabled(),
                  k_groupnorm_2d, x, w, b, y, C, HW, groups, eps, apply_silu);
}

static inline void run_wan_rmsnorm_cs(
    const float* x, const float* gamma, float* y, uint32_t C, size_t S, uint32_t apply_silu)
{
    if (S == 0u || C == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((S + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_wan_rmsnorm_cs, x, gamma, y, C, S, apply_silu);
}

static inline void run_im2col_2d_chunk(
    const float* img, float* col, uint32_t C_in, uint32_t H, uint32_t W, uint32_t kH, uint32_t kW,
    int32_t pad_t, int32_t pad_l, uint32_t stride, uint32_t out_W, uint32_t K_pad, uint32_t m_start, uint32_t m_cnt)
{
    const size_t ik = static_cast<size_t>(m_cnt) * K_pad;
    if (ik == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((ik + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_im2col_2d_chunk,
                  img, col, C_in, H, W, kH, kW, pad_t, pad_l, stride, out_W, K_pad, m_start, m_cnt);
}

static inline void run_im2col_2d_chunk_bf16(
    const float* img, __nv_bfloat16* col, uint32_t C_in, uint32_t H, uint32_t W, uint32_t kH, uint32_t kW,
    int32_t pad_t, int32_t pad_l, uint32_t stride, uint32_t out_W, uint32_t K_pad, uint32_t m_start, uint32_t m_cnt)
{
    const size_t ik = static_cast<size_t>(m_cnt) * K_pad;
    if (ik == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((ik + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_im2col_2d_chunk_bf16,
                  img, col, C_in, H, W, kH, kW, pad_t, pad_l, stride, out_W, K_pad, m_start, m_cnt);
}

static inline void run_im2col_causal3d_chunk(
    const float* vol, float* col, uint32_t C_in, uint32_t T, uint32_t H, uint32_t W,
    uint32_t kT, uint32_t kH, uint32_t kW, int32_t pad_h, int32_t pad_w,
    uint32_t t_min, uint32_t m_start, uint32_t m_cnt)
{
    const size_t ik = static_cast<size_t>(m_cnt) * C_in * kT * kH * kW;
    if (ik == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((ik + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_im2col_causal3d_chunk,
                  vol, col, C_in, T, H, W, kT, kH, kW, pad_h, pad_w, t_min, m_start, m_cnt);
}

static inline void run_scatter_mc_to_cm(
    const float* src, float* dst, uint32_t C_out, uint32_t src_stride, uint32_t M_tot, uint32_t m_start, uint32_t m_cnt)
{
    const size_t ok = static_cast<size_t>(m_cnt) * C_out;
    if (ok == 0u) return;
    const bool vec4 = (src != dst) && (src_stride == C_out) && ((C_out & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);
    const size_t work = vec4 ? (ok >> 2u) : ok;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_scatter_mc_to_cm, src, dst, C_out, src_stride, M_tot, m_start, m_cnt);
}

static inline void run_f32_to_row_fp8_pad(
    const float* x, __nv_fp8_e4m3* x_fp8, float* s_x, uint32_t M, uint32_t M_pad, uint32_t K)
{
    if (M_pad == 0u || K == 0u) return;
    be_launch_pdl(nullptr, dim3(M_pad), dim3(256u), 0, diffusion_pdl_enabled(),
                  k_f32_to_row_fp8_pad, x, x_fp8, s_x, M, M_pad, K);
}

static inline void run_fp8_rescale_bf16_to_f32(
    const __nv_bfloat16* c_bf16, const float* s_x, const float* s_w, const float* bias,
    float* y, uint32_t M, uint32_t N)
{
    const size_t tot = static_cast<size_t>(M) * N;
    if (tot == 0u) return;
    const bool vec8 = ((N & 7u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(c_bf16) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL) &&
                      (!s_w || ((reinterpret_cast<uintptr_t>(s_w) & 15ULL) == 0ULL)) &&
                      (!bias || ((reinterpret_cast<uintptr_t>(bias) & 15ULL) == 0ULL));
    const size_t work = vec8 ? (tot >> 3u) : tot;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_fp8_rescale_bf16_to_f32, c_bf16, s_x, s_w, bias, y, M, N);
}

#if defined(BE_HAS_CUBLASLT)
static inline void run_dequant_affine4_to_fp8_tile(
    const uint32_t* w, const uint16_t* s, const uint16_t* b, const float* sw,
    __nv_fp8_e4m3* dst, uint32_t nc, uint32_t K, uint32_t gs, uint32_t wpr)
{
    const size_t work = static_cast<size_t>(nc) * (wpr >> 2u);
    if (work == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_dequant_affine4_to_fp8_tile, w, s, b, sw, dst, nc, K, gs, wpr);
}
#endif

static inline void run_flux2_sng_split_swiglu_f32(
    const float* sng_proj, float* q, float* k, float* v, float* ff1, uint32_t S_tot, uint32_t D, uint32_t MLP)
{
    const size_t work = static_cast<size_t>(S_tot) * ((3u * D + MLP) >> 2u);
    if (work == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_flux2_sng_split_swiglu_f32, sng_proj, q, k, v, ff1, S_tot, D, MLP);
}

static inline void run_flux2_sng_rescale_split_swiglu_bf16(
    const __nv_bfloat16* c_bf16, const float* s_x, const float* s_w, const float* bias,
    float* q, float* k, float* v, float* ff1, uint32_t S_tot, uint32_t D, uint32_t MLP)
{
    const size_t work = static_cast<size_t>(S_tot) * ((3u * D + MLP) >> 3u);
    if (work == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_flux2_sng_rescale_split_swiglu_bf16,
                  c_bf16, s_x, s_w, bias, q, k, v, ff1, S_tot, D, MLP);
}

static inline void run_timestep_sinusoidal_256(float* d_out256, float t_scaled) {
    be_launch_pdl(nullptr, dim3(1u), dim3(128u), 0, diffusion_pdl_enabled(),
                  k_timestep_sinusoidal_256, d_out256, t_scaled);
}

static inline void run_euler_step(float* lat, const float* v_pred, float dt, size_t n) {
    if (n == 0u) return;
    const bool vec4 = ((n & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(lat) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(v_pred) & 15ULL) == 0ULL);
    const size_t work = vec4 ? (n >> 2u) : n;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_euler_step, lat, v_pred, dt, n);
}

static inline void run_wan_patchify_64(const float* lat_cthw, float* out_p64, uint32_t T_lat, uint32_t H_lat, uint32_t W_lat) {
    const size_t tot = static_cast<size_t>(T_lat) * (H_lat >> 1u) * (W_lat >> 1u) * 64u;
    if (tot == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((tot + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_wan_patchify_64, lat_cthw, out_p64, T_lat, H_lat, W_lat);
}

static inline void run_wan_unpatchify_euler_64(float* lat_cthw, const float* out64, float dt, uint32_t T_lat, uint32_t H_lat, uint32_t W_lat) {
    const size_t tot = static_cast<size_t>(T_lat) * (H_lat >> 1u) * (W_lat >> 1u) * 64u;
    if (tot == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((tot + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_wan_unpatchify_euler_64, lat_cthw, out64, dt, T_lat, H_lat, W_lat);
}

static inline void run_transpose_2d(const float* src, float* dst, uint32_t R, uint32_t C) {
    const size_t tot = static_cast<size_t>(R) * C;
    if (tot == 0u) return;
    const bool vec4 = (src != dst) && ((C & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);
    const size_t work = vec4 ? (tot >> 2u) : tot;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_transpose_2d, src, dst, R, C);
}

static inline void run_upsample_nearest2x(const float* src, float* dst, uint32_t B_C, uint32_t H, uint32_t W) {
    const size_t tot = static_cast<size_t>(B_C) * (H * 2u) * (W * 2u);
    if (tot == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((tot + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_upsample_nearest2x, src, dst, B_C, H, W);
}

static inline void run_diff_rmsnorm3d_silu(
    const float* x, const float* gamma, float* y, uint32_t C, size_t S, uint32_t apply_silu)
{
    if (S == 0u || C == 0u) return;
    const bool vec4 = ((S & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL);
    const size_t work = vec4 ? (S >> 2u) : S;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_diff_rmsnorm3d_silu_pdl, x, gamma, y, C, S, apply_silu);
}

static inline void run_diff_conv3d_causal_tile_bf16(
    const float* vol, const float* cache, __nv_bfloat16* col_bf16,
    uint32_t C_in, uint32_t T_chunk, uint32_t H, uint32_t W,
    uint32_t kT, uint32_t kH, uint32_t kW, int32_t pad_h, int32_t pad_w,
    uint32_t t_min, uint32_t cache_cap, uint32_t cache_valid,
    uint32_t K_pad, uint32_t m_start, uint32_t m_cnt)
{
    const size_t ik = static_cast<size_t>(m_cnt) * K_pad;
    if (ik == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((ik + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_diff_conv3d_causal_tile_pdl,
                  vol, cache, col_bf16, C_in, T_chunk, H, W, kT, kH, kW, pad_h, pad_w,
                  t_min, cache_cap, cache_valid, K_pad, m_start, m_cnt);
}

static inline void run_diff_conv3d_causal_tile_f32(
    const float* vol, const float* cache, float* col_f32,
    uint32_t C_in, uint32_t T_chunk, uint32_t H, uint32_t W,
    uint32_t kT, uint32_t kH, uint32_t kW, int32_t pad_h, int32_t pad_w,
    uint32_t t_min, uint32_t cache_cap, uint32_t cache_valid,
    uint32_t K_pad, uint32_t m_start, uint32_t m_cnt)
{
    const size_t ik = static_cast<size_t>(m_cnt) * K_pad;
    if (ik == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((ik + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_diff_conv3d_causal_tile_f32_pdl,
                  vol, cache, col_f32, C_in, T_chunk, H, W, kT, kH, kW, pad_h, pad_w,
                  t_min, cache_cap, cache_valid, K_pad, m_start, m_cnt);
}

static inline void run_diff_causal3d_cache_update(
    const float* vol, float* cache, uint32_t C, uint32_t T_chunk, uint32_t HW,
    uint32_t t_min, uint32_t cache_cap, uint32_t old_valid)
{
    if (C == 0u || HW == 0u || cache_cap == 0u || T_chunk <= t_min) return;
    const bool vec4 = ((HW & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(vol) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(cache) & 15ULL) == 0ULL);
    const size_t work = static_cast<size_t>(C) * (vec4 ? (HW >> 2u) : HW);
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_diff_causal3d_cache_update_pdl,
                  vol, cache, C, T_chunk, HW, t_min, cache_cap, old_valid);
}

static inline void run_diff_upsample3d_time_unpack(
    const float* in_cthw, const float* tc_cthw, float* out_cthw,
    uint32_t C, uint32_t T_in, uint32_t T_rest, uint32_t HW, uint32_t has_f0)
{
    const uint32_t T_new = (has_f0 ? 1u : 0u) + 2u * T_rest;
    if (C == 0u || T_new == 0u || HW == 0u) return;
    const bool vec4 = ((HW & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(in_cthw) & 15ULL) == 0ULL) &&
                      (!tc_cthw || ((reinterpret_cast<uintptr_t>(tc_cthw) & 15ULL) == 0ULL)) &&
                      ((reinterpret_cast<uintptr_t>(out_cthw) & 15ULL) == 0ULL);
    const size_t work = static_cast<size_t>(C) * T_new * (vec4 ? (HW >> 2u) : HW);
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_diff_upsample3d_time_unpack_pdl,
                  in_cthw, tc_cthw, out_cthw, C, T_in, T_rest, HW, has_f0);
}

static inline void run_diff_extract_frame_cthw(
    const float* vol, float* frame, uint32_t C, uint32_t T, uint32_t HW, uint32_t t_idx)
{
    if (C == 0u || HW == 0u) return;
    const bool vec4 = ((HW & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(vol) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(frame) & 15ULL) == 0ULL);
    const size_t work = static_cast<size_t>(C) * (vec4 ? (HW >> 2u) : HW);
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_diff_extract_frame_cthw_pdl, vol, frame, C, T, HW, t_idx);
}

static inline void run_diff_insert_frame_cthw(
    const float* frame, float* vol, uint32_t C, uint32_t T, uint32_t HW, uint32_t t_idx)
{
    if (C == 0u || HW == 0u) return;
    const bool vec4 = ((HW & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(frame) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(vol) & 15ULL) == 0ULL);
    const size_t work = static_cast<size_t>(C) * (vec4 ? (HW >> 2u) : HW);
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_diff_insert_frame_cthw_pdl, frame, vol, C, T, HW, t_idx);
}

static inline void run_diff_tile3d_blend(
    const float* tile_cthw, const float* wt, const float* wy, const float* wx,
    float* acc_cthw, float* w_acc,
    uint32_t C, uint32_t T_tile, uint32_t th, uint32_t tw,
    uint32_t T_out, uint32_t H_out, uint32_t W_out,
    uint32_t t0, uint32_t y0, uint32_t x0, uint32_t add_w, uint32_t w_is_2d)
{
    const size_t vox = static_cast<size_t>(T_tile) * th * tw;
    if (vox == 0u || C == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((vox + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_diff_tile3d_blend_pdl,
                  tile_cthw, wt, wy, wx, acc_cthw, w_acc,
                  C, T_tile, th, tw, T_out, H_out, W_out, t0, y0, x0, add_w, w_is_2d);
}

static inline void run_diff_tile3d_finalize_thwc(
    const float* acc_cthw, const float* w_acc, float* out_thwc,
    uint32_t T_out_tot, uint32_t t_start, uint32_t t_cnt,
    uint32_t H_out, uint32_t W_out, uint32_t w_is_2d)
{
    const size_t vox = static_cast<size_t>(t_cnt) * H_out * W_out;
    if (vox == 0u) return;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((vox + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_diff_tile3d_finalize_thwc_pdl,
                  acc_cthw, w_acc, out_thwc, T_out_tot, t_start, t_cnt, H_out, W_out, w_is_2d);
}

static inline void run_diff_rope3d_qk(
    float* d_q, float* d_k, const float* d_wq, const float* d_wk,
    uint32_t T_p, uint32_t H_p, uint32_t W_p, uint32_t nh,
    uint32_t dT, uint32_t dH, uint32_t dW, float theta, float eps, uint32_t per_head_weight = 1u)
{
    const uint32_t S = T_p * H_p * W_p;
    if (S == 0u || nh == 0u) return;
    const float log_theta = std::log(theta);
    const size_t row_el = static_cast<size_t>(nh) * 128u;
    const bool pdl_on = diffusion_pdl_enabled();
    for (uint32_t s0 = 0u; s0 < S; s0 += 65535u) {
        const uint32_t n = std::min(S - s0, 65535u);
        be_launch_pdl(nullptr, dim3(nh, n), dim3(64u), 0, pdl_on, k_diff_rope3d_qk_pdl,
                      d_q + static_cast<size_t>(s0) * row_el,
                      d_k ? (d_k + static_cast<size_t>(s0) * row_el) : static_cast<float*>(nullptr),
                      d_wq, d_wk, n, s0, H_p, W_p, nh, dT, dH, dW, log_theta, eps, per_head_weight);
    }
}

static inline void run_diff_adaln_modulate(
    const float* x, const float* scale_a, const float* scale_b,
    const float* shift_a, const float* shift_b, float* out,
    uint32_t M, uint32_t H, float eps)
{
    if (M == 0u || H == 0u) return;
    be_launch_pdl(nullptr, dim3(M), dim3(256u), 0, diffusion_pdl_enabled(), k_diff_adaln_modulate_pdl,
                  x, scale_a, scale_b, shift_a, shift_b, out, M, H, eps);
}

static inline void run_diff_adaln_gate_residual(
    float* x, const float* y, const float* gate_a, const float* gate_b, uint32_t M, uint32_t H)
{
    const size_t tot = static_cast<size_t>(M) * H;
    if (tot == 0u) return;
    const bool vec4 = ((H & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15ULL) == 0ULL) &&
                      ((reinterpret_cast<uintptr_t>(y) & 15ULL) == 0ULL) &&
                      (!gate_a || ((reinterpret_cast<uintptr_t>(gate_a) & 15ULL) == 0ULL)) &&
                      (!gate_b || ((reinterpret_cast<uintptr_t>(gate_b) & 15ULL) == 0ULL));
    const size_t work = vec4 ? (tot >> 2u) : tot;
    be_launch_pdl(nullptr, dim3(static_cast<uint32_t>((work + 255ULL) / 256ULL)), dim3(256u), 0,
                  diffusion_pdl_enabled(), k_diff_adaln_gate_residual_pdl, x, y, gate_a, gate_b, M, H);
}

static inline void run_diff_f32_to_mxfp4(
    const float* x, uint8_t* x_fp4, uint8_t* x_sc, uint32_t M, uint32_t K, uint32_t K_pad)
{
    const size_t tot_blks = static_cast<size_t>(M) * (K_pad >> 7u);
    if (tot_blks == 0u) return;
    const uint32_t grid_x = static_cast<uint32_t>((tot_blks + 7ULL) >> 3u); /* 8 warps/CTA */
    be_launch_pdl(nullptr, dim3(grid_x), dim3(256u), 0, diffusion_pdl_enabled(),
                  k_diff_f32_to_mxfp4_pdl, x, x_fp4, x_sc, M, K, K_pad);
}

static inline void run_diff_mxfp4_tc_gemm(
    const uint8_t* x_fp4, const uint8_t* x_sc,
    const uint8_t* w_fp4, const uint8_t* w_sc,
    const float* bias, float* y, uint32_t M, uint32_t N, uint32_t K, uint32_t K_pad)
{
    if (M == 0u || N == 0u || K == 0u) return;
    const bool pdl_on = diffusion_pdl_enabled();
    const uint32_t gx = (N + 127u) >> 7u;
    if (M <= 64u) {
        const uint32_t gy = (M + 63u) >> 6u;
        be_launch_pdl(nullptr, dim3(gx, gy), dim3(256u), 0, pdl_on, k_diff_mxfp4_tc_gemm_m64_pdl,
                      x_fp4, x_sc, w_fp4, w_sc, bias, y, M, N, K, K_pad);
    } else {
        const uint32_t gy = (M + 127u) >> 7u;
        be_launch_pdl(nullptr, dim3(gx, gy), dim3(256u), 0, pdl_on, k_diff_mxfp4_tc_gemm_pdl,
                      x_fp4, x_sc, w_fp4, w_sc, bias, y, M, N, K, K_pad);
    }
}

/* ============================================================================
 * 4. Unified DiffLinear + cuBLASLt Tensor Core Context
 * ============================================================================ */
struct DiffLinear {
    WeightKind kind = WK_NONE;
    uint32_t N = 0, K = 0, bits = 0, gs = 0, wpr = 0;
    void* d_w = nullptr;
    void* d_s = nullptr;
    void* d_b = nullptr;
    float* d_fp8_sw = nullptr; /* Precomputed row-amax / 448 scales for L2-tiled Affine -> FP8 TC */
    float* d_bias = nullptr;
    size_t bytes = 0;

    void free_gpu() {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        if (d_b) cudaFree(d_b);
        if (d_fp8_sw) cudaFree(d_fp8_sw);
        if (d_bias) cudaFree(d_bias);
        d_w = d_s = d_b = nullptr;
        d_fp8_sw = nullptr;
        d_bias = nullptr;
        kind = WK_NONE;
    }
};

#if defined(BE_HAS_CUBLASLT)
struct DiffLtPlanKey {
    uint32_t tag; /* 0 = BF16xBF16->F32, 1 = FP8xFP8->BF16 */
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t ldc;
    bool operator==(const DiffLtPlanKey& o) const {
        return tag == o.tag && M == o.M && N == o.N && K == o.K && ldc == o.ldc;
    }
};

struct DiffLtPlanKeyHash {
    size_t operator()(const DiffLtPlanKey& k) const {
        uint64_t h = (static_cast<uint64_t>(k.tag) << 56u) ^ (static_cast<uint64_t>(k.M) << 32u) ^ k.N;
        h ^= (static_cast<uint64_t>(k.K) << 17u) ^ (static_cast<uint64_t>(k.ldc) * 0x9E3779B97F4A7C15ULL);
        return static_cast<size_t>(h ^ (h >> 33u));
    }
};

struct DiffLtAlgoBucketKey {
    uint32_t tag;      /* dtype tag: 0=BF16, 1=FP8 */
    uint32_t M_bucket; /* {16, 32, 64, 128, 256, 512, 2048} */
    uint32_t N;
    uint32_t K;
    bool operator==(const DiffLtAlgoBucketKey& o) const {
        return tag == o.tag && M_bucket == o.M_bucket && N == o.N && K == o.K;
    }
};

struct DiffLtAlgoBucketKeyHash {
    size_t operator()(const DiffLtAlgoBucketKey& k) const {
        uint64_t h = (static_cast<uint64_t>(k.tag) << 56u) ^ (static_cast<uint64_t>(k.M_bucket) << 32u) ^ k.N;
        h ^= static_cast<uint64_t>(k.K) * 0x9E3779B97F4A7C15ULL;
        return static_cast<size_t>(h ^ (h >> 33u));
    }
};

static inline uint32_t diff_lt_m_bucket(uint32_t M) {
    if (M <= 16u)   return 16u;
    if (M <= 32u)   return 32u;
    if (M <= 64u)   return 64u;
    if (M <= 128u)  return 128u;
    if (M <= 256u)  return 256u;
    if (M <= 512u)  return 512u;
    if (M <= 2048u) return 2048u;
    return (M + 255u) & ~255u;
}
#endif

#if defined(BE_HAS_CUBLASLT)
struct DiffLtPlan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayout_t lB = nullptr;
    cublasLtMatrixLayout_t lC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};
#else
struct DiffLtPlan {
    bool valid = false;
};
#endif

} // anonymous namespace

namespace diff_ulysses_detail {

/* Optional Ulysses Sequence-Parallel RoCEv2 hook for multi-Spark FLUX.2 / Wan 2.2 DiT
 * (resolved dynamically via dlsym when libbloodengine_cuda_spark is loaded; zero link coupling!) */
struct DiffUlyssesRoceHooks {
    using AllGatherFp8Fn  = int32_t (*)(void*, const void*, void*, size_t, void*);
    using AllReduceBf16Fn = int32_t (*)(void*, void*, size_t, void*);
    void*           roce_comm    = nullptr;
    uint32_t        world_size   = 1u;
    uint32_t        rank         = 0u;
    AllGatherFp8Fn  allgather_fn = nullptr;
    AllReduceBf16Fn allreduce_fn = nullptr;

    void resolve_runtime_symbols() {
        if (!allgather_fn) {
            allgather_fn = reinterpret_cast<AllGatherFp8Fn>(dlsym(RTLD_DEFAULT, "be_roce_allgather_fp8"));
        }
        if (!allreduce_fn) {
            allreduce_fn = reinterpret_cast<AllReduceBf16Fn>(dlsym(RTLD_DEFAULT, "be_roce_allreduce_bf16"));
        }
    }

    bool ulysses_allgather_kv_fp8(const void* d_local, void* d_full, size_t local_bytes, cudaStream_t stream) const {
        if (!roce_comm || world_size <= 1u || !allgather_fn) return true;
        return allgather_fn(roce_comm, d_local, d_full, local_bytes, stream) == 0;
    }

    bool ulysses_allreduce_hidden_bf16(void* d_buf, size_t elems, cudaStream_t stream) const {
        if (!roce_comm || world_size <= 1u || !allreduce_fn) return true;
        return allreduce_fn(roce_comm, d_buf, elems, stream) == 0;
    }
};

} // namespace diff_ulysses_detail

namespace {

using diff_ulysses_detail::DiffUlyssesRoceHooks;

/* Persistent CUDA Graph DiT Step Runner (captures repeated DiT steps on a dedicated non-blocking stream!) */
struct DiffStepGraphCache {
    cudaStream_t    stream   = nullptr;
    cudaGraph_t     graph    = nullptr;
    cudaGraphExec_t exec     = nullptr;
    uint64_t        sig      = 0ULL;
    bool            captured = false;

    void ensure_stream() {
        if (!stream) cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    }

    void reset_graph() {
        if (exec)  { cudaGraphExecDestroy(exec); exec = nullptr; }
        if (graph) { cudaGraphDestroy(graph);    graph = nullptr; }
        captured = false;
        sig = 0ULL;
    }

    void destroy() {
        reset_graph();
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }

    template <typename StepBodyFn>
    bool run_or_capture(uint64_t step_sig, StepBodyFn&& body) {
        const char* ng = std::getenv("BE_DIFF_NO_GRAPH");
        if (ng && ng[0] == '1') {
            body(nullptr);
            return true;
        }
        ensure_stream();
        if (!stream) {
            body(nullptr);
            return true;
        }
        if (captured && sig != step_sig) reset_graph();
        if (!captured) {
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                body(stream);
                cudaGraph_t g = nullptr;
                if (cudaStreamEndCapture(stream, &g) == cudaSuccess && g != nullptr) {
                    cudaGraphExec_t ge = nullptr;
                    if (cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0) == cudaSuccess) {
                        graph = g;
                        exec = ge;
                        sig = step_sig;
                        captured = true;
                    } else {
                        cudaGraphDestroy(g);
                    }
                }
            }
            if (!captured) {
                body(stream);
                return true;
            }
        }
        const cudaError_t lc = cudaGraphLaunch(exec, stream);
        return lc == cudaSuccess;
    }
};

struct DiffGpuCtx {
#if defined(BE_HAS_CUBLASLT)
    cublasLtHandle_t lt = nullptr;
#endif
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 32ULL << 20;
    __nv_bfloat16* d_w_bf16 = nullptr;
    size_t w_bf16_cap = 0;
    __nv_bfloat16* d_x_bf16 = nullptr;
    size_t x_bf16_cap = 0;
    __nv_fp8_e4m3* d_w_fp8 = nullptr;
    size_t w_fp8_cap = 0;
    __nv_fp8_e4m3* d_x_fp8 = nullptr;
    size_t x_fp8_cap = 0;
    float* d_sx = nullptr;
    size_t sx_cap = 0;
    __nv_bfloat16* d_c_bf16 = nullptr;
    size_t c_bf16_cap = 0;
    uint8_t* d_x_fp4 = nullptr;
    size_t x_fp4_cap = 0;
    uint8_t* d_x_mxfp4_sc = nullptr;
    size_t x_mxfp4_sc_cap = 0;
    float* d_im2col = nullptr;
    size_t im2col_cap = 0;
    float* d_conv_tile = nullptr;
    size_t conv_tile_cap = 0;
#if defined(BE_HAS_CUBLASLT)
    std::unordered_map<DiffLtPlanKey, DiffLtPlan, DiffLtPlanKeyHash> plans;
    std::unordered_map<DiffLtAlgoBucketKey, cublasLtMatmulAlgo_t, DiffLtAlgoBucketKeyHash> lt_algo_cache;
#endif
    DiffStepGraphCache step_graph;
    DiffUlyssesRoceHooks ulysses_roce;
    uint32_t cfg_batch = 1u; /* Batched DiT / CFG batching B in 1..4 */
    const float* last_x_fp8_ptr = nullptr;
    uint32_t last_x_fp8_M = 0u, last_x_fp8_K = 0u;
    const float* last_x_bf16_ptr = nullptr;
    uint32_t last_x_bf16_M = 0u, last_x_bf16_K = 0u;
    const float* last_x_mxfp4_ptr = nullptr;
    uint32_t last_x_mxfp4_M = 0u, last_x_mxfp4_K = 0u;

#if defined(BE_HAS_CUBLASLT)
    bool lookup_algo(uint32_t tag, uint32_t M, uint32_t N, uint32_t K, cublasLtMatmulAlgo_t& out_algo) const {
        const DiffLtAlgoBucketKey bk{ tag, diff_lt_m_bucket(M), N, K };
        auto it = lt_algo_cache.find(bk);
        if (it == lt_algo_cache.end()) return false;
        out_algo = it->second;
        return true;
    }

    void store_algo(uint32_t tag, uint32_t M, uint32_t N, uint32_t K, const cublasLtMatmulAlgo_t& algo) {
        const DiffLtAlgoBucketKey bk{ tag, diff_lt_m_bucket(M), N, K };
        lt_algo_cache[bk] = algo;
    }
#endif

    void init() {
#if defined(BE_HAS_CUBLASLT)
        cublasLtCreate(&lt);
        cudaMalloc(&lt_ws, lt_ws_bytes);
#endif
    }
    void clear_plans() {
#if defined(BE_HAS_CUBLASLT)
        for (auto& kv : plans) {
            if (kv.second.lA) cublasLtMatrixLayoutDestroy(kv.second.lA);
            if (kv.second.lB) cublasLtMatrixLayoutDestroy(kv.second.lB);
            if (kv.second.lC) cublasLtMatrixLayoutDestroy(kv.second.lC);
            if (kv.second.op) cublasLtMatmulDescDestroy(kv.second.op);
        }
        lt_algo_cache.clear();
        plans.clear();
#endif
    }
    void invalidate_x_cache() {
        last_x_fp8_ptr = nullptr;
        last_x_bf16_ptr = nullptr;
        last_x_mxfp4_ptr = nullptr;
    }
    ~DiffGpuCtx() {
        step_graph.destroy();
        clear_plans();
        if (d_w_bf16) cudaFree(d_w_bf16);
        if (d_x_bf16) cudaFree(d_x_bf16);
        if (d_w_fp8) cudaFree(d_w_fp8);
        if (d_x_fp8) cudaFree(d_x_fp8);
        if (d_sx) cudaFree(d_sx);
        if (d_c_bf16) cudaFree(d_c_bf16);
        if (d_x_fp4) cudaFree(d_x_fp4);
        if (d_x_mxfp4_sc) cudaFree(d_x_mxfp4_sc);
        if (d_im2col) cudaFree(d_im2col);
        if (d_conv_tile) cudaFree(d_conv_tile);
        if (lt_ws) cudaFree(lt_ws);
#if defined(BE_HAS_CUBLASLT)
        if (lt) cublasLtDestroy(lt);
#endif
    }
    void release_dit_scratch() {
        invalidate_x_cache();
        if (d_w_bf16)     { cudaFree(d_w_bf16);     d_w_bf16 = nullptr;     w_bf16_cap = 0; }
        if (d_x_bf16)     { cudaFree(d_x_bf16);     d_x_bf16 = nullptr;     x_bf16_cap = 0; }
        if (d_w_fp8)      { cudaFree(d_w_fp8);      d_w_fp8 = nullptr;      w_fp8_cap = 0; }
        if (d_x_fp8)      { cudaFree(d_x_fp8);      d_x_fp8 = nullptr;      x_fp8_cap = 0; }
        if (d_sx)         { cudaFree(d_sx);         d_sx = nullptr;         sx_cap = 0; }
        if (d_c_bf16)     { cudaFree(d_c_bf16);     d_c_bf16 = nullptr;     c_bf16_cap = 0; }
        if (d_x_fp4)      { cudaFree(d_x_fp4);      d_x_fp4 = nullptr;      x_fp4_cap = 0; }
        if (d_x_mxfp4_sc) { cudaFree(d_x_mxfp4_sc); d_x_mxfp4_sc = nullptr; x_mxfp4_sc_cap = 0; }
    }
    void ensure_x_mxfp4(size_t fp4_bytes, size_t sc_bytes) {
        if (fp4_bytes > x_fp4_cap) {
            if (d_x_fp4) cudaFree(d_x_fp4);
            x_fp4_cap = std::max(fp4_bytes, static_cast<size_t>(4096ULL * 2560ULL));
            cudaMalloc(&d_x_fp4, x_fp4_cap);
            last_x_mxfp4_ptr = nullptr;
        }
        if (sc_bytes > x_mxfp4_sc_cap) {
            if (d_x_mxfp4_sc) cudaFree(d_x_mxfp4_sc);
            x_mxfp4_sc_cap = std::max(sc_bytes, static_cast<size_t>(4096ULL * 160ULL));
            cudaMalloc(&d_x_mxfp4_sc, x_mxfp4_sc_cap);
            last_x_mxfp4_ptr = nullptr;
        }
    }
    void ensure_w_bf16(size_t elems) {
        if (elems > w_bf16_cap) {
            if (d_w_bf16) cudaFree(d_w_bf16);
            w_bf16_cap = std::max(elems, static_cast<size_t>(4ULL << 20)); /* >= 8 MiB L2 tile */
            cudaMalloc(&d_w_bf16, w_bf16_cap * sizeof(__nv_bfloat16));
        }
    }
    void ensure_x_bf16(size_t elems) {
        if (elems > x_bf16_cap) {
            if (d_x_bf16) cudaFree(d_x_bf16);
            x_bf16_cap = std::max(elems, static_cast<size_t>(4096ULL * 4608ULL));
            cudaMalloc(&d_x_bf16, x_bf16_cap * sizeof(__nv_bfloat16));
            last_x_bf16_ptr = nullptr;
        }
    }
    void ensure_w_fp8(size_t elems) {
        if (elems > w_fp8_cap) {
            if (d_w_fp8) cudaFree(d_w_fp8);
            w_fp8_cap = std::max(elems, static_cast<size_t>(8ULL << 20)); /* >= 8 MiB L2 tile */
            cudaMalloc(&d_w_fp8, w_fp8_cap * sizeof(__nv_fp8_e4m3));
        }
    }
    void ensure_x_fp8(size_t elems, size_t m_pad) {
        if (elems > x_fp8_cap) {
            if (d_x_fp8) cudaFree(d_x_fp8);
            x_fp8_cap = std::max(elems, static_cast<size_t>(4096ULL * 12288ULL));
            cudaMalloc(&d_x_fp8, x_fp8_cap * sizeof(__nv_fp8_e4m3));
            last_x_fp8_ptr = nullptr;
        }
        if (m_pad > sx_cap) {
            if (d_sx) cudaFree(d_sx);
            sx_cap = std::max(m_pad, static_cast<size_t>(8192ULL));
            cudaMalloc(&d_sx, sx_cap * sizeof(float));
            last_x_fp8_ptr = nullptr;
        }
    }
    void ensure_c_bf16(size_t elems) {
        if (elems > c_bf16_cap) {
            if (d_c_bf16) cudaFree(d_c_bf16);
            c_bf16_cap = std::max(elems, static_cast<size_t>(1088ULL * 27648ULL));
            cudaMalloc(&d_c_bf16, c_bf16_cap * sizeof(__nv_bfloat16));
        }
    }
    void ensure_im2col(size_t elems) {
        if (elems > im2col_cap) {
            if (d_im2col) cudaFree(d_im2col);
            im2col_cap = std::max(elems, static_cast<size_t>(4096ULL * 4608ULL));
            cudaMalloc(&d_im2col, im2col_cap * sizeof(float));
        }
    }
    void ensure_conv_tile(size_t elems) {
        if (elems > conv_tile_cap) {
            if (d_conv_tile) cudaFree(d_conv_tile);
            conv_tile_cap = std::max(elems, static_cast<size_t>(8192ULL * 512ULL));
            cudaMalloc(&d_conv_tile, conv_tile_cap * sizeof(float));
        }
    }

    static inline uint32_t choose_l2_tile_n(uint32_t N, uint32_t K, uint32_t elem_bytes, uint32_t align_n) {
        constexpr size_t kTargetBytes = 8ULL << 20; /* 8 MiB tile fits cleanly inside GB10 24 MiB L2 */
        const size_t row_bytes = static_cast<size_t>(K) * elem_bytes;
        if (row_bytes == 0u || static_cast<size_t>(N) * row_bytes <= kTargetBytes) return N;
        uint32_t nt = static_cast<uint32_t>(kTargetBytes / row_bytes);
        nt = (nt / align_n) * align_n;
        if (nt < align_n) nt = align_n;
        return std::min(N, nt);
    }

    const DiffLtPlan* get_plan(
        uint32_t tag, uint32_t M, uint32_t N, uint32_t K, uint32_t ldc,
        const void* tune_a = nullptr, const void* tune_b = nullptr, void* tune_c = nullptr)
    {
#if defined(BE_HAS_CUBLASLT)
        const DiffLtPlanKey key{ tag, M, N, K, ldc };
        auto it = plans.find(key);
        if (it != plans.end()) return it->second.valid ? &it->second : nullptr;

        DiffLtPlan p;
        const cudaDataType_t a_dt = (tag == 1u) ? CUDA_R_8F_E4M3 : CUDA_R_16BF;
        const cudaDataType_t c_dt = (tag == 1u) ? CUDA_R_16BF    : CUDA_R_32F;
        cublasOperation_t trans_a = CUBLAS_OP_T, trans_b = CUBLAS_OP_N;
        if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            return nullptr;
        }
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
        cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
        cublasLtMatrixLayoutCreate(&p.lA, a_dt, K, N, K);
        cublasLtMatrixLayoutCreate(&p.lB, a_dt, K, M, K);
        cublasLtMatrixLayoutCreate(&p.lC, c_dt, N, M, ldc);

        /* Fast path: reuse persistent `(M_bucket, N, K, dtype)` LtAlgoCache entry with 0 heuristic queries! */
        cublasLtMatmulAlgo_t cached_algo{};
        cublasLtMatmulHeuristicResult_t chk_cached{};
        const bool found = lookup_algo(tag, M, N, K, cached_algo) &&
                           (cublasLtMatmulAlgoCheck(lt, p.op, p.lA, p.lB, p.lC, p.lC, &cached_algo, &chk_cached) == CUBLAS_STATUS_SUCCESS);
        if (found) {
            p.algo = cached_algo;
            p.valid = true;
            auto ins = plans.emplace(key, p);
            return ins.first->second.valid ? &ins.first->second : nullptr;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
        cublasLtMatmulHeuristicResult_t hr[16]{};
        cublasLtMatmulAlgo_t valid_algos[16]{};
        int ret = 0, n_valid = 0;
        if (!found && cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.lA, p.lB, p.lC, p.lC, pref, 16, hr, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
            for (int i = 0; i < ret; ++i) {
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(lt, p.op, p.lA, p.lB, p.lC, p.lC, &hr[i].algo, &chk) == CUBLAS_STATUS_SUCCESS) {
                    valid_algos[n_valid++] = hr[i].algo;
                }
            }
        }
        cublasLtMatmulPreferenceDestroy(pref);

        if (n_valid > 0) {
            int best_idx = 0;
            if (n_valid > 1 && tune_a && tune_b && tune_c && M >= 64u) {
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                cudaEventCreate(&ev0);
                cudaEventCreate(&ev1);
                const float alpha = 1.0f, beta = 0.0f;
                float best_ms = 1e30f;
                const int probe_cnt = std::min(n_valid, 8);
                for (int i = 0; i < probe_cnt; ++i) {
                    if (cublasLtMatmul(lt, p.op, &alpha, tune_a, p.lA, tune_b, p.lB, &beta,
                                       tune_c, p.lC, tune_c, p.lC, &valid_algos[i], lt_ws, lt_ws_bytes, 0) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    cudaEventRecord(ev0, 0);
                    for (int rep = 0; rep < 3; ++rep) {
                        cublasLtMatmul(lt, p.op, &alpha, tune_a, p.lA, tune_b, p.lB, &beta,
                                       tune_c, p.lC, tune_c, p.lC, &valid_algos[i], lt_ws, lt_ws_bytes, 0);
                    }
                    cudaEventRecord(ev1, 0);
                    cudaEventSynchronize(ev1);
                    float ms = 1e30f;
                    if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms < best_ms) {
                        best_ms = ms;
                        best_idx = i;
                    }
                }
                cudaEventDestroy(ev0);
                cudaEventDestroy(ev1);
            }
            p.algo = valid_algos[best_idx];
            p.valid = true;
            store_algo(tag, M, N, K, p.algo);
        }
        auto ins = plans.emplace(key, p);
        return ins.first->second.valid ? &ins.first->second : nullptr;
#else
        (void)tag; (void)M; (void)N; (void)K; (void)ldc; (void)tune_a; (void)tune_b; (void)tune_c;
        return nullptr;
#endif
    }

    static inline bool can_fp8_tc(const DiffLinear& w, uint32_t M) {
#if !defined(BE_HAS_CUBLASLT)
        (void)w; (void)M;
        return false;
#else
        if (M < 4u || (w.N & 15u) != 0u || (w.K & 15u) != 0u) return false;
        if (w.kind == WK_FP8) return true;
        if (w.kind == WK_AFFINE && w.bits == 4u && w.d_fp8_sw != nullptr &&
            (w.K & 31u) == 0u && w.gs >= 32u && (w.gs & 31u) == 0u && (w.wpr & 3u) == 0u) {
            return true;
        }
        return false;
#endif
    }

    bool prepare_x_fp8(const float* d_x, uint32_t M, uint32_t M_pad, uint32_t K, bool reuse_x) {
        ensure_x_fp8(static_cast<size_t>(M_pad) * K, M_pad);
        if (reuse_x && last_x_fp8_ptr == d_x && last_x_fp8_M == M && last_x_fp8_K == K) return true;
        run_f32_to_row_fp8_pad(d_x, d_x_fp8, d_sx, M, M_pad, K);
        last_x_fp8_ptr = d_x;
        last_x_fp8_M = M;
        last_x_fp8_K = K;
        return true;
    }

    bool run_fp8_matmul_prequant(const DiffLinear& w, uint32_t M_pad) {
#if !defined(BE_HAS_CUBLASLT)
        (void)w; (void)M_pad;
        return false;
#else
        ensure_c_bf16(static_cast<size_t>(M_pad) * w.N);
        const float alpha = 1.0f, beta = 0.0f;
        if (w.kind == WK_FP8) {
            const DiffLtPlan* plan = get_plan(1u, M_pad, w.N, w.K, w.N);
            if (!plan) return false;
            return cublasLtMatmul(lt, plan->op, &alpha, w.d_w, plan->lA, d_x_fp8, plan->lB, &beta,
                                  d_c_bf16, plan->lC, d_c_bf16, plan->lC, &plan->algo, lt_ws, lt_ws_bytes, 0) == CUBLAS_STATUS_SUCCESS;
        }
        /* WK_AFFINE 4-bit: L2-tiled direct unpack to FP8 E4M3 -> FP8 Tensor Core GEMM (zero DRAM matrix expansion!) */
        const uint32_t n_tile = choose_l2_tile_n(w.N, w.K, 1u, 16u);
        ensure_w_fp8(static_cast<size_t>(n_tile) * w.K);
        const uint32_t gpr = w.K / w.gs;
        for (uint32_t n0 = 0u; n0 < w.N; n0 += n_tile) {
            const uint32_t nc = std::min(n_tile, w.N - n0);
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * w.wpr;
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(w.d_s) + static_cast<size_t>(n0) * gpr;
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(w.d_b) + static_cast<size_t>(n0) * gpr;
            run_dequant_affine4_to_fp8_tile(wp, sp, bp, w.d_fp8_sw + n0, d_w_fp8, nc, w.K, w.gs, w.wpr);
            const DiffLtPlan* plan = get_plan(1u, M_pad, nc, w.K, w.N);
            if (!plan || cublasLtMatmul(lt, plan->op, &alpha, d_w_fp8, plan->lA, d_x_fp8, plan->lB, &beta,
                                        d_c_bf16 + n0, plan->lC, d_c_bf16 + n0, plan->lC, &plan->algo, lt_ws, lt_ws_bytes, 0) != CUBLAS_STATUS_SUCCESS) {
                return false;
            }
        }
        return true;
#endif
    }

    bool run_fp8_raw_into_c(const DiffLinear& w, const float* d_x, uint32_t M, uint32_t M_pad, bool reuse_x) {
        prepare_x_fp8(d_x, M, M_pad, w.K, reuse_x);
        return run_fp8_matmul_prequant(w, M_pad);
    }

    /* Fused concat_cols(a[M,ca], b[M,cb]) -> FP8 + Linear (eliminates d_cat DRAM bounce in FLUX.2 single blocks!) */
    void linear_concat_fp8_or_f32(
        const DiffLinear& w, const float* d_a, uint32_t ca, const float* d_b, uint32_t cb,
        float* d_y, float* d_cat_fallback, uint32_t M)
    {
        if (can_fp8_tc(w, M) && ((ca & 3u) == 0u) && ((cb & 3u) == 0u) && (ca + cb == w.K)) {
            const uint32_t M_pad = (M + 15u) & ~15u;
            ensure_x_fp8(static_cast<size_t>(M_pad) * w.K, M_pad);
            run_concat_cols_to_row_fp8_pad(d_a, ca, d_b, cb, d_x_fp8, d_sx, M, M_pad);
            last_x_fp8_ptr = nullptr;
            if (run_fp8_matmul_prequant(w, M_pad)) {
                const float* sw_ptr = (w.kind == WK_FP8) ? reinterpret_cast<const float*>(w.d_s) : w.d_fp8_sw;
                run_fp8_rescale_bf16_to_f32(d_c_bf16, d_sx, sw_ptr, w.d_bias, d_y, M, w.N);
                return;
            }
        }
        run_concat_cols(d_a, ca, d_b, cb, d_cat_fallback, M);
        linear(w, d_cat_fallback, d_y, M);
    }

    void prewarm_linear_shape(const DiffLinear& w, uint32_t M, float* d_tmp_y = nullptr) {
        if (w.kind == WK_NONE || !w.d_w || M < 4u) return;
        if (w.kind == WK_MXFP4) {
            const uint32_t K_pad = (w.K + 127u) & ~127u;
            ensure_x_mxfp4(static_cast<size_t>(M) * (K_pad >> 1u), static_cast<size_t>(M) * (K_pad >> 5u));
            return;
        }
        if (can_fp8_tc(w, M)) {
            const uint32_t M_pad = (M + 15u) & ~15u;
            ensure_x_fp8(static_cast<size_t>(M_pad) * w.K, M_pad);
            ensure_c_bf16(static_cast<size_t>(M_pad) * w.N);
            if (w.kind == WK_FP8) {
                (void)get_plan(1u, M_pad, w.N, w.K, w.N, w.d_w, d_x_fp8, d_c_bf16);
            } else {
                const uint32_t n_tile = choose_l2_tile_n(w.N, w.K, 1u, 16u);
                ensure_w_fp8(static_cast<size_t>(n_tile) * w.K);
                for (uint32_t n0 = 0u; n0 < w.N; n0 += n_tile) {
                    const uint32_t nc = std::min(n_tile, w.N - n0);
                    (void)get_plan(1u, M_pad, nc, w.K, w.N, d_w_fp8, d_x_fp8, d_c_bf16 + n0);
                }
            }
            return;
        }
        if (((w.K & 7u) == 0u) && ((w.N & 3u) == 0u)) {
            ensure_x_bf16(static_cast<size_t>(M) * w.K);
            if (w.kind == WK_BF16) {
                (void)get_plan(0u, M, w.N, w.K, w.N, w.d_w, d_x_bf16, d_tmp_y);
            } else {
                const uint32_t n_tile = choose_l2_tile_n(w.N, w.K, 2u, 16u);
                ensure_w_bf16(static_cast<size_t>(n_tile) * w.K);
                for (uint32_t n0 = 0u; n0 < w.N; n0 += n_tile) {
                    const uint32_t nc = std::min(n_tile, w.N - n0);
                    (void)get_plan(0u, M, nc, w.K, w.N, d_w_bf16, d_x_bf16, d_tmp_y ? (d_tmp_y + n0) : nullptr);
                }
            }
        }
    }

    /* Direct BF16-input GEMM for zero-bounce Conv2d (im2col -> BF16 -> cuBLASLt, no FP32 im2col copy!) */
    void linear_bf16_input(const DiffLinear& w, const __nv_bfloat16* x_bf16, float* d_y, uint32_t M) {
        if (w.kind == WK_NONE || !w.d_w || !x_bf16 || !d_y || M == 0u || w.N == 0u || w.K == 0u) return;
#if defined(BE_HAS_CUBLASLT)
        const float alpha = 1.0f, beta = 0.0f;
        if (w.kind == WK_BF16) {
            const DiffLtPlan* plan = get_plan(0u, M, w.N, w.K, w.N);
            if (plan && cublasLtMatmul(lt, plan->op, &alpha, w.d_w, plan->lA, x_bf16, plan->lB, &beta,
                                       d_y, plan->lC, d_y, plan->lC, &plan->algo, lt_ws, lt_ws_bytes, 0) == CUBLAS_STATUS_SUCCESS) {
                if (w.d_bias) run_add_bias_rows(d_y, w.d_bias, M, w.N);
                return;
            }
        }
        /* Non-BF16 conv weight: L2-tiled BF16 unpack */
        const uint32_t n_tile = choose_l2_tile_n(w.N, w.K, 2u, 4u);
        ensure_w_bf16(static_cast<size_t>(n_tile) * w.K);
        for (uint32_t n0 = 0u; n0 < w.N; n0 += n_tile) {
            const uint32_t nc = std::min(n_tile, w.N - n0);
            dequant_row_slice_to_bf16(w, n0, nc, d_w_bf16);
            const DiffLtPlan* plan = get_plan(0u, M, nc, w.K, w.N);
            if (plan) {
                cublasLtMatmul(lt, plan->op, &alpha, d_w_bf16, plan->lA, x_bf16, plan->lB, &beta,
                               d_y + n0, plan->lC, d_y + n0, plan->lC, &plan->algo, lt_ws, lt_ws_bytes, 0);
            }
        }
        if (w.d_bias) run_add_bias_rows(d_y, w.d_bias, M, w.N);
#else
        ensure_conv_tile(static_cast<size_t>(M) * w.K);
        run_dequant_to_bf16(WK_BF16, x_bf16, nullptr, nullptr, d_x_bf16, 0u, 0u, 16u, 0u, 0u);
        (void)x_bf16;
        run_diff_qgemm_direct(w.kind, w.d_w, w.d_s, w.d_b, w.d_bias, d_conv_tile, d_y, M, w.N, w.K, w.bits, w.gs, w.wpr);
#endif
    }

#if defined(BE_HAS_CUBLASLT)
    static inline void dequant_row_slice_to_bf16(const DiffLinear& w, uint32_t n0, uint32_t nc, __nv_bfloat16* dst) {
        const void* wp = nullptr;
        const void* sp = nullptr;
        const void* bp = nullptr;
        if (w.kind == WK_BF16) {
            wp = reinterpret_cast<const uint16_t*>(w.d_w) + static_cast<size_t>(n0) * w.K;
        } else if (w.kind == WK_F32) {
            wp = reinterpret_cast<const float*>(w.d_w) + static_cast<size_t>(n0) * w.K;
        } else if (w.kind == WK_FP8) {
            wp = reinterpret_cast<const uint8_t*>(w.d_w) + static_cast<size_t>(n0) * w.K;
            sp = w.d_s ? (reinterpret_cast<const float*>(w.d_s) + n0) : nullptr;
        } else if (w.kind == WK_INT8) {
            wp = reinterpret_cast<const int8_t*>(w.d_w) + static_cast<size_t>(n0) * w.K;
            sp = w.d_s ? (reinterpret_cast<const float*>(w.d_s) + n0) : nullptr;
        } else if (w.kind == WK_AFFINE) {
            const uint32_t gpr = w.K / w.gs;
            wp = reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * w.wpr;
            sp = reinterpret_cast<const uint16_t*>(w.d_s) + static_cast<size_t>(n0) * gpr;
            bp = reinterpret_cast<const uint16_t*>(w.d_b) + static_cast<size_t>(n0) * gpr;
        }
        run_dequant_to_bf16(w.kind, wp, sp, bp, dst, nc, w.K, w.bits, w.gs, w.wpr);
    }
#endif

    /* Fused FLUX.2 single-stream qkv_mlp + split(Q,K,V) + SwiGLU(gate, up -> ff1) */
    void linear_flux2_sng_split_swiglu(
        const DiffLinear& w, const float* d_x,
        float* d_q, float* d_k, float* d_v, float* d_ff1, float* d_sng_proj_fallback,
        uint32_t S_tot, uint32_t D, uint32_t MLP)
    {
        if (can_fp8_tc(w, S_tot) && ((D & 7u) == 0u) && ((MLP & 7u) == 0u)) {
            const uint32_t M_pad = (S_tot + 15u) & ~15u;
            if (run_fp8_raw_into_c(w, d_x, S_tot, M_pad, /*reuse_x=*/false)) {
                const float* sw_ptr = (w.kind == WK_FP8) ? reinterpret_cast<const float*>(w.d_s) : w.d_fp8_sw;
                run_flux2_sng_rescale_split_swiglu_bf16(
                    d_c_bf16, d_sx, sw_ptr, w.d_bias, d_q, d_k, d_v, d_ff1, S_tot, D, MLP);
                return;
            }
        }
        linear(w, d_x, d_sng_proj_fallback, S_tot, /*reuse_x=*/false);
        run_flux2_sng_split_swiglu_f32(d_sng_proj_fallback, d_q, d_k, d_v, d_ff1, S_tot, D, MLP);
    }

    void linear(const DiffLinear& w, const float* d_x, float* d_y, uint32_t M, bool reuse_x = false) {
        if (w.kind == WK_NONE || !w.d_w || !d_x || !d_y || M == 0 || w.N == 0 || w.K == 0) return;
        if (w.kind == WK_MXFP4) {
            if (M >= 4u) {
                const uint32_t K_pad = (w.K + 127u) & ~127u;
                ensure_x_mxfp4(static_cast<size_t>(M) * (K_pad >> 1u), static_cast<size_t>(M) * (K_pad >> 5u));
                if (!(reuse_x && last_x_mxfp4_ptr == d_x && last_x_mxfp4_M == M && last_x_mxfp4_K == w.K)) {
                    run_diff_f32_to_mxfp4(d_x, d_x_fp4, d_x_mxfp4_sc, M, w.K, K_pad);
                    last_x_mxfp4_ptr = d_x;
                    last_x_mxfp4_M = M;
                    last_x_mxfp4_K = w.K;
                }
                run_diff_mxfp4_tc_gemm(d_x_fp4, d_x_mxfp4_sc,
                                       reinterpret_cast<const uint8_t*>(w.d_w),
                                       reinterpret_cast<const uint8_t*>(w.d_s),
                                       w.d_bias, d_y, M, w.N, w.K, K_pad);
                return;
            }
            run_diff_qgemm_direct(w.kind, w.d_w, w.d_s, w.d_b, w.d_bias, d_x, d_y, M, w.N, w.K, w.bits, w.gs, w.wpr);
            return;
        }
        if (can_fp8_tc(w, M)) {
            const uint32_t M_pad = (M + 15u) & ~15u;
            if (run_fp8_raw_into_c(w, d_x, M, M_pad, reuse_x)) {
                const float* sw_ptr = (w.kind == WK_FP8) ? reinterpret_cast<const float*>(w.d_s) : w.d_fp8_sw;
                run_fp8_rescale_bf16_to_f32(d_c_bf16, d_sx, sw_ptr, w.d_bias, d_y, M, w.N);
                return;
            }
        }
#if defined(BE_HAS_CUBLASLT)
        if (M >= 4u && ((w.K & 7u) == 0u) && ((w.N & 3u) == 0u)) {
            const size_t xn = static_cast<size_t>(M) * w.K;
            ensure_x_bf16(xn);
            if (!(reuse_x && last_x_bf16_ptr == d_x && last_x_bf16_M == M && last_x_bf16_K == w.K)) {
                run_f32_to_bf16(d_x, d_x_bf16, xn);
                last_x_bf16_ptr = d_x;
                last_x_bf16_M = M;
                last_x_bf16_K = w.K;
            }
            const float alpha = 1.0f, beta = 0.0f;
            if (w.kind == WK_BF16) {
                const DiffLtPlan* plan = get_plan(0u, M, w.N, w.K, w.N);
                if (plan && cublasLtMatmul(lt, plan->op, &alpha, w.d_w, plan->lA, d_x_bf16, plan->lB, &beta,
                                           d_y, plan->lC, d_y, plan->lC, &plan->algo, lt_ws, lt_ws_bytes, 0) == CUBLAS_STATUS_SUCCESS) {
                    if (w.d_bias) run_add_bias_rows(d_y, w.d_bias, M, w.N);
                    return;
                }
            } else {
                /* L2-tiled BF16 unpack for INT8 / MFLUX-Q8 / F32 / unaligned FP8: <= 8 MiB L2 tile, zero full-matrix DRAM write! */
                const uint32_t align_n = ((w.N & 15u) == 0u) ? 16u : 4u;
                const uint32_t n_tile = choose_l2_tile_n(w.N, w.K, 2u, align_n);
                ensure_w_bf16(static_cast<size_t>(n_tile) * w.K);
                bool ok = true;
                for (uint32_t n0 = 0u; n0 < w.N; n0 += n_tile) {
                    const uint32_t nc = std::min(n_tile, w.N - n0);
                    dequant_row_slice_to_bf16(w, n0, nc, d_w_bf16);
                    const DiffLtPlan* plan = get_plan(0u, M, nc, w.K, w.N);
                    if (!plan || cublasLtMatmul(lt, plan->op, &alpha, d_w_bf16, plan->lA, d_x_bf16, plan->lB, &beta,
                                                d_y + n0, plan->lC, d_y + n0, plan->lC, &plan->algo, lt_ws, lt_ws_bytes, 0) != CUBLAS_STATUS_SUCCESS) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    if (w.d_bias) run_add_bias_rows(d_y, w.d_bias, M, w.N);
                    return;
                }
            }
        }
#endif
        run_diff_qgemm_direct(w.kind, w.d_w, w.d_s, w.d_b, w.d_bias, d_x, d_y, M, w.N, w.K, w.bits, w.gs, w.wpr);
    }
};

/* Unified Quantized DiT Linear entry point across BF16, FP8, MXFP4 (OMMA.SF), MFLUX-Q4/Q8, INT8 & F32. */
static inline void run_diff_linear_quant(
    DiffGpuCtx& ctx, const DiffLinear& w, const float* d_x, float* d_y, uint32_t M, bool reuse_x = false)
{
    ctx.linear(w, d_x, d_y, M, reuse_x);
}

static inline size_t host_dtype_elem_bytes(const std::string& dt) {
    if (dt == "F32" || dt == "U32" || dt == "I32") return 4u;
    if (dt == "BF16" || dt == "F16" || dt == "U16" || dt == "I16") return 2u;
    if (dt == "F8_E4M3" || dt == "I8" || dt == "U8") return 1u;
    return 0u;
}

static bool load_vec_f32_gpu(const SafetensorStore& st, const std::string& name, float** out_d, size_t& tot_bytes, uint32_t* out_n = nullptr) {
    *out_d = nullptr;
    const TensorEntry* te = st.get(name);
    if (!te) return false;
    const size_t esz = host_dtype_elem_bytes(te->dtype);
    if (esz == 0u) return false;
    std::vector<uint8_t> raw;
    if (!st.read_raw(*te, raw)) return false;
    size_t n = 1;
    for (auto d : te->shape) n *= static_cast<size_t>(d);
    if (n == 0u || raw.size() < n * esz) return false;
    std::vector<float> f32(n);
    for (size_t i = 0; i < n; ++i) f32[i] = host_elem_to_f32(raw.data(), te->dtype, i);
    if (cudaMalloc(out_d, n * sizeof(float)) != cudaSuccess || !*out_d) { *out_d = nullptr; return false; }
    cudaMemcpy(*out_d, f32.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    tot_bytes += n * sizeof(float);
    if (out_n) *out_n = static_cast<uint32_t>(n);
    return true;
}

static bool load_vec_f32_gpu_alias(
    const SafetensorStore& st, const std::string& p1, const std::string& p2,
    float** out_d, size_t& tot_bytes, uint32_t* out_n = nullptr)
{
    if (load_vec_f32_gpu(st, p1, out_d, tot_bytes, out_n)) return true;
    return load_vec_f32_gpu(st, p2, out_d, tot_bytes, out_n);
}

static bool load_diff_linear(
    const SafetensorStore& st, const std::string& prefix, uint32_t N, uint32_t K,
    DiffLinear& out, size_t& tot_bytes, const std::string& requant = "none", bool allow_bias = true)
{
    out.free_gpu();
    if (N == 0u || K == 0u) return false;
    out.N = N;
    out.K = K;
    if (allow_bias && st.has(prefix + ".bias")) {
        load_vec_f32_gpu(st, prefix + ".bias", &out.d_bias, tot_bytes);
    }

    /* 1. MFLUX / MLX Affine (.weight U32 + .scales + .biases) */
    if (st.has(prefix + ".scales") && st.has(prefix + ".biases") && st.has(prefix + ".weight")) {
        const TensorEntry* tw = st.get(prefix + ".weight");
        const TensorEntry* ts = st.get(prefix + ".scales");
        const TensorEntry* tb = st.get(prefix + ".biases");
        if (!tw || !ts || !tb || tw->dtype != "U32" || tw->shape.empty() || ts->shape.empty()) { out.free_gpu(); return false; }
        uint32_t wpr = static_cast<uint32_t>(tw->shape.back());
        uint32_t gpr = static_cast<uint32_t>(ts->shape.back());
        if (wpr == 0u || gpr == 0u || (K % gpr) != 0u) { out.free_gpu(); return false; }
        out.kind = WK_AFFINE;
        out.wpr = wpr;
        out.bits = (wpr * 32u) / K;
        out.gs = K / gpr;
        std::vector<uint8_t> rw, rs, rb;
        if (!st.read_raw(*tw, rw) || !st.read_raw(*ts, rs) || !st.read_raw(*tb, rb)) { out.free_gpu(); return false; }
        const size_t need_g = static_cast<size_t>(N) * gpr;
        const size_t s_esz = host_dtype_elem_bytes(ts->dtype);
        const size_t b_esz = host_dtype_elem_bytes(tb->dtype);
        if (rw.size() < static_cast<size_t>(N) * wpr * 4u || s_esz == 0u || b_esz == 0u ||
            rs.size() < need_g * s_esz || rb.size() < need_g * b_esz) {
            out.free_gpu();
            return false;
        }
        std::vector<uint16_t> s_bf16(need_g), b_bf16(need_g);
        for (size_t i = 0; i < s_bf16.size(); ++i) {
            s_bf16[i] = (ts->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rs.data())[i]
                                              : host_f32_to_bf16(host_elem_to_f32(rs.data(), ts->dtype, i));
            b_bf16[i] = (tb->dtype == "BF16") ? reinterpret_cast<const uint16_t*>(rb.data())[i]
                                              : host_f32_to_bf16(host_elem_to_f32(rb.data(), tb->dtype, i));
        }
        std::vector<float> h_sw(N, 1.0f);
        const float qmax_f = static_cast<float>((1u << out.bits) - 1u);
        for (uint32_t r = 0; r < N; ++r) {
            float amax = 0.0f;
            for (uint32_t g = 0; g < gpr; ++g) {
                const float sc_r = host_bf16_to_f32(s_bf16[static_cast<size_t>(r) * gpr + g]);
                const float bi_r = host_bf16_to_f32(b_bf16[static_cast<size_t>(r) * gpr + g]);
                amax = std::max(amax, std::max(std::fabs(bi_r), std::fabs(bi_r + qmax_f * sc_r)));
            }
            h_sw[r] = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
        }
        if (cudaMalloc(&out.d_w, rw.size()) != cudaSuccess ||
            cudaMalloc(&out.d_s, s_bf16.size() * 2) != cudaSuccess ||
            cudaMalloc(&out.d_b, b_bf16.size() * 2) != cudaSuccess ||
            cudaMalloc(&out.d_fp8_sw, h_sw.size() * 4) != cudaSuccess) {
            out.free_gpu();
            return false;
        }
        cudaMemcpy(out.d_w, rw.data(), rw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_s, s_bf16.data(), s_bf16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_b, b_bf16.data(), b_bf16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_fp8_sw, h_sw.data(), h_sw.size() * 4, cudaMemcpyHostToDevice);
        out.bytes = rw.size() + s_bf16.size() * 4 + h_sw.size() * 4;
        tot_bytes += out.bytes;
        return true;
    }

    /* 2. TorchAO _weight_qdata + _weight_scale (F8_E4M3 or I8) */
    if (st.has(prefix + "._weight_qdata") && st.has(prefix + "._weight_scale")) {
        const TensorEntry* tq = st.get(prefix + "._weight_qdata");
        const TensorEntry* ts = st.get(prefix + "._weight_scale");
        std::vector<uint8_t> rq, rs;
        if (!tq || !ts || !st.read_raw(*tq, rq) || !st.read_raw(*ts, rs)) { out.free_gpu(); return false; }
        const size_t s_esz = host_dtype_elem_bytes(ts->dtype);
        if (rq.size() < static_cast<size_t>(N) * K || s_esz == 0u) { out.free_gpu(); return false; }
        size_t sc_cnt = 1;
        for (auto d : ts->shape) sc_cnt *= static_cast<size_t>(d);
        if (sc_cnt == 0u || rs.size() < sc_cnt * s_esz || (sc_cnt != 1u && sc_cnt < N)) { out.free_gpu(); return false; }
        std::vector<float> row_sc(N, 1.0f);
        for (uint32_t r = 0; r < N; ++r) {
            row_sc[r] = host_elem_to_f32(rs.data(), ts->dtype, (sc_cnt == 1) ? 0 : r);
        }
        out.kind = (tq->dtype == "F8_E4M3") ? WK_FP8 : WK_INT8;
        if (cudaMalloc(&out.d_w, rq.size()) != cudaSuccess ||
            cudaMalloc(&out.d_s, N * sizeof(float)) != cudaSuccess) {
            out.free_gpu();
            return false;
        }
        cudaMemcpy(out.d_w, rq.data(), rq.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_s, row_sc.data(), N * sizeof(float), cudaMemcpyHostToDevice);
        out.bytes = rq.size() + N * sizeof(float);
        tot_bytes += out.bytes;
        return true;
    }

    /* 3. Standard .weight (F8_E4M3, I8, BF16, F16, F32) + optional on-load requant (int8, fp8, mflux8, mflux4) */
    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw) { out.free_gpu(); return false; }
    const size_t w_esz = host_dtype_elem_bytes(tw->dtype);
    const size_t tot = static_cast<size_t>(N) * K;
    if (w_esz == 0u) { out.free_gpu(); return false; }
    std::vector<uint8_t> rw;
    if (!st.read_raw(*tw, rw) || rw.size() < tot * w_esz) { out.free_gpu(); return false; }

    if (tw->dtype == "F8_E4M3" && requant == "none") {
        out.kind = WK_FP8;
        std::vector<float> row_sc(N, 1.0f);
        if (const TensorEntry* ts = st.get(prefix + ".scale_weight")) {
            std::vector<uint8_t> rs;
            const size_t s_esz = host_dtype_elem_bytes(ts->dtype);
            if (s_esz > 0u && st.read_raw(*ts, rs)) {
                size_t cnt = 1;
                for (auto d : ts->shape) cnt *= static_cast<size_t>(d);
                if (cnt > 0u && rs.size() >= cnt * s_esz && (cnt == 1u || cnt >= N)) {
                    for (uint32_t r = 0; r < N; ++r) row_sc[r] = host_elem_to_f32(rs.data(), ts->dtype, (cnt == 1) ? 0 : r);
                }
            }
        }
        if (cudaMalloc(&out.d_w, rw.size()) != cudaSuccess ||
            cudaMalloc(&out.d_s, N * sizeof(float)) != cudaSuccess) {
            out.free_gpu();
            return false;
        }
        cudaMemcpy(out.d_w, rw.data(), rw.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(out.d_s, row_sc.data(), N * sizeof(float), cudaMemcpyHostToDevice);
        out.bytes = rw.size() + N * sizeof(float);
        tot_bytes += out.bytes;
        return true;
    }

    if (requant != "none" && K >= 64u && (K % 64u) == 0u) {
        std::vector<float> wf(tot);
        for (size_t i = 0; i < tot; ++i) wf[i] = host_elem_to_f32(rw.data(), tw->dtype, i);
        if (requant == "int8") {
            std::vector<int8_t> qi(tot);
            std::vector<float> sc(N);
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = wf.data() + static_cast<size_t>(r) * K;
                float amax = 0.0f;
                for (uint32_t c = 0; c < K; ++c) amax = std::max(amax, std::fabs(row[c]));
                float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
                float inv = 1.0f / s;
                sc[r] = s;
                int8_t* dst = qi.data() + static_cast<size_t>(r) * K;
                for (uint32_t c = 0; c < K; ++c) {
                    int q = static_cast<int>(std::lround(row[c] * inv));
                    dst[c] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
                }
            }
            out.kind = WK_INT8;
            if (cudaMalloc(&out.d_w, qi.size()) != cudaSuccess ||
                cudaMalloc(&out.d_s, sc.size() * 4) != cudaSuccess) {
                out.free_gpu();
                return false;
            }
            cudaMemcpy(out.d_w, qi.data(), qi.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(out.d_s, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
            out.bytes = qi.size() + sc.size() * 4;
            tot_bytes += out.bytes;
            return true;
        }
        if (requant == "fp8") {
            std::vector<uint8_t> qf(tot);
            std::vector<float> sc(N);
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = wf.data() + static_cast<size_t>(r) * K;
                float amax = 0.0f;
                for (uint32_t c = 0; c < K; ++c) amax = std::max(amax, std::fabs(row[c]));
                float s = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
                float inv = 1.0f / s;
                sc[r] = s;
                uint8_t* dst = qf.data() + static_cast<size_t>(r) * K;
                for (uint32_t c = 0; c < K; ++c) dst[c] = host_f32_to_fp8_e4m3(row[c] * inv);
            }
            out.kind = WK_FP8;
            if (cudaMalloc(&out.d_w, qf.size()) != cudaSuccess ||
                cudaMalloc(&out.d_s, sc.size() * 4) != cudaSuccess) {
                out.free_gpu();
                return false;
            }
            cudaMemcpy(out.d_w, qf.data(), qf.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(out.d_s, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice);
            out.bytes = qf.size() + sc.size() * 4;
            tot_bytes += out.bytes;
            return true;
        }
        if (requant == "mxfp4") {
            std::vector<uint8_t> qpk, qsc;
            host_quant_f32_to_mxfp4_matrix(wf.data(), N, K, qpk, qsc);
            out.kind = WK_MXFP4;
            out.bits = 4u;
            out.gs = 32u;
            if (cudaMalloc(&out.d_w, qpk.size()) != cudaSuccess ||
                cudaMalloc(&out.d_s, qsc.size()) != cudaSuccess) {
                out.free_gpu();
                return false;
            }
            cudaMemcpy(out.d_w, qpk.data(), qpk.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(out.d_s, qsc.data(), qsc.size(), cudaMemcpyHostToDevice);
            out.bytes = qpk.size() + qsc.size();
            tot_bytes += out.bytes;
            return true;
        }
        if (requant == "mflux4" || requant == "mflux8") {
            uint32_t bits = (requant == "mflux4") ? 4u : 8u;
            uint32_t gs = 64u, gpr = K / gs, wpr = (K * bits) / 32u;
            float qmax = static_cast<float>((1u << bits) - 1u);
            std::vector<uint32_t> qw(static_cast<size_t>(N) * wpr, 0u);
            std::vector<uint16_t> qs(static_cast<size_t>(N) * gpr), qb(static_cast<size_t>(N) * gpr);
            for (uint32_t r = 0; r < N; ++r) {
                const float* row = wf.data() + static_cast<size_t>(r) * K;
                uint32_t* drow = qw.data() + static_cast<size_t>(r) * wpr;
                for (uint32_t g = 0; g < gpr; ++g) {
                    float vmin = row[g * gs], vmax = vmin;
                    for (uint32_t j = 1; j < gs; ++j) {
                        float v = row[g * gs + j];
                        vmin = std::min(vmin, v);
                        vmax = std::max(vmax, v);
                    }
                    float sc = (vmax > vmin) ? ((vmax - vmin) / qmax) : 0.0f;
                    uint16_t sc_bf = host_f32_to_bf16(sc), bi_bf = host_f32_to_bf16(vmin);
                    float sc_r = host_bf16_to_f32(sc_bf), bi_r = host_bf16_to_f32(bi_bf);
                    qs[static_cast<size_t>(r) * gpr + g] = sc_bf;
                    qb[static_cast<size_t>(r) * gpr + g] = bi_bf;
                    for (uint32_t j = 0; j < gs; ++j) {
                        uint32_t c = g * gs + j;
                        uint32_t q = (sc_r > 0.0f)
                            ? static_cast<uint32_t>(std::max(0, std::min(static_cast<int>(qmax), static_cast<int>(std::lround((row[c] - bi_r) / sc_r)))))
                            : 0u;
                        uint32_t bit = c * bits;
                        drow[bit >> 5u] |= (q << (bit & 31u));
                    }
                }
            }
            std::vector<float> h_sw(N, 1.0f);
            for (uint32_t r = 0; r < N; ++r) {
                float amax = 0.0f;
                for (uint32_t g = 0; g < gpr; ++g) {
                    const float sc_r = host_bf16_to_f32(qs[static_cast<size_t>(r) * gpr + g]);
                    const float bi_r = host_bf16_to_f32(qb[static_cast<size_t>(r) * gpr + g]);
                    amax = std::max(amax, std::max(std::fabs(bi_r), std::fabs(bi_r + qmax * sc_r)));
                }
                h_sw[r] = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
            }
            out.kind = WK_AFFINE;
            out.bits = bits;
            out.gs = gs;
            out.wpr = wpr;
            if (cudaMalloc(&out.d_w, qw.size() * 4) != cudaSuccess ||
                cudaMalloc(&out.d_s, qs.size() * 2) != cudaSuccess ||
                cudaMalloc(&out.d_b, qb.size() * 2) != cudaSuccess ||
                cudaMalloc(&out.d_fp8_sw, h_sw.size() * 4) != cudaSuccess) {
                out.free_gpu();
                return false;
            }
            cudaMemcpy(out.d_w, qw.data(), qw.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(out.d_s, qs.data(), qs.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(out.d_b, qb.data(), qb.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(out.d_fp8_sw, h_sw.data(), h_sw.size() * 4, cudaMemcpyHostToDevice);
            out.bytes = qw.size() * 4 + qs.size() * 4 + h_sw.size() * 4;
            tot_bytes += out.bytes;
            return true;
        }
    }

    if (tw->dtype == "BF16") {
        out.kind = WK_BF16;
        if (cudaMalloc(&out.d_w, rw.size()) != cudaSuccess) { out.free_gpu(); return false; }
        cudaMemcpy(out.d_w, rw.data(), rw.size(), cudaMemcpyHostToDevice);
        out.bytes = rw.size();
        tot_bytes += out.bytes;
        return true;
    }
    if (tw->dtype == "F32") {
        out.kind = WK_F32;
        if (cudaMalloc(&out.d_w, rw.size()) != cudaSuccess) { out.free_gpu(); return false; }
        cudaMemcpy(out.d_w, rw.data(), rw.size(), cudaMemcpyHostToDevice);
        out.bytes = rw.size();
        tot_bytes += out.bytes;
        return true;
    }
    /* F16 or F8_E4M3 with requant=="none" fallback -> BF16 */
    std::vector<uint16_t> bf(tot);
    for (size_t i = 0; i < tot; ++i) bf[i] = host_f32_to_bf16(host_elem_to_f32(rw.data(), tw->dtype, i));
    out.kind = WK_BF16;
    if (cudaMalloc(&out.d_w, bf.size() * 2) != cudaSuccess) { out.free_gpu(); return false; }
    cudaMemcpy(out.d_w, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice);
    out.bytes = bf.size() * 2;
    tot_bytes += out.bytes;
    return true;
}

static bool load_diff_linear_alias(
    const SafetensorStore& st, const std::string& p1, const std::string& p2,
    uint32_t N, uint32_t K, DiffLinear& out, size_t& tot_bytes, const std::string& requant = "none")
{
    if (load_diff_linear(st, p1, N, K, out, tot_bytes, requant)) return true;
    return load_diff_linear(st, p2, N, K, out, tot_bytes, requant);
}

/* ============================================================================
 * 5. Conv2d (Auto OHWI / OIHW) & CausalConv3d (OITWH) via Chunked im2col + GEMM
 * ============================================================================ */
struct DiffConv2d {
    uint32_t C_in = 0, C_out = 0, kH = 1, kW = 1;
    DiffLinear lin; /* [C_out, C_in * kH * kW] in canonical OIHW order */
};

static bool load_conv2d(const SafetensorStore& st, const std::string& prefix, DiffConv2d& out, size_t& tot_bytes) {
    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw || tw->shape.size() != 4) return false;
    std::vector<uint8_t> rw;
    if (!st.read_raw(*tw, rw)) return false;
    out.C_out = static_cast<uint32_t>(tw->shape[0]);
    /* Detect mflux OHWI [C_out, kH, kW, C_in] vs Diffusers/Wan OIHW [C_out, C_in, kH, kW] */
    bool is_ohwi = (tw->shape[1] == tw->shape[2]) && (tw->shape[1] == 1 || tw->shape[1] == 3) &&
                   !(tw->shape[2] == tw->shape[3] && (tw->shape[2] == 1 || tw->shape[2] == 3) && tw->shape[1] > 3);
    if (tw->shape[1] == 3 && tw->shape[2] == 3 && tw->shape[3] == 3) {
        /* [C_out, 3, 3, 3] is shape-ambiguous between OIHW and OHWI: default to canonical OIHW
         * unless decoder.conv_in.weight in the same store proves OHWI [C_out, 3, 3, C_in>3]! */
        is_ohwi = false;
        if (const TensorEntry* td = st.get("decoder.conv_in.weight")) {
            is_ohwi = (td->shape.size() == 4 && td->shape[1] == 3 && td->shape[2] == 3 && td->shape[3] > 3);
        }
    }
    if (is_ohwi) {
        out.kH = static_cast<uint32_t>(tw->shape[1]);
        out.kW = static_cast<uint32_t>(tw->shape[2]);
        out.C_in = static_cast<uint32_t>(tw->shape[3]);
    } else {
        out.C_in = static_cast<uint32_t>(tw->shape[1]);
        out.kH = static_cast<uint32_t>(tw->shape[2]);
        out.kW = static_cast<uint32_t>(tw->shape[3]);
    }
    uint32_t K_orig = out.C_in * out.kH * out.kW;
    uint32_t K_pad = (K_orig + 7u) & ~7u;
    uint32_t N_pad = (out.C_out + 3u) & ~3u;
    std::vector<uint16_t> bf(static_cast<size_t>(N_pad) * K_pad, 0u);
    for (uint32_t co = 0; co < out.C_out; ++co) {
        for (uint32_t ci = 0; ci < out.C_in; ++ci) {
            for (uint32_t kh = 0; kh < out.kH; ++kh) {
                for (uint32_t kw = 0; kw < out.kW; ++kw) {
                    size_t src_i = is_ohwi
                        ? (((static_cast<size_t>(co) * out.kH + kh) * out.kW + kw) * out.C_in + ci)
                        : (((static_cast<size_t>(co) * out.C_in + ci) * out.kH + kh) * out.kW + kw);
                    size_t k_idx = (static_cast<size_t>(ci) * out.kH + kh) * out.kW + kw;
                    bf[static_cast<size_t>(co) * K_pad + k_idx] = host_f32_to_bf16(host_elem_to_f32(rw.data(), tw->dtype, src_i));
                }
            }
        }
    }
    out.lin.free_gpu();
    out.lin.kind = WK_BF16;
    out.lin.N = N_pad;
    out.lin.K = K_pad;
    cudaMalloc(&out.lin.d_w, bf.size() * 2);
    cudaMemcpy(out.lin.d_w, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice);
    tot_bytes += bf.size() * 2;
    if (st.has(prefix + ".bias")) {
        if (N_pad == out.C_out) {
            load_vec_f32_gpu(st, prefix + ".bias", &out.lin.d_bias, tot_bytes);
        } else {
            const TensorEntry* tb = st.get(prefix + ".bias");
            std::vector<uint8_t> rb;
            if (tb && st.read_raw(*tb, rb)) {
                std::vector<float> hb(N_pad, 0.0f);
                for (uint32_t co = 0; co < out.C_out; ++co) hb[co] = host_elem_to_f32(rb.data(), tb->dtype, co);
                cudaMalloc(&out.lin.d_bias, N_pad * sizeof(float));
                cudaMemcpy(out.lin.d_bias, hb.data(), N_pad * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += N_pad * sizeof(float);
            }
        }
    }
    return true;
}

static void run_conv2d(
    DiffGpuCtx& ctx, const DiffConv2d& cv, const float* d_in, float* d_out,
    uint32_t H, uint32_t W, int32_t pad_t, int32_t pad_b, int32_t pad_l, int32_t pad_r, uint32_t stride)
{
    uint32_t out_H = static_cast<uint32_t>((static_cast<int32_t>(H) + pad_t + pad_b - static_cast<int32_t>(cv.kH)) / static_cast<int32_t>(stride) + 1);
    uint32_t out_W = static_cast<uint32_t>((static_cast<int32_t>(W) + pad_l + pad_r - static_cast<int32_t>(cv.kW)) / static_cast<int32_t>(stride) + 1);
    uint32_t M_tot = out_H * out_W;
    uint32_t K_pad = cv.lin.K;
    const uint32_t TILE_M = 8192u;
    ctx.ensure_conv_tile(static_cast<size_t>(std::min(M_tot, TILE_M)) * cv.lin.N);
    if (M_tot >= 4u && ((K_pad & 7u) == 0u) && ((cv.lin.N & 3u) == 0u)) {
        ctx.ensure_x_bf16(static_cast<size_t>(std::min(M_tot, TILE_M)) * K_pad);
        ctx.invalidate_x_cache();
        for (uint32_t m0 = 0; m0 < M_tot; m0 += TILE_M) {
            uint32_t mc = std::min(TILE_M, M_tot - m0);
            if (mc >= 4u) {
                run_im2col_2d_chunk_bf16(d_in, ctx.d_x_bf16, cv.C_in, H, W, cv.kH, cv.kW, pad_t, pad_l, stride, out_W, K_pad, m0, mc);
                ctx.linear_bf16_input(cv.lin, ctx.d_x_bf16, ctx.d_conv_tile, mc);
            } else {
                ctx.ensure_im2col(static_cast<size_t>(mc) * K_pad);
                run_im2col_2d_chunk(d_in, ctx.d_im2col, cv.C_in, H, W, cv.kH, cv.kW, pad_t, pad_l, stride, out_W, K_pad, m0, mc);
                ctx.linear(cv.lin, ctx.d_im2col, ctx.d_conv_tile, mc);
            }
            run_scatter_mc_to_cm(ctx.d_conv_tile, d_out, cv.C_out, cv.lin.N, M_tot, m0, mc);
        }
    } else {
        ctx.ensure_im2col(static_cast<size_t>(std::min(M_tot, TILE_M)) * K_pad);
        for (uint32_t m0 = 0; m0 < M_tot; m0 += TILE_M) {
            uint32_t mc = std::min(TILE_M, M_tot - m0);
            run_im2col_2d_chunk(d_in, ctx.d_im2col, cv.C_in, H, W, cv.kH, cv.kW, pad_t, pad_l, stride, out_W, K_pad, m0, mc);
            ctx.linear(cv.lin, ctx.d_im2col, ctx.d_conv_tile, mc);
            run_scatter_mc_to_cm(ctx.d_conv_tile, d_out, cv.C_out, cv.lin.N, M_tot, m0, mc);
        }
    }
}

struct DiffConv3d {
    uint32_t C_in = 0, C_out = 0, kT = 1, kH = 1, kW = 1;
    DiffLinear lin; /* [N_pad, K_pad] in BF16 OITWH order for TC execution */
};

struct CausalConv3dCache {
    float* d_buf = nullptr;
    uint32_t C = 0, cap = 0, H = 0, W = 0, valid = 0;
    size_t bytes = 0;

    bool alloc(uint32_t c_in, uint32_t kT, uint32_t h, uint32_t w) {
        free_gpu();
        if (kT <= 1u || c_in == 0u || h == 0u || w == 0u) return true;
        C = c_in;
        cap = kT - 1u;
        H = h;
        W = w;
        valid = 0u;
        bytes = static_cast<size_t>(C) * cap * H * W * sizeof(float);
        if (cudaMalloc(&d_buf, bytes) != cudaSuccess) {
            d_buf = nullptr;
            bytes = 0;
            return false;
        }
        return true;
    }
    void reset() { valid = 0u; }
    void free_gpu() {
        if (d_buf) cudaFree(d_buf);
        d_buf = nullptr;
        C = cap = H = W = valid = 0u;
        bytes = 0;
    }
    ~CausalConv3dCache() { free_gpu(); }
};

static bool load_conv3d(const SafetensorStore& st, const std::string& prefix, DiffConv3d& out, size_t& tot_bytes) {
    const TensorEntry* tw = st.get(prefix + ".weight");
    if (!tw || tw->shape.size() != 5) return false;
    out.C_out = static_cast<uint32_t>(tw->shape[0]);
    out.C_in  = static_cast<uint32_t>(tw->shape[1]);
    out.kT    = static_cast<uint32_t>(tw->shape[2]);
    out.kH    = static_cast<uint32_t>(tw->shape[3]);
    out.kW    = static_cast<uint32_t>(tw->shape[4]);
    const uint32_t K_orig = out.C_in * out.kT * out.kH * out.kW;
    const uint32_t K_pad  = (K_orig + 7u) & ~7u;
    const uint32_t N_pad  = (out.C_out + 3u) & ~3u;
    std::vector<uint8_t> rw;
    const size_t w_esz = host_dtype_elem_bytes(tw->dtype);
    if (w_esz == 0u || !st.read_raw(*tw, rw) || rw.size() < static_cast<size_t>(out.C_out) * K_orig * w_esz) return false;

    std::vector<uint16_t> bf(static_cast<size_t>(N_pad) * K_pad, 0u);
    for (uint32_t co = 0u; co < out.C_out; ++co) {
        for (uint32_t k = 0u; k < K_orig; ++k) {
            bf[static_cast<size_t>(co) * K_pad + k] =
                host_f32_to_bf16(host_elem_to_f32(rw.data(), tw->dtype, static_cast<size_t>(co) * K_orig + k));
        }
    }
    out.lin.free_gpu();
    out.lin.kind = WK_BF16;
    out.lin.N = N_pad;
    out.lin.K = K_pad;
    if (cudaMalloc(&out.lin.d_w, bf.size() * 2u) != cudaSuccess) { out.lin.free_gpu(); return false; }
    cudaMemcpy(out.lin.d_w, bf.data(), bf.size() * 2u, cudaMemcpyHostToDevice);
    out.lin.bytes = bf.size() * 2u;
    tot_bytes += out.lin.bytes;
    if (st.has(prefix + ".bias")) {
        if (N_pad == out.C_out) {
            load_vec_f32_gpu(st, prefix + ".bias", &out.lin.d_bias, tot_bytes);
        } else {
            const TensorEntry* tb = st.get(prefix + ".bias");
            std::vector<uint8_t> rb;
            if (tb && st.read_raw(*tb, rb)) {
                std::vector<float> hb(N_pad, 0.0f);
                for (uint32_t co = 0u; co < out.C_out; ++co) hb[co] = host_elem_to_f32(rb.data(), tb->dtype, co);
                cudaMalloc(&out.lin.d_bias, N_pad * sizeof(float));
                cudaMemcpy(out.lin.d_bias, hb.data(), N_pad * sizeof(float), cudaMemcpyHostToDevice);
                tot_bytes += N_pad * sizeof(float);
            }
        }
    }
    return true;
}

/* Causal 3D Conv with optional 2-frame causal ring cache + direct BF16 TC im2col (0 FP32 bounce!) */
static void run_causal_conv3d_cached(
    DiffGpuCtx& ctx, const DiffConv3d& cv, const float* d_in, float* d_out,
    uint32_t T_chunk, uint32_t H, uint32_t W, int32_t pad_h, int32_t pad_w,
    uint32_t t_min, CausalConv3dCache* cache)
{
    if (T_chunk <= t_min) return;
    const uint32_t T_out = T_chunk - t_min;
    const uint32_t M_tot = T_out * H * W;
    const uint32_t K_pad = cv.lin.K;
    const uint32_t TILE_M = 2048u;
    const float* c_ptr = (cache && cache->cap > 0u) ? cache->d_buf : nullptr;
    const uint32_t c_cap = cache ? cache->cap : 0u;
    const uint32_t c_val = cache ? cache->valid : 0u;

    const uint32_t HW = H * W;
    const bool frame_align = (T_out > 1u && (HW % TILE_M) != 0u && HW >= 64u);
    auto run_slice = [&](uint32_t m0, uint32_t mc, bool use_bf16_path) {
        if (use_bf16_path && mc >= 4u) {
            run_diff_conv3d_causal_tile_bf16(
                d_in, c_ptr, ctx.d_x_bf16, cv.C_in, T_chunk, H, W,
                cv.kT, cv.kH, cv.kW, pad_h, pad_w, t_min, c_cap, c_val, K_pad, m0, mc);
            ctx.linear_bf16_input(cv.lin, ctx.d_x_bf16, ctx.d_conv_tile, mc);
        } else {
            ctx.ensure_im2col(static_cast<size_t>(mc) * K_pad);
            run_diff_conv3d_causal_tile_f32(
                d_in, c_ptr, ctx.d_im2col, cv.C_in, T_chunk, H, W,
                cv.kT, cv.kH, cv.kW, pad_h, pad_w, t_min, c_cap, c_val, K_pad, m0, mc);
            ctx.linear(cv.lin, ctx.d_im2col, ctx.d_conv_tile, mc);
        }
        run_scatter_mc_to_cm(ctx.d_conv_tile, d_out, cv.C_out, cv.lin.N, M_tot, m0, mc);
    };

    const bool use_bf16 = (M_tot >= 4u && ((K_pad & 7u) == 0u) && ((cv.lin.N & 3u) == 0u));
    ctx.ensure_conv_tile(static_cast<size_t>(std::min(M_tot, TILE_M)) * cv.lin.N);
    if (use_bf16) {
        ctx.ensure_x_bf16(static_cast<size_t>(std::min(M_tot, TILE_M)) * K_pad);
        ctx.invalidate_x_cache();
    } else {
        ctx.ensure_im2col(static_cast<size_t>(std::min(M_tot, TILE_M)) * K_pad);
    }

    if (frame_align) {
        /* Frame-aligned TILE_M slicing guarantees identical cuBLASLt M-chunks across T_chunk=1..N (bit-exact temporal parity on odd HW!) */
        for (uint32_t ft = 0u; ft < T_out; ++ft) {
            for (uint32_t s0 = 0u; s0 < HW; s0 += TILE_M) {
                const uint32_t mc = std::min(TILE_M, HW - s0);
                run_slice(ft * HW + s0, mc, use_bf16);
            }
        }
    } else {
        for (uint32_t m0 = 0u; m0 < M_tot; m0 += TILE_M) {
            const uint32_t mc = std::min(TILE_M, M_tot - m0);
            run_slice(m0, mc, use_bf16);
        }
    }

    if (cache && cache->cap > 0u && cache->d_buf) {
        run_diff_causal3d_cache_update(d_in, cache->d_buf, cv.C_in, T_chunk, H * W, t_min, cache->cap, cache->valid);
        cache->valid = std::min(cache->cap, cache->valid + T_out);
    }
}

static void run_causal_conv3d(
    DiffGpuCtx& ctx, const DiffConv3d& cv, const float* d_in, float* d_out,
    uint32_t T, uint32_t H, uint32_t W, int32_t pad_h, int32_t pad_w, uint32_t t_min = 0u)
{
    run_causal_conv3d_cached(ctx, cv, d_in, d_out, T, H, W, pad_h, pad_w, t_min, nullptr);
}

/* ============================================================================
 * 6. Multi-Axis Complex RoPE & FLUX.2 Schedule Helpers
 * ============================================================================ */
static void host_build_nd_rope(
    const std::vector<std::vector<float>>& coords, /* [S][n_axes] */
    const std::vector<uint32_t>& axes_dim,
    double theta,
    std::vector<float>& cos_out,
    std::vector<float>& sin_out)
{
    uint32_t S = static_cast<uint32_t>(coords.size());
    uint32_t tot_pairs = 0;
    for (auto d : axes_dim) tot_pairs += (d >> 1u);
    cos_out.resize(static_cast<size_t>(S) * tot_pairs);
    sin_out.resize(static_cast<size_t>(S) * tot_pairs);
    for (uint32_t s = 0; s < S; ++s) {
        uint32_t off = 0;
        for (size_t a = 0; a < axes_dim.size(); ++a) {
            uint32_t da = axes_dim[a], pairs = da >> 1u;
            double pos = static_cast<double>(coords[s][a]);
            for (uint32_t p = 0; p < pairs; ++p) {
                double freq = 1.0 / std::pow(theta, static_cast<double>(2u * p) / static_cast<double>(da));
                double ang = pos * freq;
                cos_out[static_cast<size_t>(s) * tot_pairs + off + p] = static_cast<float>(std::cos(ang));
                sin_out[static_cast<size_t>(s) * tot_pairs + off + p] = static_cast<float>(std::sin(ang));
            }
            off += pairs;
        }
    }
}

static float compute_flux2_empirical_mu(uint32_t image_seq_len, uint32_t num_steps) {
    const double a1 = 8.73809524e-05, b1 = 1.89833333;
    const double a2 = 0.00016927,     b2 = 0.45666666;
    if (image_seq_len > 4300u) return static_cast<float>(a2 * image_seq_len + b2);
    double m_200 = a2 * image_seq_len + b2;
    double m_10  = a1 * image_seq_len + b1;
    double a = (m_200 - m_10) / 190.0;
    double b = m_200 - 200.0 * a;
    return static_cast<float>(a * num_steps + b);
}

/* ============================================================================
 * 7. Pipeline 1: FLUX.2-Klein-4B (Qwen3 Text Encoder + MMDiT + AutoencoderKLFlux2)
 * ============================================================================ */
static bool run_qwen3_flux2_text_encoder(
    DiffGpuCtx& ctx, const std::string& te_path, const std::vector<int32_t>& valid_ids,
    uint32_t L_txt, int32_t pad_id, float* d_prompt_embeds_7680, double& te_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    if (te_path.empty()) {
        /* Deterministic structured prompt embedding fallback if --text-encoder omitted */
        DetRng crng(2026ULL + (valid_ids.empty() ? 0ULL : static_cast<uint64_t>(valid_ids[0])));
        std::vector<float> h(static_cast<size_t>(L_txt) * 7680u);
        crng.fill_randn(h.data(), h.size());
        for (auto& v : h) v *= 0.15f;
        cudaMemcpy(d_prompt_embeds_7680, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        te_ms = 0.1;
        return true;
    }
    SafetensorStore st;
    if (!st.index_path(te_path)) return false;
    std::string mp = st.has("model.embed_tokens.weight") ? "model." : "";
    const uint32_t V = 151936, H = 2560, I = 9728, QH = 32, KVH = 8, HD = 128;
    size_t te_bytes = 0;

    DiffLinear emb;
    if (!load_diff_linear(st, mp + "embed_tokens", V, H, emb, te_bytes, "none", false)) return false;

    std::vector<int32_t> padded(L_txt, pad_id);
    uint32_t n_val = std::min<uint32_t>(L_txt, static_cast<uint32_t>(valid_ids.size()));
    for (uint32_t i = 0; i < n_val; ++i) padded[i] = valid_ids[i];

    int32_t* d_ids = nullptr;
    float *d_x = nullptr, *d_n = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_att = nullptr, *d_o = nullptr, *d_g = nullptr, *d_u = nullptr;
    cudaMalloc(&d_ids, L_txt * sizeof(int32_t));
    cudaMemcpy(d_ids, padded.data(), L_txt * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMalloc(&d_x,   static_cast<size_t>(L_txt) * H * 4);
    cudaMalloc(&d_n,   static_cast<size_t>(L_txt) * H * 4);
    cudaMalloc(&d_q,   static_cast<size_t>(L_txt) * QH * HD * 4);
    cudaMalloc(&d_k,   static_cast<size_t>(L_txt) * KVH * HD * 4);
    cudaMalloc(&d_v,   static_cast<size_t>(L_txt) * KVH * HD * 4);
    cudaMalloc(&d_att, static_cast<size_t>(L_txt) * QH * HD * 4);
    cudaMalloc(&d_o,   static_cast<size_t>(L_txt) * H * 4);
    cudaMalloc(&d_g,   static_cast<size_t>(L_txt) * I * 4);
    cudaMalloc(&d_u,   static_cast<size_t>(L_txt) * I * 4);

    run_embed_lookup(emb.kind, emb.d_w, emb.d_s, emb.d_b, d_ids, d_x, L_txt, H, emb.bits, emb.gs, emb.wpr);
    emb.free_gpu();

    /* Stream layers 0..26 (1-indexed hidden_states[9], [18], [27] -> after layer 8, 17, 26) */
    for (uint32_t li = 0; li < 27u; ++li) {
        std::string lp = mp + "layers." + std::to_string(li);
        float *in_nw = nullptr, *post_nw = nullptr, *q_nw = nullptr, *k_nw = nullptr;
        load_vec_f32_gpu(st, lp + ".input_layernorm.weight", &in_nw, te_bytes);
        load_vec_f32_gpu(st, lp + ".post_attention_layernorm.weight", &post_nw, te_bytes);
        load_vec_f32_gpu(st, lp + ".self_attn.q_norm.weight", &q_nw, te_bytes);
        load_vec_f32_gpu(st, lp + ".self_attn.k_norm.weight", &k_nw, te_bytes);
        DiffLinear q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj;
        load_diff_linear(st, lp + ".self_attn.q_proj", QH * HD, H, q_proj, te_bytes);
        load_diff_linear(st, lp + ".self_attn.k_proj", KVH * HD, H, k_proj, te_bytes);
        load_diff_linear(st, lp + ".self_attn.v_proj", KVH * HD, H, v_proj, te_bytes);
        load_diff_linear(st, lp + ".self_attn.o_proj", H, QH * HD, o_proj, te_bytes);
        load_diff_linear(st, lp + ".mlp.gate_proj", I, H, gate_proj, te_bytes);
        load_diff_linear(st, lp + ".mlp.up_proj",   I, H, up_proj, te_bytes);
        load_diff_linear(st, lp + ".mlp.down_proj", H, I, down_proj, te_bytes);

        run_rmsnorm_rows(d_x, in_nw, d_n, L_txt, H, 1e-6f);
        ctx.linear(q_proj, d_n, d_q, L_txt);
        ctx.linear(k_proj, d_n, d_k, L_txt);
        ctx.linear(v_proj, d_n, d_v, L_txt);
        run_head_rmsnorm(d_q, q_nw, L_txt, QH, HD, 1e-6f);
        run_head_rmsnorm(d_k, k_nw, L_txt, KVH, HD, 1e-6f);
        run_qwen3_rope(d_q, L_txt, n_val, QH, HD, 1000000.0f);
        run_qwen3_rope(d_k, L_txt, n_val, KVH, HD, 1000000.0f);
        run_sdpa_general(d_q, d_k, d_v, d_att, L_txt, L_txt, n_val, QH, KVH, HD, 1.0f / std::sqrt(128.0f), 1u);
        ctx.linear(o_proj, d_att, d_o, L_txt);
        run_residual_gated(d_x, d_o, nullptr, L_txt, H);

        run_rmsnorm_rows(d_x, post_nw, d_n, L_txt, H, 1e-6f);
        ctx.linear(gate_proj, d_n, d_g, L_txt);
        ctx.linear(up_proj,   d_n, d_u, L_txt);
        run_elem_act_pair(d_g, d_u, d_g, static_cast<size_t>(L_txt) * I, 0u);
        ctx.linear(down_proj, d_g, d_o, L_txt);
        run_residual_gated(d_x, d_o, nullptr, L_txt, H);

        if (li == 8u || li == 17u || li == 26u) {
            uint32_t slot = (li == 8u) ? 0u : ((li == 17u) ? 1u : 2u);
            /* Copy [L_txt, 2560] into d_prompt_embeds_7680[:, slot*2560 : (slot+1)*2560] */
            std::vector<float> h_tap(static_cast<size_t>(L_txt) * H);
            cudaMemcpy(h_tap.data(), d_x, h_tap.size() * 4, cudaMemcpyDeviceToHost);
            for (uint32_t m = 0; m < L_txt; ++m) {
                cudaMemcpy(d_prompt_embeds_7680 + static_cast<size_t>(m) * (3u * H) + slot * H,
                           h_tap.data() + static_cast<size_t>(m) * H, H * 4, cudaMemcpyHostToDevice);
            }
        }

        cudaFree(in_nw); cudaFree(post_nw); cudaFree(q_nw); cudaFree(k_nw);
        q_proj.free_gpu(); k_proj.free_gpu(); v_proj.free_gpu(); o_proj.free_gpu();
        gate_proj.free_gpu(); up_proj.free_gpu(); down_proj.free_gpu();
    }

    cudaFree(d_ids); cudaFree(d_x); cudaFree(d_n); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_att); cudaFree(d_o); cudaFree(d_g); cudaFree(d_u);
    cudaDeviceSynchronize();
    te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

struct Flux2ResBlock {
    uint32_t c_in = 0, c_out = 0;
    float *n1_w = nullptr, *n1_b = nullptr, *n2_w = nullptr, *n2_b = nullptr;
    DiffConv2d c1, c2, sc;
    bool has_sc = false;

    void free_gpu() {
        c1.lin.free_gpu();
        c2.lin.free_gpu();
        sc.lin.free_gpu();
        if (n1_w) cudaFree(n1_w);
        if (n1_b) cudaFree(n1_b);
        if (n2_w) cudaFree(n2_w);
        if (n2_b) cudaFree(n2_b);
        n1_w = n1_b = n2_w = n2_b = nullptr;
        has_sc = false;
    }
};

static bool load_flux2_resblock(const SafetensorStore& st, const std::string& p, Flux2ResBlock& rb, size_t& tb) {
    rb.free_gpu();
    if (!load_conv2d(st, p + ".conv1", rb.c1, tb) || !load_conv2d(st, p + ".conv2", rb.c2, tb)) return false;
    rb.c_in = rb.c1.C_in;
    rb.c_out = rb.c2.C_out;
    load_vec_f32_gpu(st, p + ".norm1.weight", &rb.n1_w, tb);
    load_vec_f32_gpu(st, p + ".norm1.bias",   &rb.n1_b, tb);
    load_vec_f32_gpu(st, p + ".norm2.weight", &rb.n2_w, tb);
    load_vec_f32_gpu(st, p + ".norm2.bias",   &rb.n2_b, tb);
    if (st.has(p + ".conv_shortcut.weight")) {
        rb.has_sc = load_conv2d(st, p + ".conv_shortcut", rb.sc, tb);
    }
    return true;
}

struct Flux2GnSyncCtx {
    int mode = 0; /* 0 = local GN, 1 = collect Voronoi stats + (locked/ext or local) GN, 2 = apply precomputed global GN */
    uint32_t layer_idx = 0;
    uint32_t stop_layer = 32u;
    bool use_ext_unlocked = false;
    bool stopped = false;
    const uint8_t* locked = nullptr;
    uint32_t y0 = 0, y1 = 0, x0 = 0, x1 = 0;
    float* d_sum = nullptr;
    float* d_sq  = nullptr;
    const float* d_mean = nullptr;
    const float* d_inv  = nullptr;
    uint64_t* layer_elems = nullptr;
};

static bool run_flux2_gn(
    const float* x, const float* w, const float* b, float* y,
    uint32_t C, uint32_t H, uint32_t W, uint32_t apply_silu, Flux2GnSyncCtx* gns)
{
    const uint32_t HW = H * W;
    if (gns && gns->mode == 1) {
        const uint32_t li = gns->layer_idx++;
        const size_t loff = static_cast<size_t>(li) * 32u;
        if (gns->layer_elems) {
            gns->layer_elems[li] += static_cast<uint64_t>(C / 32u) * (gns->y1 - gns->y0) * (gns->x1 - gns->x0);
        }
        run_groupnorm_2d_rect_stats(x, gns->d_sum + loff, gns->d_sq + loff, C, H, W, 32u, gns->y0, gns->y1, gns->x0, gns->x1);
        if (li >= gns->stop_layer) {
            gns->stopped = true;
            return false;
        }
        const bool is_locked = (gns->locked != nullptr && gns->locked[li] != 0u);
        if ((is_locked || gns->use_ext_unlocked) && gns->d_mean && gns->d_inv) {
            run_groupnorm_2d_apply_ext(x, w, b, gns->d_mean + loff, gns->d_inv + loff, y, C, HW, 32u, apply_silu);
        } else {
            run_groupnorm_2d(x, w, b, y, C, HW, 32u, 1e-6f, apply_silu);
        }
        return true;
    } else if (gns && gns->mode == 2) {
        const uint32_t li = gns->layer_idx++;
        const size_t loff = static_cast<size_t>(li) * 32u;
        run_groupnorm_2d_apply_ext(x, w, b, gns->d_mean + loff, gns->d_inv + loff, y, C, HW, 32u, apply_silu);
        return true;
    } else {
        run_groupnorm_2d(x, w, b, y, C, HW, 32u, 1e-6f, apply_silu);
        return true;
    }
}

static void run_flux2_resblock(
    DiffGpuCtx& ctx, const Flux2ResBlock& rb, const float* d_x, float* d_y, float* d_t1, float* d_t2,
    uint32_t H, uint32_t W, Flux2GnSyncCtx* gns = nullptr)
{
    if (gns && gns->stopped) return;
    uint32_t HW = H * W;
    if (!run_flux2_gn(d_x, rb.n1_w, rb.n1_b, d_t1, rb.c_in, H, W, 1u, gns)) return;
    run_conv2d(ctx, rb.c1, d_t1, d_t2, H, W, 1, 1, 1, 1, 1u);
    if (!run_flux2_gn(d_t2, rb.n2_w, rb.n2_b, d_t1, rb.c_out, H, W, 1u, gns)) return;
    run_conv2d(ctx, rb.c2, d_t1, d_t2, H, W, 1, 1, 1, 1, 1u);
    if (rb.has_sc) {
        run_conv2d(ctx, rb.sc, d_x, d_y, H, W, 0, 0, 0, 0, 1u);
    } else {
        cudaMemcpyAsync(d_y, d_x, static_cast<size_t>(rb.c_out) * HW * 4, cudaMemcpyDeviceToDevice, 0);
    }
    run_residual_gated(d_y, d_t2, nullptr, rb.c_out, HW);
}

struct Flux2VaeMidAttn {
    uint32_t C = 512u;
    float *gn_w = nullptr, *gn_b = nullptr;
    DiffLinear to_q, to_k, to_v, to_out;

    bool load(const SafetensorStore& st, const std::string& p, size_t& tb) {
        free_gpu();
        C = 512u;
        bool ok = true;
        ok &= load_vec_f32_gpu(st, p + ".group_norm.weight", &gn_w, tb);
        ok &= load_vec_f32_gpu(st, p + ".group_norm.bias",   &gn_b, tb);
        ok &= load_diff_linear(st, p + ".to_q", C, C, to_q, tb);
        ok &= load_diff_linear(st, p + ".to_k", C, C, to_k, tb);
        ok &= load_diff_linear(st, p + ".to_v", C, C, to_v, tb);
        ok &= load_diff_linear_alias(st, p + ".to_out", p + ".to_out.0", C, C, to_out, tb);
        if (!ok) free_gpu();
        return ok;
    }
    void free_gpu() {
        if (gn_w) cudaFree(gn_w);
        if (gn_b) cudaFree(gn_b);
        gn_w = gn_b = nullptr;
        to_q.free_gpu(); to_k.free_gpu(); to_v.free_gpu(); to_out.free_gpu();
    }
};

struct Flux2VaeMidAttnScratch {
    float *d_gn = nullptr, *d_sc = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_a = nullptr;
    size_t cap_el = 0;
    size_t alloc_bytes = 0;

    bool ensure(size_t el) {
        if (el <= cap_el) return true;
        free_gpu();
        const size_t b = el * sizeof(float);
        if (cudaMalloc(&d_gn, b) != cudaSuccess ||
            cudaMalloc(&d_sc, b) != cudaSuccess ||
            cudaMalloc(&d_q,  b) != cudaSuccess ||
            cudaMalloc(&d_k,  b) != cudaSuccess ||
            cudaMalloc(&d_v,  b) != cudaSuccess ||
            cudaMalloc(&d_a,  b) != cudaSuccess) {
            free_gpu();
            return false;
        }
        cap_el = el;
        alloc_bytes = 6u * b;
        return true;
    }
    void free_gpu() {
        if (d_gn) cudaFree(d_gn);
        if (d_sc) cudaFree(d_sc);
        if (d_q)  cudaFree(d_q);
        if (d_k)  cudaFree(d_k);
        if (d_v)  cudaFree(d_v);
        if (d_a)  cudaFree(d_a);
        d_gn = d_sc = d_q = d_k = d_v = d_a = nullptr;
        cap_el = 0;
        alloc_bytes = 0;
    }
    ~Flux2VaeMidAttnScratch() { free_gpu(); }
};

static void run_flux2_vae_mid_attn(
    DiffGpuCtx& ctx, const Flux2VaeMidAttn& ma, Flux2VaeMidAttnScratch& sc,
    float* d_x, uint32_t H, uint32_t W)
{
    const uint32_t C = ma.C, S = H * W;
    if (!sc.ensure(static_cast<size_t>(C) * S)) return;
    float *d_q = sc.d_q, *d_k = sc.d_k, *d_v = sc.d_v;
    run_groupnorm_2d(d_x, ma.gn_w, ma.gn_b, sc.d_gn, C, S, 32u, 1e-6f, 0u);
    run_transpose_2d(sc.d_gn, sc.d_sc, C, S); /* [S, C] */
    ctx.linear(ma.to_q, sc.d_sc, d_q, S, /*reuse_x=*/false);
    ctx.linear(ma.to_k, sc.d_sc, d_k, S, /*reuse_x=*/true);
    ctx.linear(ma.to_v, sc.d_sc, d_v, S, /*reuse_x=*/true);
    run_vae_sdpa(d_q, d_k, d_v, sc.d_a, S, C);
    ctx.linear(ma.to_out, sc.d_a, sc.d_sc, S, /*reuse_x=*/false);
    run_transpose_2d(sc.d_sc, sc.d_gn, S, C); /* [C, S] */
    run_residual_gated(d_x, sc.d_gn, nullptr, C, S);
}

struct Flux2VaeTileCfg {
    int tiled_mode = 0;      /* 0 = auto (H*W > 512*512 or lat > tile_lat), 1 = force tiled, -1 = force untiled */
    uint32_t tile_lat = 64u; /* default 64 latent = 512 px */
    uint32_t overlap_lat = 8u; /* default 8 latent = 64 px */
};

static std::vector<uint32_t> compute_vae_tile_starts(uint32_t total_lat, uint32_t tile_lat, uint32_t overlap_lat) {
    if (tile_lat == 0u || total_lat <= tile_lat) return { 0u };
    const uint32_t eff_ov = std::min(overlap_lat, tile_lat / 2u);
    const uint32_t stride = std::max<uint32_t>(2u, tile_lat - eff_ov);
    const uint32_t span = total_lat - tile_lat;
    const uint32_t n_intervals = (span + stride - 1u) / stride;
    std::vector<uint32_t> starts;
    starts.reserve(n_intervals + 1u);
    for (uint32_t i = 0u; i <= n_intervals; ++i) {
        uint32_t s = (i == n_intervals) ? span : ((i * span) / n_intervals);
        s &= ~1u; /* even latent alignment => multiple-of-16 pixel alignment */
        if (!starts.empty() && s <= starts.back()) continue;
        if (s > span) s = span;
        starts.push_back(s);
    }
    if (starts.back() != span) starts.push_back(span);
    return starts;
}

/* Smooth trimmed-Hann 1D tile feathering weights (C^1 continuous, partition-of-unity in overlaps,
 * trims outermost zero-padded border pixels on interior seams). */
static std::vector<float> build_vae_tile_1d_weights(
    const std::vector<uint32_t>& starts, size_t idx, uint32_t tile_lat, uint32_t scale)
{
    const uint32_t len = tile_lat * scale;
    std::vector<float> w(len, 1.0f);
    constexpr float kPi = 3.14159265358979323846f;
    if (idx > 0u) {
        const uint32_t ov_lat = (starts[idx - 1u] + tile_lat > starts[idx])
            ? (starts[idx - 1u] + tile_lat - starts[idx]) : 0u;
        const uint32_t ov = std::min(len, ov_lat * scale);
        if (ov > 0u) {
            const uint32_t trim = std::min<uint32_t>(ov / 4u, 4u * scale);
            const uint32_t ramp = (ov > 2u * trim) ? (ov - 2u * trim) : ov;
            for (uint32_t i = 0u; i < ov; ++i) {
                float wi = 1.0f;
                if (i < trim) {
                    wi = 0.0f;
                } else if (i < trim + ramp) {
                    const float u = (static_cast<float>(i - trim) + 0.5f) / static_cast<float>(ramp);
                    wi = 0.5f - 0.5f * std::cos(kPi * u);
                }
                w[i] *= wi;
            }
        }
    }
    if (idx + 1u < starts.size()) {
        const uint32_t ov_lat = (starts[idx] + tile_lat > starts[idx + 1u])
            ? (starts[idx] + tile_lat - starts[idx + 1u]) : 0u;
        const uint32_t ov = std::min(len, ov_lat * scale);
        if (ov > 0u) {
            const uint32_t trim = std::min<uint32_t>(ov / 4u, 4u * scale);
            const uint32_t ramp = (ov > 2u * trim) ? (ov - 2u * trim) : ov;
            for (uint32_t d = 0u; d < ov; ++d) {
                float wi = 1.0f;
                if (d < trim) {
                    wi = 0.0f;
                } else if (d < trim + ramp) {
                    const float u = (static_cast<float>(d - trim) + 0.5f) / static_cast<float>(ramp);
                    wi = 0.5f - 0.5f * std::cos(kPi * u);
                }
                w[len - 1u - d] *= wi;
            }
        }
    }
    return w;
}

struct Flux2VaeEncoderWeights {
    std::vector<float> bn_m, bn_v;
    DiffConv2d conv_in, conv_out, q_conv;
    Flux2ResBlock down_rb[4][2];
    DiffConv2d down_conv[4];
    bool has_down[4] = { false, false, false, false };
    Flux2ResBlock mid_rb0, mid_rb1;
    Flux2VaeMidAttn mid_attn;
    float *cn_w = nullptr, *cn_b = nullptr;
    size_t wt_bytes = 0;

    bool load(const SafetensorStore& st) {
        free_gpu();
        wt_bytes = 0;
        bool ok = true;
        ok &= load_conv2d(st, "encoder.conv_in", conv_in, wt_bytes);
        for (uint32_t bi = 0; ok && bi < 4u; ++bi) {
            for (uint32_t ri = 0; ok && ri < 2u; ++ri) {
                ok &= load_flux2_resblock(st, "encoder.down_blocks." + std::to_string(bi) + ".resnets." + std::to_string(ri), down_rb[bi][ri], wt_bytes);
            }
            std::string dsp = "encoder.down_blocks." + std::to_string(bi) + ".downsamplers.0.conv";
            if (st.has(dsp + ".weight")) {
                has_down[bi] = load_conv2d(st, dsp, down_conv[bi], wt_bytes);
                ok &= has_down[bi];
            }
        }
        ok &= load_flux2_resblock(st, "encoder.mid_block.resnets.0", mid_rb0, wt_bytes);
        ok &= mid_attn.load(st, "encoder.mid_block.attentions.0", wt_bytes);
        ok &= load_flux2_resblock(st, "encoder.mid_block.resnets.1", mid_rb1, wt_bytes);
        ok &= load_vec_f32_gpu(st, "encoder.conv_norm_out.weight", &cn_w, wt_bytes);
        ok &= load_vec_f32_gpu(st, "encoder.conv_norm_out.bias",   &cn_b, wt_bytes);
        ok &= load_conv2d(st, "encoder.conv_out", conv_out, wt_bytes);
        ok &= load_conv2d(st, "quant_conv", q_conv, wt_bytes);
        bn_m.assign(128, 0.0f);
        bn_v.assign(128, 1.0f);
        float *d_bn_m = nullptr, *d_bn_v = nullptr;
        load_vec_f32_gpu(st, "bn.running_mean", &d_bn_m, wt_bytes);
        load_vec_f32_gpu(st, "bn.running_var",  &d_bn_v, wt_bytes);
        if (d_bn_m) { cudaMemcpy(bn_m.data(), d_bn_m, 128 * 4, cudaMemcpyDeviceToHost); cudaFree(d_bn_m); }
        if (d_bn_v) { cudaMemcpy(bn_v.data(), d_bn_v, 128 * 4, cudaMemcpyDeviceToHost); cudaFree(d_bn_v); }
        if (!ok) free_gpu();
        return ok;
    }

    void free_gpu() {
        conv_in.lin.free_gpu(); conv_out.lin.free_gpu(); q_conv.lin.free_gpu();
        for (uint32_t bi = 0; bi < 4u; ++bi) {
            for (uint32_t ri = 0; ri < 2u; ++ri) down_rb[bi][ri].free_gpu();
            down_conv[bi].lin.free_gpu();
            has_down[bi] = false;
        }
        mid_rb0.free_gpu(); mid_rb1.free_gpu();
        mid_attn.free_gpu();
        if (cn_w) cudaFree(cn_w);
        if (cn_b) cudaFree(cn_b);
        cn_w = cn_b = nullptr;
    }
    ~Flux2VaeEncoderWeights() { free_gpu(); }

    size_t peak_tile_act_elems(uint32_t th_px, uint32_t tw_px) const {
        size_t mx = static_cast<size_t>(std::max(conv_in.C_in, conv_in.C_out)) * th_px * tw_px;
        uint32_t h = th_px, w = tw_px;
        for (uint32_t bi = 0; bi < 4u; ++bi) {
            for (uint32_t ri = 0; ri < 2u; ++ri) {
                mx = std::max(mx, static_cast<size_t>(std::max(down_rb[bi][ri].c_in, down_rb[bi][ri].c_out)) * h * w);
            }
            if (has_down[bi]) { h /= 2u; w /= 2u; }
        }
        mx = std::max(mx, static_cast<size_t>(512u) * h * w);
        return mx;
    }
};

struct Flux2VaeDecoderWeights {
    std::vector<float> bn_m, bn_v;
    DiffConv2d pq_conv, conv_in, conv_out;
    Flux2ResBlock mid_rb0, mid_rb1;
    Flux2VaeMidAttn mid_attn;
    Flux2ResBlock up_rb[4][3];
    DiffConv2d up_conv[4];
    bool has_up[4] = { false, false, false, false };
    float *cn_w = nullptr, *cn_b = nullptr;
    size_t wt_bytes = 0;

    bool load(const SafetensorStore& st) {
        free_gpu();
        wt_bytes = 0;
        bool ok = true;
        bn_m.assign(128, 0.0f);
        bn_v.assign(128, 1.0f);
        float *d_bn_m = nullptr, *d_bn_v = nullptr;
        load_vec_f32_gpu(st, "bn.running_mean", &d_bn_m, wt_bytes);
        load_vec_f32_gpu(st, "bn.running_var",  &d_bn_v, wt_bytes);
        if (d_bn_m) { cudaMemcpy(bn_m.data(), d_bn_m, 128 * 4, cudaMemcpyDeviceToHost); cudaFree(d_bn_m); }
        if (d_bn_v) { cudaMemcpy(bn_v.data(), d_bn_v, 128 * 4, cudaMemcpyDeviceToHost); cudaFree(d_bn_v); }
        ok &= load_conv2d(st, "post_quant_conv", pq_conv, wt_bytes);
        ok &= load_conv2d(st, "decoder.conv_in", conv_in, wt_bytes);
        ok &= load_flux2_resblock(st, "decoder.mid_block.resnets.0", mid_rb0, wt_bytes);
        ok &= mid_attn.load(st, "decoder.mid_block.attentions.0", wt_bytes);
        ok &= load_flux2_resblock(st, "decoder.mid_block.resnets.1", mid_rb1, wt_bytes);
        for (uint32_t bi = 0; ok && bi < 4u; ++bi) {
            for (uint32_t ri = 0; ok && ri < 3u; ++ri) {
                ok &= load_flux2_resblock(st, "decoder.up_blocks." + std::to_string(bi) + ".resnets." + std::to_string(ri), up_rb[bi][ri], wt_bytes);
            }
            std::string usp = "decoder.up_blocks." + std::to_string(bi) + ".upsamplers.0.conv";
            if (st.has(usp + ".weight")) {
                has_up[bi] = load_conv2d(st, usp, up_conv[bi], wt_bytes);
                ok &= has_up[bi];
            }
        }
        ok &= load_vec_f32_gpu(st, "decoder.conv_norm_out.weight", &cn_w, wt_bytes);
        ok &= load_vec_f32_gpu(st, "decoder.conv_norm_out.bias",   &cn_b, wt_bytes);
        ok &= load_conv2d(st, "decoder.conv_out", conv_out, wt_bytes);
        if (!ok) free_gpu();
        return ok;
    }

    void free_gpu() {
        pq_conv.lin.free_gpu(); conv_in.lin.free_gpu(); conv_out.lin.free_gpu();
        mid_rb0.free_gpu(); mid_rb1.free_gpu();
        mid_attn.free_gpu();
        for (uint32_t bi = 0; bi < 4u; ++bi) {
            for (uint32_t ri = 0; ri < 3u; ++ri) up_rb[bi][ri].free_gpu();
            up_conv[bi].lin.free_gpu();
            has_up[bi] = false;
        }
        if (cn_w) cudaFree(cn_w);
        if (cn_b) cudaFree(cn_b);
        cn_w = cn_b = nullptr;
    }
    ~Flux2VaeDecoderWeights() { free_gpu(); }

    void peak_tile_act_elems(uint32_t th_lat, uint32_t tw_lat, size_t& max_ab_t1, size_t& max_t2) const {
        uint32_t h = th_lat, w = tw_lat;
        max_ab_t1 = static_cast<size_t>(std::max(512u, conv_in.C_out)) * h * w;
        max_t2 = max_ab_t1;
        for (uint32_t bi = 0; bi < 4u; ++bi) {
            for (uint32_t ri = 0; ri < 3u; ++ri) {
                const auto& rb = up_rb[bi][ri];
                max_ab_t1 = std::max(max_ab_t1, static_cast<size_t>(std::max(rb.c_in, rb.c_out)) * h * w);
                max_t2    = std::max(max_t2,    static_cast<size_t>(rb.c_out) * h * w);
            }
            if (has_up[bi]) {
                h *= 2u; w *= 2u;
                max_ab_t1 = std::max(max_ab_t1, static_cast<size_t>(std::max(up_conv[bi].C_in, up_conv[bi].C_out)) * h * w);
            }
        }
        max_ab_t1 = std::max(max_ab_t1, static_cast<size_t>(128u) * h * w);
    }
};

static void run_flux2_vae_encode_tile_gpu(
    DiffGpuCtx& ctx, const Flux2VaeEncoderWeights& vw, Flux2VaeMidAttnScratch& ma_sc,
    const float* h_tile_chw, uint32_t th_px, uint32_t tw_px,
    float* d_a, float* d_b, float* d_t1, float* d_t2, std::vector<float>& out_z32)
{
    cudaMemcpy(d_a, h_tile_chw, static_cast<size_t>(3u) * th_px * tw_px * sizeof(float), cudaMemcpyHostToDevice);
    uint32_t h = th_px, w = tw_px;
    run_conv2d(ctx, vw.conv_in, d_a, d_b, h, w, 1, 1, 1, 1, 1u);
    std::swap(d_a, d_b);
    for (uint32_t bi = 0; bi < 4u; ++bi) {
        for (uint32_t ri = 0; ri < 2u; ++ri) {
            run_flux2_resblock(ctx, vw.down_rb[bi][ri], d_a, d_b, d_t1, d_t2, h, w);
            std::swap(d_a, d_b);
        }
        if (vw.has_down[bi]) {
            run_conv2d(ctx, vw.down_conv[bi], d_a, d_b, h, w, 0, 1, 0, 1, 2u);
            h /= 2u; w /= 2u;
            std::swap(d_a, d_b);
        }
    }
    run_flux2_resblock(ctx, vw.mid_rb0, d_a, d_b, d_t1, d_t2, h, w);
    std::swap(d_a, d_b);
    run_flux2_vae_mid_attn(ctx, vw.mid_attn, ma_sc, d_a, h, w);
    run_flux2_resblock(ctx, vw.mid_rb1, d_a, d_b, d_t1, d_t2, h, w);
    std::swap(d_a, d_b);
    run_groupnorm_2d(d_a, vw.cn_w, vw.cn_b, d_b, 512u, h * w, 32u, 1e-6f, 1u);
    run_conv2d(ctx, vw.conv_out, d_b, d_a, h, w, 1, 1, 1, 1, 1u);
    run_conv2d(ctx, vw.q_conv,   d_a, d_b, h, w, 0, 0, 0, 0, 1u);
    out_z32.resize(static_cast<size_t>(32u) * h * w);
    cudaMemcpy(out_z32.data(), d_b, out_z32.size() * sizeof(float), cudaMemcpyDeviceToHost);
}

static void run_flux2_vae_decode_tile_gpu(
    DiffGpuCtx& ctx, const Flux2VaeDecoderWeights& vw, Flux2VaeMidAttnScratch* ma_sc,
    const float* h_tile_in, bool input_is_mid512, uint32_t th_lat, uint32_t tw_lat,
    float* d_a, float* d_b, float* d_t1, float* d_t2,
    std::vector<float>* out_chw, Flux2GnSyncCtx* gns = nullptr)
{
    uint32_t h = th_lat, w = tw_lat;
    if (input_is_mid512) {
        cudaMemcpy(d_a, h_tile_in, static_cast<size_t>(512u) * h * w * sizeof(float), cudaMemcpyHostToDevice);
    } else {
        cudaMemcpy(d_a, h_tile_in, static_cast<size_t>(32u) * h * w * sizeof(float), cudaMemcpyHostToDevice);
        run_conv2d(ctx, vw.pq_conv, d_a, d_b, h, w, 0, 0, 0, 0, 1u);
        run_conv2d(ctx, vw.conv_in, d_b, d_a, h, w, 1, 1, 1, 1, 1u);

        run_flux2_resblock(ctx, vw.mid_rb0, d_a, d_b, d_t1, d_t2, h, w, gns);
        std::swap(d_a, d_b);
        if (!(gns && gns->stopped)) {
            run_flux2_vae_mid_attn(ctx, vw.mid_attn, *ma_sc, d_a, h, w);
            run_flux2_resblock(ctx, vw.mid_rb1, d_a, d_b, d_t1, d_t2, h, w, gns);
            std::swap(d_a, d_b);
        }
    }

    for (uint32_t bi = 0; bi < 4u && !(gns && gns->stopped); ++bi) {
        for (uint32_t ri = 0; ri < 3u && !(gns && gns->stopped); ++ri) {
            run_flux2_resblock(ctx, vw.up_rb[bi][ri], d_a, d_b, d_t1, d_t2, h, w, gns);
            std::swap(d_a, d_b);
        }
        if (!(gns && gns->stopped) && vw.has_up[bi]) {
            run_upsample_nearest2x(d_a, d_b, vw.up_conv[bi].C_in, h, w);
            h *= 2u; w *= 2u;
            if (gns) { gns->y0 *= 2u; gns->y1 *= 2u; gns->x0 *= 2u; gns->x1 *= 2u; }
            run_conv2d(ctx, vw.up_conv[bi], d_b, d_a, h, w, 1, 1, 1, 1, 1u);
        }
    }
    if (!(gns && gns->stopped)) {
        run_flux2_gn(d_a, vw.cn_w, vw.cn_b, d_b, 128u, h, w, 1u, gns);
    }
    if (out_chw && !(gns && gns->stopped)) {
        run_conv2d(ctx, vw.conv_out, d_b, d_a, h, w, 1, 1, 1, 1, 1u);
        out_chw->resize(static_cast<size_t>(3u) * h * w);
        cudaMemcpy(out_chw->data(), d_a, out_chw->size() * sizeof(float), cudaMemcpyDeviceToHost);
    }
}

/* Encode [H_img, W_img, 3] RGB in [0, 1] -> normalized patchified latents [Hp*Wp, 128] (with auto Tiled 2D VAE!) */
static bool run_flux2_vae_encode(
    DiffGpuCtx& ctx, const std::string& vae_path, const std::vector<float>& rgb_hwc,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_lat_n128, double& enc_ms,
    const Flux2VaeTileCfg& tcfg = Flux2VaeTileCfg{}, size_t* out_peak_scratch_bytes = nullptr)
{
    auto t0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(vae_path)) return false;
    Flux2VaeEncoderWeights vw;
    if (!vw.load(st)) return false;

    const uint32_t H_lat = H_img / 8u, W_lat = W_img / 8u;
    const uint32_t tile_lat = std::max<uint32_t>(16u, tcfg.tile_lat & ~1u);
    const uint32_t ov_lat   = std::min<uint32_t>(tcfg.overlap_lat & ~1u, tile_lat / 2u);
    const bool use_tiled = (tcfg.tiled_mode > 0) ||
                           (tcfg.tiled_mode == 0 && (H_lat > tile_lat || W_lat > tile_lat || static_cast<size_t>(H_img) * W_img > 512ULL * 512ULL));
    const uint32_t th_lat = use_tiled ? std::min(H_lat, tile_lat) : H_lat;
    const uint32_t tw_lat = use_tiled ? std::min(W_lat, tile_lat) : W_lat;
    const uint32_t th_px  = th_lat * 8u;
    const uint32_t tw_px  = tw_lat * 8u;
    const std::vector<uint32_t> y_starts = use_tiled ? compute_vae_tile_starts(H_lat, th_lat, ov_lat) : std::vector<uint32_t>{ 0u };
    const std::vector<uint32_t> x_starts = use_tiled ? compute_vae_tile_starts(W_lat, tw_lat, ov_lat) : std::vector<uint32_t>{ 0u };

    const size_t max_act = vw.peak_tile_act_elems(th_px, tw_px);
    float *d_a = nullptr, *d_b = nullptr, *d_t1 = nullptr, *d_t2 = nullptr;
    if (cudaMalloc(&d_a,  max_act * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b,  max_act * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_t1, max_act * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_t2, max_act * sizeof(float)) != cudaSuccess) {
        if (d_a) cudaFree(d_a); if (d_b) cudaFree(d_b); if (d_t1) cudaFree(d_t1); if (d_t2) cudaFree(d_t2);
        return false;
    }
    Flux2VaeMidAttnScratch ma_sc;
    ma_sc.ensure(static_cast<size_t>(512u) * th_lat * tw_lat);

    std::vector<float> z32(static_cast<size_t>(32u) * H_lat * W_lat, 0.0f);
    std::vector<float> w_acc(static_cast<size_t>(H_lat) * W_lat, 0.0f);
    std::vector<float> tile_chw(static_cast<size_t>(3u) * th_px * tw_px);
    std::vector<float> tile_z32;

    for (size_t yi = 0u; yi < y_starts.size(); ++yi) {
        const uint32_t ty0 = y_starts[yi];
        const std::vector<float> wy = build_vae_tile_1d_weights(y_starts, yi, th_lat, 1u);
        for (size_t xi = 0u; xi < x_starts.size(); ++xi) {
            const uint32_t tx0 = x_starts[xi];
            const std::vector<float> wx = build_vae_tile_1d_weights(x_starts, xi, tw_lat, 1u);
            for (uint32_t y = 0u; y < th_px; ++y) {
                const uint32_t gy = ty0 * 8u + y;
                for (uint32_t x = 0u; x < tw_px; ++x) {
                    const uint32_t gx = tx0 * 8u + x;
                    const float* p = rgb_hwc.data() + (static_cast<size_t>(gy) * W_img + gx) * 3u;
                    tile_chw[(0ULL * th_px + y) * tw_px + x] = p[0] * 2.0f - 1.0f;
                    tile_chw[(1ULL * th_px + y) * tw_px + x] = p[1] * 2.0f - 1.0f;
                    tile_chw[(2ULL * th_px + y) * tw_px + x] = p[2] * 2.0f - 1.0f;
                }
            }
            run_flux2_vae_encode_tile_gpu(ctx, vw, ma_sc, tile_chw.data(), th_px, tw_px, d_a, d_b, d_t1, d_t2, tile_z32);
            for (uint32_t y = 0u; y < th_lat; ++y) {
                const uint32_t gy = ty0 + y;
                for (uint32_t x = 0u; x < tw_lat; ++x) {
                    const uint32_t gx = tx0 + x;
                    const float ww = wy[y] * wx[x];
                    w_acc[static_cast<size_t>(gy) * W_lat + gx] += ww;
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        z32[(static_cast<size_t>(c) * H_lat + gy) * W_lat + gx] +=
                            ww * tile_z32[(static_cast<size_t>(c) * th_lat + y) * tw_lat + x];
                    }
                }
            }
        }
    }
    if (y_starts.size() > 1u || x_starts.size() > 1u) {
        for (uint32_t y = 0u; y < H_lat; ++y) {
            for (uint32_t x = 0u; x < W_lat; ++x) {
                const float den = w_acc[static_cast<size_t>(y) * W_lat + x];
                const float inv = (den > 1e-8f) ? (1.0f / den) : 0.0f;
                for (uint32_t c = 0u; c < 32u; ++c) {
                    z32[(static_cast<size_t>(c) * H_lat + y) * W_lat + x] *= inv;
                }
            }
        }
    }

    const uint32_t Hp = H_lat / 2u, Wp = W_lat / 2u;
    out_lat_n128.resize(static_cast<size_t>(Hp * Wp) * 128u);
    for (uint32_t py = 0; py < Hp; ++py) {
        for (uint32_t px = 0; px < Wp; ++px) {
            float* dst = out_lat_n128.data() + static_cast<size_t>(py * Wp + px) * 128u;
            for (uint32_t c = 0; c < 32u; ++c) {
                for (uint32_t dy = 0; dy < 2u; ++dy) {
                    for (uint32_t dx = 0; dx < 2u; ++dx) {
                        uint32_t c128 = c * 4u + dy * 2u + dx;
                        float val = z32[(static_cast<size_t>(c) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)];
                        dst[c128] = (val - vw.bn_m[c128]) / std::sqrt(vw.bn_v[c128] + 1e-4f);
                    }
                }
            }
        }
    }

    if (out_peak_scratch_bytes) {
        const size_t act_b = 4u * max_act * sizeof(float) + ma_sc.alloc_bytes;
        const size_t conv_b = ctx.x_bf16_cap * sizeof(__nv_bfloat16) + ctx.conv_tile_cap * sizeof(float);
        *out_peak_scratch_bytes = act_b + conv_b;
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_t1); cudaFree(d_t2);
    cudaDeviceSynchronize();
    enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

/* Decode normalized patchified latents [Hp*Wp, 128] -> [H_img, W_img, 3] RGB in [0, 1] (with auto Tiled 2D VAE!) */
static bool run_flux2_vae_decode(
    DiffGpuCtx& ctx, const std::string& vae_path, const std::vector<float>& lat_n128,
    uint32_t H_img, uint32_t W_img, std::vector<float>& out_rgb_hwc, double& dec_ms,
    const Flux2VaeTileCfg& tcfg = Flux2VaeTileCfg{}, bool* out_used_tiled = nullptr, size_t* out_peak_scratch_bytes = nullptr)
{
    auto t0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(vae_path)) return false;
    Flux2VaeDecoderWeights vw;
    if (!vw.load(st)) return false;

    const uint32_t H_lat = H_img / 8u, W_lat = W_img / 8u;
    const uint32_t Hp = H_lat / 2u, Wp = W_lat / 2u;
    std::vector<float> z32(static_cast<size_t>(32u) * H_lat * W_lat);
    for (uint32_t py = 0; py < Hp; ++py) {
        for (uint32_t px = 0; px < Wp; ++px) {
            const float* src = lat_n128.data() + static_cast<size_t>(py * Wp + px) * 128u;
            for (uint32_t c = 0; c < 32u; ++c) {
                for (uint32_t dy = 0; dy < 2u; ++dy) {
                    for (uint32_t dx = 0; dx < 2u; ++dx) {
                        uint32_t c128 = c * 4u + dy * 2u + dx;
                        float val = src[c128] * std::sqrt(vw.bn_v[c128] + 1e-4f) + vw.bn_m[c128];
                        z32[(static_cast<size_t>(c) * H_lat + (py * 2u + dy)) * W_lat + (px * 2u + dx)] = val;
                    }
                }
            }
        }
    }

    const uint32_t tile_lat = std::max<uint32_t>(16u, tcfg.tile_lat & ~1u);
    const uint32_t ov_lat   = std::min<uint32_t>(tcfg.overlap_lat & ~1u, tile_lat / 2u);
    const bool use_tiled = (tcfg.tiled_mode > 0) ||
                           (tcfg.tiled_mode == 0 && (H_lat > tile_lat || W_lat > tile_lat || static_cast<size_t>(H_img) * W_img > 512ULL * 512ULL));
    const uint32_t th_lat = use_tiled ? std::min(H_lat, tile_lat) : H_lat;
    const uint32_t tw_lat = use_tiled ? std::min(W_lat, tile_lat) : W_lat;
    const std::vector<uint32_t> y_starts = use_tiled ? compute_vae_tile_starts(H_lat, th_lat, ov_lat) : std::vector<uint32_t>{ 0u };
    const std::vector<uint32_t> x_starts = use_tiled ? compute_vae_tile_starts(W_lat, tw_lat, ov_lat) : std::vector<uint32_t>{ 0u };
    const bool actually_tiled = (y_starts.size() > 1u || x_starts.size() > 1u);
    if (out_used_tiled) *out_used_tiled = actually_tiled;

    /* For tiled decode up to 1024x1024 (H_lat*W_lat <= 16384), run pq_conv -> conv_in -> mid_block ONCE
     * globally (only 8-32 MiB!) so global mid_attn matches untiled bit-for-bit, then free before tile alloc! */
    const bool use_global_mid = actually_tiled && (static_cast<size_t>(H_lat) * W_lat <= 16384ULL);
    std::vector<float> h_mid512;
    size_t phase1_peak_bytes = 0;
    if (use_global_mid) {
        const size_t mid_el = static_cast<size_t>(512u) * H_lat * W_lat;
        float *dm_a = nullptr, *dm_b = nullptr, *dm_t1 = nullptr, *dm_t2 = nullptr;
        if (cudaMalloc(&dm_a,  mid_el * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&dm_b,  mid_el * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&dm_t1, mid_el * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&dm_t2, mid_el * sizeof(float)) != cudaSuccess) {
            if (dm_a) cudaFree(dm_a); if (dm_b) cudaFree(dm_b); if (dm_t1) cudaFree(dm_t1); if (dm_t2) cudaFree(dm_t2);
            return false;
        }
        Flux2VaeMidAttnScratch gm_sc;
        gm_sc.ensure(mid_el);
        cudaMemcpy(dm_a, z32.data(), z32.size() * sizeof(float), cudaMemcpyHostToDevice);
        run_conv2d(ctx, vw.pq_conv, dm_a, dm_b, H_lat, W_lat, 0, 0, 0, 0, 1u);
        run_conv2d(ctx, vw.conv_in, dm_b, dm_a, H_lat, W_lat, 1, 1, 1, 1, 1u);
        run_flux2_resblock(ctx, vw.mid_rb0, dm_a, dm_b, dm_t1, dm_t2, H_lat, W_lat);
        std::swap(dm_a, dm_b);
        run_flux2_vae_mid_attn(ctx, vw.mid_attn, gm_sc, dm_a, H_lat, W_lat);
        run_flux2_resblock(ctx, vw.mid_rb1, dm_a, dm_b, dm_t1, dm_t2, H_lat, W_lat);
        std::swap(dm_a, dm_b);
        h_mid512.resize(mid_el);
        cudaMemcpy(h_mid512.data(), dm_a, mid_el * sizeof(float), cudaMemcpyDeviceToHost);
        phase1_peak_bytes = 4u * mid_el * sizeof(float) + gm_sc.alloc_bytes +
                            ctx.x_bf16_cap * sizeof(__nv_bfloat16) + ctx.conv_tile_cap * sizeof(float);
        cudaFree(dm_a); cudaFree(dm_b); cudaFree(dm_t1); cudaFree(dm_t2);
    }

    size_t max_ab_t1 = 0, max_t2 = 0;
    vw.peak_tile_act_elems(th_lat, tw_lat, max_ab_t1, max_t2);
    float *d_a = nullptr, *d_b = nullptr, *d_t1 = nullptr, *d_t2 = nullptr;
    if (cudaMalloc(&d_a,  max_ab_t1 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b,  max_ab_t1 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_t1, max_ab_t1 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_t2, max_t2    * sizeof(float)) != cudaSuccess) {
        if (d_a) cudaFree(d_a); if (d_b) cudaFree(d_b); if (d_t1) cudaFree(d_t1); if (d_t2) cudaFree(d_t2);
        return false;
    }
    Flux2VaeMidAttnScratch ma_sc;
    if (!use_global_mid) {
        ma_sc.ensure(static_cast<size_t>(512u) * th_lat * tw_lat);
    }

    const uint32_t th_px = th_lat * 8u, tw_px = tw_lat * 8u;
    const uint32_t tile_in_c = use_global_mid ? 512u : 32u;
    const float* full_in_ptr = use_global_mid ? h_mid512.data() : z32.data();
    std::vector<float> acc_chw(static_cast<size_t>(3u) * H_img * W_img, 0.0f);
    std::vector<float> w_acc(actually_tiled ? (static_cast<size_t>(H_img) * W_img) : 0ULL, 0.0f);
    std::vector<float> tile_in(static_cast<size_t>(tile_in_c) * th_lat * tw_lat);
    std::vector<float> tile_chw;

    auto copy_tile_in = [&](uint32_t ty0, uint32_t tx0) {
        for (uint32_t c = 0u; c < tile_in_c; ++c) {
            for (uint32_t y = 0u; y < th_lat; ++y) {
                std::memcpy(
                    &tile_in[(static_cast<size_t>(c) * th_lat + y) * tw_lat],
                    &full_in_ptr[(static_cast<size_t>(c) * H_lat + (ty0 + y)) * W_lat + tx0],
                    tw_lat * sizeof(float));
            }
        }
    };

    /* When tiled, sync global GroupNorm(32) statistics across disjoint Voronoi-owned tile interiors
     * using Gauss-Seidel locking on low-res stages (up_blocks.0..1) + 0.5-damped fixed-point refinement
     * on high-res stages so per-tile brightness/contrast matches untiled decode (>= 45-65 dB PSNR)! */
    constexpr uint32_t kMaxGnLayers = 32u;
    float *d_gn_sum = nullptr, *d_gn_sq = nullptr, *d_gn_mean = nullptr, *d_gn_inv = nullptr;
    if (actually_tiled) {
        cudaMalloc(&d_gn_sum,  kMaxGnLayers * 32u * sizeof(float));
        cudaMalloc(&d_gn_sq,   kMaxGnLayers * 32u * sizeof(float));
        cudaMalloc(&d_gn_mean, kMaxGnLayers * 32u * sizeof(float));
        cudaMalloc(&d_gn_inv,  kMaxGnLayers * 32u * sizeof(float));
        std::vector<double> cur_m(kMaxGnLayers * 32u, 0.0), cur_s(kMaxGnLayers * 32u, 1.0);
        std::vector<float> h_mean(kMaxGnLayers * 32u, 0.0f), h_inv(kMaxGnLayers * 32u, 1.0f);
        std::vector<uint8_t> locked(kMaxGnLayers, 0u);
        auto owned_range = [](const std::vector<uint32_t>& st_v, size_t idx, uint32_t t_lat) -> std::pair<uint32_t, uint32_t> {
            const uint32_t s = st_v[idx];
            const uint32_t lo = (idx == 0u) ? 0u : ((st_v[idx - 1u] + t_lat + s) / 2u - s);
            const uint32_t hi = (idx + 1u == st_v.size()) ? t_lat : ((s + t_lat + st_v[idx + 1u]) / 2u - s);
            return { lo, hi };
        };
        auto run_gn_collect_pass = [&](uint32_t stop_layer, bool use_ext_unlocked, double omega) {
            std::vector<double> g_sum(kMaxGnLayers * 32u, 0.0), g_sq(kMaxGnLayers * 32u, 0.0);
            std::vector<float> t_sum(kMaxGnLayers * 32u, 0.0f), t_sq(kMaxGnLayers * 32u, 0.0f);
            std::vector<uint64_t> gn_elems(kMaxGnLayers, 0ULL);
            uint32_t n_gn_layers = 0u;
            for (size_t yi = 0u; yi < y_starts.size(); ++yi) {
                auto yr = owned_range(y_starts, yi, th_lat);
                for (size_t xi = 0u; xi < x_starts.size(); ++xi) {
                    auto xr = owned_range(x_starts, xi, tw_lat);
                    copy_tile_in(y_starts[yi], x_starts[xi]);
                    cudaMemsetAsync(d_gn_sum, 0, kMaxGnLayers * 32u * sizeof(float), 0);
                    cudaMemsetAsync(d_gn_sq,  0, kMaxGnLayers * 32u * sizeof(float), 0);
                    Flux2GnSyncCtx gns;
                    gns.mode = 1;
                    gns.stop_layer = stop_layer;
                    gns.use_ext_unlocked = use_ext_unlocked;
                    gns.locked = locked.data();
                    gns.y0 = yr.first; gns.y1 = yr.second;
                    gns.x0 = xr.first; gns.x1 = xr.second;
                    gns.d_sum = d_gn_sum; gns.d_sq = d_gn_sq;
                    gns.d_mean = d_gn_mean; gns.d_inv = d_gn_inv;
                    gns.layer_elems = gn_elems.data();
                    run_flux2_vae_decode_tile_gpu(
                        ctx, vw, use_global_mid ? nullptr : &ma_sc, tile_in.data(), use_global_mid,
                        th_lat, tw_lat, d_a, d_b, d_t1, d_t2, nullptr, &gns);
                    n_gn_layers = gns.layer_idx;
                    cudaMemcpy(t_sum.data(), d_gn_sum, n_gn_layers * 32u * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(t_sq.data(),  d_gn_sq,  n_gn_layers * 32u * sizeof(float), cudaMemcpyDeviceToHost);
                    for (uint32_t k = 0u; k < n_gn_layers * 32u; ++k) {
                        g_sum[k] += static_cast<double>(t_sum[k]);
                        g_sq[k]  += static_cast<double>(t_sq[k]);
                    }
                }
            }
            for (uint32_t l = 0u; l < n_gn_layers; ++l) {
                if (locked[l]) continue;
                const double cnt = static_cast<double>(std::max<uint64_t>(1ULL, gn_elems[l]));
                for (uint32_t g = 0u; g < 32u; ++g) {
                    const size_t k = static_cast<size_t>(l) * 32u + g;
                    const double m_new = g_sum[k] / cnt;
                    const double s_new = std::sqrt(std::max(0.0, g_sq[k] / cnt - m_new * m_new) + 1e-6);
                    if (!use_ext_unlocked || l == stop_layer) {
                        cur_m[k] = m_new;
                        cur_s[k] = s_new;
                    } else {
                        cur_m[k] = (1.0 - omega) * cur_m[k] + omega * m_new;
                        cur_s[k] = std::exp((1.0 - omega) * std::log(cur_s[k]) + omega * std::log(s_new));
                    }
                    h_mean[k] = static_cast<float>(cur_m[k]);
                    h_inv[k]  = static_cast<float>(1.0 / cur_s[k]);
                }
            }
            if (stop_layer < n_gn_layers) locked[stop_layer] = 1u;
            cudaMemcpy(d_gn_mean, h_mean.data(), n_gn_layers * 32u * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_gn_inv,  h_inv.data(),  n_gn_layers * 32u * sizeof(float), cudaMemcpyHostToDevice);
        };
        if (use_global_mid) {
            /* Lock up_blocks.0 + up_blocks.1 (L00..L11, fast low-res stages), then 1 init + 1 damped pass */
            for (uint32_t l = 0u; l < 12u; ++l) run_gn_collect_pass(l, false, 1.0);
            run_gn_collect_pass(kMaxGnLayers, false, 1.0);
            run_gn_collect_pass(kMaxGnLayers, true,  0.50);
        } else {
            run_gn_collect_pass(kMaxGnLayers, false, 1.0);
        }
    }

    for (size_t yi = 0u; yi < y_starts.size(); ++yi) {
        const uint32_t ty0 = y_starts[yi];
        const std::vector<float> wy = actually_tiled ? build_vae_tile_1d_weights(y_starts, yi, th_lat, 8u) : std::vector<float>{};
        for (size_t xi = 0u; xi < x_starts.size(); ++xi) {
            const uint32_t tx0 = x_starts[xi];
            const std::vector<float> wx = actually_tiled ? build_vae_tile_1d_weights(x_starts, xi, tw_lat, 8u) : std::vector<float>{};
            copy_tile_in(ty0, tx0);
            Flux2GnSyncCtx gns;
            if (actually_tiled) {
                gns.mode = 2;
                gns.d_mean = d_gn_mean;
                gns.d_inv  = d_gn_inv;
            }
            run_flux2_vae_decode_tile_gpu(
                ctx, vw, use_global_mid ? nullptr : &ma_sc, tile_in.data(), use_global_mid,
                th_lat, tw_lat, d_a, d_b, d_t1, d_t2, &tile_chw, actually_tiled ? &gns : nullptr);
            if (!actually_tiled) {
                acc_chw.swap(tile_chw);
            } else {
                const uint32_t py0 = ty0 * 8u, px0 = tx0 * 8u;
                for (uint32_t y = 0u; y < th_px; ++y) {
                    const uint32_t gy = py0 + y;
                    const float wy_v = wy[y];
                    for (uint32_t x = 0u; x < tw_px; ++x) {
                        const uint32_t gx = px0 + x;
                        const float ww = wy_v * wx[x];
                        const size_t goff = static_cast<size_t>(gy) * W_img + gx;
                        const size_t loff = static_cast<size_t>(y) * tw_px + x;
                        w_acc[goff] += ww;
                        acc_chw[0ULL * H_img * W_img + goff] += ww * tile_chw[0ULL * th_px * tw_px + loff];
                        acc_chw[1ULL * H_img * W_img + goff] += ww * tile_chw[1ULL * th_px * tw_px + loff];
                        acc_chw[2ULL * H_img * W_img + goff] += ww * tile_chw[2ULL * th_px * tw_px + loff];
                    }
                }
            }
        }
    }
    if (d_gn_sum) cudaFree(d_gn_sum);
    if (d_gn_sq)  cudaFree(d_gn_sq);
    if (d_gn_mean) cudaFree(d_gn_mean);
    if (d_gn_inv)  cudaFree(d_gn_inv);

    out_rgb_hwc.resize(static_cast<size_t>(H_img) * W_img * 3u);
    const size_t plane = static_cast<size_t>(H_img) * W_img;
    for (uint32_t y = 0u; y < H_img; ++y) {
        for (uint32_t x = 0u; x < W_img; ++x) {
            const size_t goff = static_cast<size_t>(y) * W_img + x;
            const float inv = actually_tiled ? ((w_acc[goff] > 1e-8f) ? (1.0f / w_acc[goff]) : 0.0f) : 1.0f;
            for (uint32_t c = 0u; c < 3u; ++c) {
                const float v = (acc_chw[c * plane + goff] * inv) * 0.5f + 0.5f;
                out_rgb_hwc[goff * 3u + c] = std::max(0.0f, std::min(1.0f, v));
            }
        }
    }
    if (out_peak_scratch_bytes) {
        const size_t act_b = (3u * max_ab_t1 + max_t2) * sizeof(float) + ma_sc.alloc_bytes;
        const size_t conv_b = ctx.x_bf16_cap * sizeof(__nv_bfloat16) + ctx.conv_tile_cap * sizeof(float);
        *out_peak_scratch_bytes = std::max(phase1_peak_bytes, act_b + conv_b);
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_t1); cudaFree(d_t2);
    cudaDeviceSynchronize();
    dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

struct Flux2DoubleBlock {
    DiffLinear to_q, to_k, to_v, to_out;
    DiffLinear add_q, add_k, add_v, to_add_out;
    float *nq = nullptr, *nk = nullptr, *naq = nullptr, *nak = nullptr;
    DiffLinear ff_in, ff_out, ffc_in, ffc_out;
};

struct Flux2SingleBlock {
    DiffLinear qkv_mlp, to_out;
    float *nq = nullptr, *nk = nullptr;
};

static const char* weight_kind_str(WeightKind k, uint32_t bits) {
    if (k == WK_AFFINE) return (bits == 4u) ? "MFLUX-Q4" : "MFLUX-Q8";
    if (k == WK_MXFP4)  return "MXFP4";
    if (k == WK_FP8)    return "FP8_E4M3";
    if (k == WK_INT8)   return "INT8_W8A16";
    if (k == WK_BF16)   return "BF16";
    return "F32";
}

/* Read a raw [H_ref, W_ref, 3] float image and keep its top left [H_img, W_img] part (see fit_image_size). */
static bool read_ref_image(const std::string& path, uint32_t H_ref, uint32_t W_ref, uint32_t H_img, uint32_t W_img,
                           std::vector<float>& rgb) {
    const size_t row = static_cast<size_t>(W_ref) * 3u, keep = static_cast<size_t>(W_img) * 3u;
    std::vector<float> in(row * H_ref);
    FILE* f = std::fopen(path.c_str(), "rb");
    const bool whole = f && std::fread(in.data(), sizeof(float), in.size(), f) == in.size() && std::fgetc(f) == EOF;
    if (f) std::fclose(f);
    if (!whole) {
        std::fprintf(stderr, "Reference image %s is not a raw float RGB file of %ux%u\n", path.c_str(), W_ref, H_ref);
        return false;
    }
    rgb.resize(keep * H_img);
    for (uint32_t y = 0; y < H_img; ++y) std::copy_n(in.data() + y * row, keep, rgb.data() + y * keep);
    return true;
}

static bool ends_with_ppm(const std::string& p) {
    return p.size() >= 4u && p.compare(p.size() - 4u, 4u, ".ppm") == 0;
}

static bool ends_with_png(const std::string& p) {
    if (p.size() < 4u) return false;
    const std::string tail = p.substr(p.size() - 4u);
    return tail == ".png" || tail == ".PNG";
}

/* Zero-dependency 8-bit RGB PNG encoder (RFC 1950 stored deflate blocks + IEEE CRC-32), matching metal_diffusion. */
static bool write_rgb_png(const std::string& path, const std::vector<float>& rgb, uint32_t H, uint32_t W) {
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
        const size_t type_pos = out.size();
        out.insert(out.end(), type, type + 4);
        if (len > 0u && payload) out.insert(out.end(), payload, payload + len);
        put_be32(out, crc32_png(out.data() + type_pos, 4u + len));
    };

    const size_t row_bytes = 1u + static_cast<size_t>(W) * 3u;
    std::vector<uint8_t> raw(static_cast<size_t>(H) * row_bytes, 0u);
    for (uint32_t y = 0u; y < H; ++y) {
        uint8_t* dst = raw.data() + static_cast<size_t>(y) * row_bytes;
        dst[0] = 0u;
        for (uint32_t x = 0u; x < W; ++x) {
            const float* sp = rgb.data() + (static_cast<size_t>(y) * W + x) * 3u;
            for (uint32_t c = 0u; c < 3u; ++c) {
                const float v = std::isfinite(sp[c]) ? std::max(0.0f, std::min(1.0f, sp[c])) : 0.0f;
                dst[1u + static_cast<size_t>(x) * 3u + c] = static_cast<uint8_t>(std::lround(v * 255.0f));
            }
        }
    }

    uint32_t s1 = 1u, s2 = 0u;
    for (uint8_t b : raw) { s1 = (s1 + b) % 65521u; s2 = (s2 + s1) % 65521u; }
    std::vector<uint8_t> zstream;
    zstream.reserve(raw.size() + (raw.size() / 65535u + 2u) * 5u + 6u);
    zstream.push_back(0x78u);
    zstream.push_back(0x01u);
    for (size_t pos = 0u; pos < raw.size();) {
        const size_t blk = std::min<size_t>(65535u, raw.size() - pos);
        const uint16_t len16 = static_cast<uint16_t>(blk);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zstream.push_back((pos + blk == raw.size()) ? 1u : 0u);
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
    const bool ok = (std::fwrite(png.data(), 1, png.size(), f) == png.size());
    std::fclose(f);
    return ok;
}

static bool write_rgb_ppm(const std::string& path, const std::vector<float>& rgb, uint32_t H, uint32_t W) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fprintf(f, "P6\n%u %u\n255\n", W, H);
    std::vector<uint8_t> buf(rgb.size());
    for (size_t i = 0; i < rgb.size(); ++i) {
        const float v = std::isfinite(rgb[i]) ? std::max(0.0f, std::min(1.0f, rgb[i])) : 0.0f;
        buf[i] = static_cast<uint8_t>(std::lround(v * 255.0f));
    }
    const bool ok = std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
    std::fclose(f);
    return ok;
}

static bool read_ref_ppm(const std::string& path, uint32_t H_img, uint32_t W_img, std::vector<float>& rgb) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "Cannot open reference PPM %s\n", path.c_str());
        return false;
    }
    auto next_tok = [&](std::string& tok) -> bool {
        tok.clear();
        int c = 0;
        while ((c = std::fgetc(f)) != EOF) {
            if (c == '#') {
                while ((c = std::fgetc(f)) != EOF && c != '\n') {}
                continue;
            }
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') {
                tok.push_back(static_cast<char>(c));
                break;
            }
        }
        if (tok.empty()) return false;
        while ((c = std::fgetc(f)) != EOF && c != ' ' && c != '\t' && c != '\r' && c != '\n') {
            tok.push_back(static_cast<char>(c));
        }
        return true;
    };
    std::string magic, sw, sh, smax;
    if (!next_tok(magic) || magic != "P6" || !next_tok(sw) || !next_tok(sh) || !next_tok(smax)) {
        std::fclose(f);
        std::fprintf(stderr, "Reference PPM %s is not a valid P6 binary PPM\n", path.c_str());
        return false;
    }
    const uint32_t pw = static_cast<uint32_t>(std::atoi(sw.c_str()));
    const uint32_t ph = static_cast<uint32_t>(std::atoi(sh.c_str()));
    const uint32_t pmax = static_cast<uint32_t>(std::atoi(smax.c_str()));
    if (pw < W_img || ph < H_img || pmax != 255u) {
        std::fclose(f);
        std::fprintf(stderr, "Reference PPM %s (%ux%u max=%u) incompatible with %ux%u\n", path.c_str(), pw, ph, pmax, W_img, H_img);
        return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(pw) * ph * 3u);
    const bool ok = std::fread(raw.data(), 1, raw.size(), f) == raw.size();
    std::fclose(f);
    if (!ok) return false;
    rgb.resize(static_cast<size_t>(H_img) * W_img * 3u);
    for (uint32_t y = 0u; y < H_img; ++y) {
        for (uint32_t x = 0u; x < W_img * 3u; ++x) {
            rgb[static_cast<size_t>(y) * W_img * 3u + x] = static_cast<float>(raw[static_cast<size_t>(y) * pw * 3u + x]) * (1.0f / 255.0f);
        }
    }
    return true;
}

static int run_flux2_pipeline(
    DiffGpuCtx& ctx, const std::string& mode, const std::string& dit_path,
    const std::string& te_path, const std::string& vae_path,
    const std::vector<int32_t>& tok_ids, uint32_t L_txt, uint32_t H_img, uint32_t W_img,
    uint32_t steps, uint64_t seed, const std::string& requant,
    const std::string& ref_in, uint32_t H_ref, uint32_t W_ref, const std::string& out_path,
    const Flux2VaeTileCfg& vae_tcfg = Flux2VaeTileCfg{})
{
    const uint32_t D = 3072u, NH = 24u, HD = 128u, MLP = 9216u;
    const uint32_t Hp = H_img / 16u, Wp = W_img / 16u, N_tgt = Hp * Wp;
    bool is_edit = (mode == "edit");

    /* 1. Optional Reference Image Encode (for --mode edit) */
    std::vector<float> ref_rgb(static_cast<size_t>(H_img * W_img) * 3u, 0.0f);
    std::vector<float> ref_lat_n128;
    double vae_enc_ms = 0.0;
    if (is_edit) {
        if (!ref_in.empty() && ref_in != "circle") {
            const bool ref_ok = ends_with_ppm(ref_in)
                ? read_ref_ppm(ref_in, H_img, W_img, ref_rgb)
                : read_ref_image(ref_in, H_ref, W_ref, H_img, W_img, ref_rgb);
            if (!ref_ok) return 2;
        } else {
            /* Deterministic crisp cyan disk on dark navy background for edit delta verification */
            float cy = H_img * 0.5f, cx = W_img * 0.5f, rad = std::min(H_img, W_img) * 0.28f;
            for (uint32_t y = 0; y < H_img; ++y) {
                for (uint32_t x = 0; x < W_img; ++x) {
                    float dy = static_cast<float>(y) - cy, dx = static_cast<float>(x) - cx;
                    bool in_c = (dx * dx + dy * dy) <= (rad * rad);
                    float* p = ref_rgb.data() + (static_cast<size_t>(y) * W_img + x) * 3u;
                    p[0] = in_c ? 0.10f : 0.06f;
                    p[1] = in_c ? 0.85f : 0.08f;
                    p[2] = in_c ? 0.92f : 0.20f;
                }
            }
        }
        if (!run_flux2_vae_encode(ctx, vae_path, ref_rgb, H_img, W_img, ref_lat_n128, vae_enc_ms, vae_tcfg)) {
            std::fprintf(stderr, "FLUX.2 VAE encode failed\n");
            return 1;
        }
    }

    /* 2. Qwen3 Text Encoder ([9, 18, 27] -> [L_txt, 7680]) */
    float* d_txt_7680 = nullptr;
    cudaMalloc(&d_txt_7680, static_cast<size_t>(L_txt) * 7680u * 4);
    double te_ms = 0.0;
    if (!run_qwen3_flux2_text_encoder(ctx, te_path, tok_ids, L_txt, 151643, d_txt_7680, te_ms)) {
        std::fprintf(stderr, "FLUX.2 Qwen3 text encoder failed\n");
        return 1;
    }

    /* 3. Load Flux2Transformer2DModel */
    auto tl0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(dit_path)) { std::fprintf(stderr, "Cannot open FLUX.2 DiT %s\n", dit_path.c_str()); return 1; }
    size_t dit_bytes = 0;

    DiffLinear x_emb, ctx_emb, t_lin1, t_lin2, mod_img, mod_txt, mod_sng, norm_out_lin, proj_out;
    std::vector<Flux2DoubleBlock> dbl(5);
    std::vector<Flux2SingleBlock> sng(20);
    bool flx_ok = true;
    flx_ok &= load_diff_linear(st, "x_embedder", D, 128u, x_emb, dit_bytes, requant);
    flx_ok &= load_diff_linear(st, "context_embedder", D, 7680u, ctx_emb, dit_bytes, requant);
    flx_ok &= load_diff_linear_alias(st, "time_guidance_embed.linear_1", "time_guidance_embed.timestep_embedder.linear_1", D, 256u, t_lin1, dit_bytes, requant);
    flx_ok &= load_diff_linear_alias(st, "time_guidance_embed.linear_2", "time_guidance_embed.timestep_embedder.linear_2", D, D, t_lin2, dit_bytes, requant);
    flx_ok &= load_diff_linear(st, "double_stream_modulation_img.linear", 6u * D, D, mod_img, dit_bytes, requant);
    flx_ok &= load_diff_linear(st, "double_stream_modulation_txt.linear", 6u * D, D, mod_txt, dit_bytes, requant);
    flx_ok &= load_diff_linear(st, "single_stream_modulation.linear",     3u * D, D, mod_sng, dit_bytes, requant);
    flx_ok &= load_diff_linear(st, "norm_out.linear", 2u * D, D, norm_out_lin, dit_bytes, requant);
    flx_ok &= load_diff_linear(st, "proj_out", 128u, D, proj_out, dit_bytes, requant);

    for (uint32_t i = 0; flx_ok && i < 5u; ++i) {
        std::string bp = "transformer_blocks." + std::to_string(i);
        flx_ok &= load_diff_linear(st, bp + ".attn.to_q", D, D, dbl[i].to_q, dit_bytes, requant);
        flx_ok &= load_diff_linear(st, bp + ".attn.to_k", D, D, dbl[i].to_k, dit_bytes, requant);
        flx_ok &= load_diff_linear(st, bp + ".attn.to_v", D, D, dbl[i].to_v, dit_bytes, requant);
        flx_ok &= load_diff_linear_alias(st, bp + ".attn.to_out", bp + ".attn.to_out.0", D, D, dbl[i].to_out, dit_bytes, requant);
        flx_ok &= load_diff_linear(st, bp + ".attn.add_q_proj", D, D, dbl[i].add_q, dit_bytes, requant);
        flx_ok &= load_diff_linear(st, bp + ".attn.add_k_proj", D, D, dbl[i].add_k, dit_bytes, requant);
        flx_ok &= load_diff_linear(st, bp + ".attn.add_v_proj", D, D, dbl[i].add_v, dit_bytes, requant);
        flx_ok &= load_diff_linear(st, bp + ".attn.to_add_out", D, D, dbl[i].to_add_out, dit_bytes, requant);
        flx_ok &= load_vec_f32_gpu(st, bp + ".attn.norm_q.weight", &dbl[i].nq, dit_bytes);
        flx_ok &= load_vec_f32_gpu(st, bp + ".attn.norm_k.weight", &dbl[i].nk, dit_bytes);
        flx_ok &= load_vec_f32_gpu(st, bp + ".attn.norm_added_q.weight", &dbl[i].naq, dit_bytes);
        flx_ok &= load_vec_f32_gpu(st, bp + ".attn.norm_added_k.weight", &dbl[i].nak, dit_bytes);
        flx_ok &= load_diff_linear(st, bp + ".ff.linear_in",  2u * MLP, D, dbl[i].ff_in, dit_bytes, requant);
        flx_ok &= load_diff_linear(st, bp + ".ff.linear_out", D, MLP, dbl[i].ff_out, dit_bytes, requant);
        flx_ok &= load_diff_linear(st, bp + ".ff_context.linear_in",  2u * MLP, D, dbl[i].ffc_in, dit_bytes, requant);
        flx_ok &= load_diff_linear(st, bp + ".ff_context.linear_out", D, MLP, dbl[i].ffc_out, dit_bytes, requant);
    }
    for (uint32_t i = 0; flx_ok && i < 20u; ++i) {
        std::string bp = "single_transformer_blocks." + std::to_string(i);
        flx_ok &= load_diff_linear(st, bp + ".attn.to_qkv_mlp_proj", 3u * D + 2u * MLP, D, sng[i].qkv_mlp, dit_bytes, requant);
        flx_ok &= load_diff_linear_alias(st, bp + ".attn.to_out", bp + ".attn.to_out.0", D, D + MLP, sng[i].to_out, dit_bytes, requant);
        flx_ok &= load_vec_f32_gpu(st, bp + ".attn.norm_q.weight", &sng[i].nq, dit_bytes);
        flx_ok &= load_vec_f32_gpu(st, bp + ".attn.norm_k.weight", &sng[i].nk, dit_bytes);
    }
    if (!flx_ok) {
        std::fprintf(stderr, "FLUX.2 DiT missing/incompatible weight tensor in %s\n", dit_path.c_str());
        x_emb.free_gpu(); ctx_emb.free_gpu(); t_lin1.free_gpu(); t_lin2.free_gpu();
        mod_img.free_gpu(); mod_txt.free_gpu(); mod_sng.free_gpu(); norm_out_lin.free_gpu(); proj_out.free_gpu();
        for (auto& b : dbl) {
            b.to_q.free_gpu(); b.to_k.free_gpu(); b.to_v.free_gpu(); b.to_out.free_gpu();
            b.add_q.free_gpu(); b.add_k.free_gpu(); b.add_v.free_gpu(); b.to_add_out.free_gpu();
            b.ff_in.free_gpu(); b.ff_out.free_gpu(); b.ffc_in.free_gpu(); b.ffc_out.free_gpu();
            if (b.nq) cudaFree(b.nq); if (b.nk) cudaFree(b.nk); if (b.naq) cudaFree(b.naq); if (b.nak) cudaFree(b.nak);
        }
        for (auto& b : sng) { b.qkv_mlp.free_gpu(); b.to_out.free_gpu(); if (b.nq) cudaFree(b.nq); if (b.nk) cudaFree(b.nk); }
        cudaFree(d_txt_7680);
        return 1;
    }
    double dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
    const char* qlabel = weight_kind_str(sng[0].qkv_mlp.kind, sng[0].qkv_mlp.bits);

    /* 4. Build 4D RoPE [txt(L_txt) + tgt_img(N_tgt) (+ ref_img(N_tgt) at T=10)] */
    uint32_t N_img = is_edit ? (2u * N_tgt) : N_tgt;
    uint32_t S_tot = L_txt + N_img;
    std::vector<std::vector<float>> coords(S_tot, std::vector<float>(4, 0.0f));
    for (uint32_t l = 0; l < L_txt; ++l) coords[l] = { 0.0f, 0.0f, 0.0f, static_cast<float>(l) };
    for (uint32_t y = 0; y < Hp; ++y) {
        for (uint32_t x = 0; x < Wp; ++x) {
            coords[L_txt + y * Wp + x] = { 0.0f, static_cast<float>(y), static_cast<float>(x), 0.0f };
            if (is_edit) {
                coords[L_txt + N_tgt + y * Wp + x] = { 10.0f, static_cast<float>(y), static_cast<float>(x), 0.0f };
            }
        }
    }
    std::vector<float> h_cos, h_sin;
    host_build_nd_rope(coords, { 32u, 32u, 32u, 32u }, 2000.0, h_cos, h_sin);
    float *d_cos = nullptr, *d_sin = nullptr;
    cudaMalloc(&d_cos, h_cos.size() * 4); cudaMemcpy(d_cos, h_cos.data(), h_cos.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_sin, h_sin.size() * 4); cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice);

    /* 5. Initial Noise Latents + Shifted Euler Flow Schedule */
    DetRng rng(seed);
    std::vector<float> lat(static_cast<size_t>(N_tgt) * 128u);
    rng.fill_randn(lat.data(), lat.size());

    float mu = compute_flux2_empirical_mu(N_tgt, steps);
    std::vector<float> sigmas(steps + 1);
    for (uint32_t i = 0; i < steps; ++i) {
        float raw_s = 1.0f - static_cast<float>(i) * (1.0f - 1.0f / static_cast<float>(steps)) / static_cast<float>(std::max(1u, steps - 1u));
        if (steps == 1u) raw_s = 1.0f;
        float em = std::exp(mu);
        sigmas[i] = em / (em + std::pow(1.0f / raw_s - 1.0f, 1.0f));
    }
    sigmas[steps] = 0.0f;

    /* Persistent scratch buffers for DiT step (pre-allocated once, ZERO per-step malloc/sync!) */
    const uint32_t M_dbl_max = std::max(N_img, L_txt);
    const bool sng_uses_fp8 = DiffGpuCtx::can_fp8_tc(sng[0].qkv_mlp, S_tot);
    const bool out_uses_fp8 = DiffGpuCtx::can_fp8_tc(sng[0].to_out, S_tot);
    float *d_lat_in = nullptr, *d_img = nullptr, *d_txt = nullptr, *d_txt_init = nullptr;
    float *d_all = nullptr, *d_norm_img = nullptr, *d_norm_txt = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_att = nullptr, *d_proj = nullptr;
    float *d_ff2 = nullptr, *d_ff1 = nullptr, *d_sng_proj = nullptr, *d_cat = nullptr;
    float *d_t256 = nullptr, *d_temb = nullptr, *d_tsilu = nullptr, *d_mi = nullptr, *d_mt = nullptr, *d_ms = nullptr, *d_mo = nullptr, *d_vout = nullptr;
    cudaMalloc(&d_lat_in,   static_cast<size_t>(N_img) * 128u * 4);
    cudaMalloc(&d_img,      static_cast<size_t>(N_img) * D * 4);
    cudaMalloc(&d_txt,      static_cast<size_t>(L_txt) * D * 4);
    cudaMalloc(&d_txt_init, static_cast<size_t>(L_txt) * D * 4);
    cudaMalloc(&d_all,      static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_norm_img, static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_norm_txt, static_cast<size_t>(L_txt) * D * 4);
    cudaMalloc(&d_q,        static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_k,        static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_v,        static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_att,      static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_proj,     static_cast<size_t>(S_tot) * D * 4);
    cudaMalloc(&d_ff2,      static_cast<size_t>(M_dbl_max) * (2u * MLP) * 4);
    cudaMalloc(&d_ff1,      static_cast<size_t>(S_tot) * MLP * 4);
    if (!sng_uses_fp8) {
        cudaMalloc(&d_sng_proj, static_cast<size_t>(S_tot) * (3u * D + 2u * MLP) * 4);
    }
    if (!out_uses_fp8) {
        cudaMalloc(&d_cat,      static_cast<size_t>(S_tot) * (D + MLP) * 4);
    }
    cudaMalloc(&d_t256, 256 * 4);
    cudaMalloc(&d_temb, D * 4);
    cudaMalloc(&d_tsilu, D * 4);
    cudaMalloc(&d_mi, 6u * D * 4);
    cudaMalloc(&d_mt, 6u * D * 4);
    cudaMalloc(&d_ms, 3u * D * 4);
    cudaMalloc(&d_mo, 2u * D * 4);
    cudaMalloc(&d_vout, static_cast<size_t>(N_tgt) * 128u * 4);

    /* Upload initial latents & ref latents ONCE; precompute constant text embedding & pre-tune cuBLASLt plans! */
    cudaMemcpy(d_lat_in, lat.data(), lat.size() * 4, cudaMemcpyHostToDevice);
    if (is_edit) {
        cudaMemcpy(d_lat_in + static_cast<size_t>(N_tgt) * 128u, ref_lat_n128.data(), ref_lat_n128.size() * 4, cudaMemcpyHostToDevice);
    }
    ctx.prewarm_linear_shape(x_emb, N_img, d_img);
    ctx.prewarm_linear_shape(ctx_emb, L_txt, d_txt_init);
    ctx.prewarm_linear_shape(dbl[0].to_q, N_img, d_q);
    ctx.prewarm_linear_shape(dbl[0].add_q, L_txt, d_q);
    ctx.prewarm_linear_shape(dbl[0].ff_in, N_img, d_ff2);
    ctx.prewarm_linear_shape(dbl[0].ff_out, N_img, d_proj);
    ctx.prewarm_linear_shape(dbl[0].ffc_in, L_txt, d_ff2);
    ctx.prewarm_linear_shape(dbl[0].ffc_out, L_txt, d_proj);
    ctx.prewarm_linear_shape(sng[0].qkv_mlp, S_tot, d_sng_proj);
    ctx.prewarm_linear_shape(sng[0].to_out, S_tot, d_proj);
    ctx.prewarm_linear_shape(proj_out, N_tgt, d_vout);
    ctx.invalidate_x_cache();
    ctx.linear(ctx_emb, d_txt_7680, d_txt_init, L_txt);
    cudaDeviceSynchronize();

    auto td0 = std::chrono::steady_clock::now();
    for (uint32_t st_i = 0; st_i < steps; ++st_i) {
        float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
        run_timestep_sinusoidal_256(d_t256, sig * 1000.0f);
        ctx.linear(t_lin1, d_t256, d_temb, 1u);
        run_unary_act(d_temb, D, 0u);
        ctx.linear(t_lin2, d_temb, d_tsilu, 1u);
        cudaMemcpyAsync(d_temb, d_tsilu, D * 4, cudaMemcpyDeviceToDevice, 0);
        run_unary_act(d_tsilu, D, 0u);

        ctx.linear(mod_img, d_tsilu, d_mi, 1u);
        ctx.linear(mod_txt, d_tsilu, d_mt, 1u);
        ctx.linear(mod_sng, d_tsilu, d_ms, 1u);
        ctx.linear(norm_out_lin, d_tsilu, d_mo, 1u);

        ctx.linear(x_emb, d_lat_in, d_img, N_img);
        cudaMemcpyAsync(d_txt, d_txt_init, static_cast<size_t>(L_txt) * D * 4, cudaMemcpyDeviceToDevice, 0);

        /* 5 Double-Stream Blocks (txt first [0..L_txt-1], img second [L_txt..S_tot-1]) */
        for (uint32_t bi = 0; bi < 5u; ++bi) {
            const auto& b = dbl[bi];
            run_layernorm_mod(d_img, nullptr, nullptr, d_mi + D, d_mi + 0, d_norm_img, N_img, D, 1e-6f);
            run_layernorm_mod(d_txt, nullptr, nullptr, d_mt + D, d_mt + 0, d_norm_txt, L_txt, D, 1e-6f);

            ctx.linear(b.add_q, d_norm_txt, d_q, L_txt, /*reuse_x=*/false);
            ctx.linear(b.add_k, d_norm_txt, d_k, L_txt, /*reuse_x=*/true);
            ctx.linear(b.add_v, d_norm_txt, d_v, L_txt, /*reuse_x=*/true);
            run_head_rmsnorm_rope_pairs(d_q, b.naq, d_cos, d_sin, L_txt, NH, HD, 1e-6f);
            run_head_rmsnorm_rope_pairs(d_k, b.nak, d_cos, d_sin, L_txt, NH, HD, 1e-6f);

            float *d_qi = d_q + static_cast<size_t>(L_txt) * D;
            float *d_ki = d_k + static_cast<size_t>(L_txt) * D;
            float *d_vi = d_v + static_cast<size_t>(L_txt) * D;
            const size_t rope_img_off = static_cast<size_t>(L_txt) * (HD >> 1u);
            ctx.linear(b.to_q, d_norm_img, d_qi, N_img, /*reuse_x=*/false);
            ctx.linear(b.to_k, d_norm_img, d_ki, N_img, /*reuse_x=*/true);
            ctx.linear(b.to_v, d_norm_img, d_vi, N_img, /*reuse_x=*/true);
            run_head_rmsnorm_rope_pairs(d_qi, b.nq, d_cos + rope_img_off, d_sin + rope_img_off, N_img, NH, HD, 1e-6f);
            run_head_rmsnorm_rope_pairs(d_ki, b.nk, d_cos + rope_img_off, d_sin + rope_img_off, N_img, NH, HD, 1e-6f);

            run_sdpa_general(d_q, d_k, d_v, d_att, S_tot, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u);

            ctx.linear(b.to_add_out, d_att, d_proj, L_txt);
            run_residual_gated(d_txt, d_proj, d_mt + 2u * D, L_txt, D);

            ctx.linear(b.to_out, d_att + static_cast<size_t>(L_txt) * D, d_proj, N_img);
            run_residual_gated(d_img, d_proj, d_mi + 2u * D, N_img, D);

            run_layernorm_mod(d_img, nullptr, nullptr, d_mi + 4u * D, d_mi + 3u * D, d_norm_img, N_img, D, 1e-6f);
            ctx.linear(b.ff_in, d_norm_img, d_ff2, N_img);
            run_flux2_swiglu_split(d_ff2, d_ff1, N_img, MLP);
            ctx.linear(b.ff_out, d_ff1, d_proj, N_img);
            run_residual_gated(d_img, d_proj, d_mi + 5u * D, N_img, D);

            run_layernorm_mod(d_txt, nullptr, nullptr, d_mt + 4u * D, d_mt + 3u * D, d_norm_txt, L_txt, D, 1e-6f);
            ctx.linear(b.ffc_in, d_norm_txt, d_ff2, L_txt);
            run_flux2_swiglu_split(d_ff2, d_ff1, L_txt, MLP);
            ctx.linear(b.ffc_out, d_ff1, d_proj, L_txt);
            run_residual_gated(d_txt, d_proj, d_mt + 5u * D, L_txt, D);
        }

        /* Concatenate [txt, img] -> d_all [S_tot, D] for 20 Single-Stream Blocks */
        cudaMemcpyAsync(d_all, d_txt, static_cast<size_t>(L_txt) * D * 4, cudaMemcpyDeviceToDevice, 0);
        cudaMemcpyAsync(d_all + static_cast<size_t>(L_txt) * D, d_img, static_cast<size_t>(N_img) * D * 4, cudaMemcpyDeviceToDevice, 0);

        for (uint32_t bi = 0; bi < 20u; ++bi) {
            const auto& b = sng[bi];
            run_layernorm_mod(d_all, nullptr, nullptr, d_ms + D, d_ms + 0, d_norm_img, S_tot, D, 1e-6f);
            ctx.linear_flux2_sng_split_swiglu(b.qkv_mlp, d_norm_img, d_q, d_k, d_v, d_ff1, d_sng_proj, S_tot, D, MLP);

            run_head_rmsnorm_rope_pairs(d_q, b.nq, d_cos, d_sin, S_tot, NH, HD, 1e-6f);
            run_head_rmsnorm_rope_pairs(d_k, b.nk, d_cos, d_sin, S_tot, NH, HD, 1e-6f);
            run_sdpa_general(d_q, d_k, d_v, d_att, S_tot, S_tot, S_tot, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u);

            ctx.linear_concat_fp8_or_f32(b.to_out, d_att, D, d_ff1, MLP, d_proj, d_cat, S_tot);
            run_residual_gated(d_all, d_proj, d_ms + 2u * D, S_tot, D);
        }

        /* AdaLayerNormContinuous: chunk(norm_out.linear(silu(temb)), 2) -> (scale, shift)! */
        const float* d_tgt_out = d_all + static_cast<size_t>(L_txt) * D;
        run_layernorm_mod(d_tgt_out, nullptr, nullptr, d_mo + 0, d_mo + D, d_norm_img, N_tgt, D, 1e-6f);
        ctx.linear(proj_out, d_norm_img, d_vout, N_tgt);
        run_euler_step(d_lat_in, d_vout, sig_nxt - sig, static_cast<size_t>(N_tgt) * 128u);
    }
    cudaDeviceSynchronize();
    double dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    cudaMemcpy(lat.data(), d_lat_in, lat.size() * 4, cudaMemcpyDeviceToHost);

    /* Free DiT GPU memory & large DiT scratch before VAE decode */
    x_emb.free_gpu(); ctx_emb.free_gpu(); t_lin1.free_gpu(); t_lin2.free_gpu();
    mod_img.free_gpu(); mod_txt.free_gpu(); mod_sng.free_gpu(); norm_out_lin.free_gpu(); proj_out.free_gpu();
    for (auto& b : dbl) {
        b.to_q.free_gpu(); b.to_k.free_gpu(); b.to_v.free_gpu(); b.to_out.free_gpu();
        b.add_q.free_gpu(); b.add_k.free_gpu(); b.add_v.free_gpu(); b.to_add_out.free_gpu();
        b.ff_in.free_gpu(); b.ff_out.free_gpu(); b.ffc_in.free_gpu(); b.ffc_out.free_gpu();
        cudaFree(b.nq); cudaFree(b.nk); cudaFree(b.naq); cudaFree(b.nak);
    }
    for (auto& b : sng) { b.qkv_mlp.free_gpu(); b.to_out.free_gpu(); cudaFree(b.nq); cudaFree(b.nk); }
    cudaFree(d_txt_7680); cudaFree(d_cos); cudaFree(d_sin);
    cudaFree(d_lat_in); cudaFree(d_img); cudaFree(d_txt); cudaFree(d_txt_init);
    cudaFree(d_all); cudaFree(d_norm_img); cudaFree(d_norm_txt);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_att); cudaFree(d_proj);
    cudaFree(d_ff2); cudaFree(d_ff1); if (d_sng_proj) cudaFree(d_sng_proj); if (d_cat) cudaFree(d_cat);
    cudaFree(d_t256); cudaFree(d_temb); cudaFree(d_tsilu); cudaFree(d_mi); cudaFree(d_mt); cudaFree(d_ms); cudaFree(d_mo); cudaFree(d_vout);
    ctx.release_dit_scratch();

    std::vector<float> out_rgb;
    double vae_dec_ms = 0.0;
    bool vae_used_tiled = false;
    size_t vae_peak_scratch = 0;
    if (!run_flux2_vae_decode(ctx, vae_path, lat, H_img, W_img, out_rgb, vae_dec_ms, vae_tcfg, &vae_used_tiled, &vae_peak_scratch)) {
        std::fprintf(stderr, "FLUX.2 VAE decode failed\n");
        return 1;
    }

    /* Compute finite/mean/std/edit-delta statistics & write output */
    double sum = 0.0, sq = 0.0, edit_l1 = 0.0;
    size_t finite_cnt = 0;
    for (size_t i = 0; i < out_rgb.size(); ++i) {
        float v = out_rgb[i];
        if (std::isfinite(v)) ++finite_cnt;
        sum += v;
        sq += static_cast<double>(v) * v;
        if (is_edit) edit_l1 += std::fabs(v - ref_rgb[i]);
    }
    double mean = sum / static_cast<double>(out_rgb.size());
    double stdv = std::sqrt(std::max(0.0, sq / static_cast<double>(out_rgb.size()) - mean * mean));
    double edit_mae = is_edit ? (edit_l1 / static_cast<double>(out_rgb.size())) : 0.0;

    if (!out_path.empty()) {
        if (ends_with_png(out_path)) {
            write_rgb_png(out_path, out_rgb, H_img, W_img);
        } else if (ends_with_ppm(out_path)) {
            write_rgb_ppm(out_path, out_rgb, H_img, W_img);
        } else {
            FILE* f = std::fopen(out_path.c_str(), "wb");
            if (f) { std::fwrite(out_rgb.data(), 4, out_rgb.size(), f); std::fclose(f); }
        }
    }

    std::printf("DIFF_RESULT engine=CUDA pipeline=flux2 mode=%s quant=%s res=%ux%u steps=%u wt=%.2fGB te_ms=%.1f dit_load_ms=%.1f dit_ms=%.1f (%.1fms/step) vae_enc_ms=%.1f vae_dec_ms=%.1f vae_tiled=%u vae_scratch_mb=%.1f finite=%zu/%zu rgb_mean=%.4f rgb_std=%.4f edit_mae=%.4f\n",
                mode.c_str(), qlabel, W_img, H_img, steps, static_cast<double>(dit_bytes) / (1024.0 * 1024.0 * 1024.0),
                te_ms, dit_load_ms, dit_ms, dit_ms / std::max(1u, steps), vae_enc_ms, vae_dec_ms,
                vae_used_tiled ? 1u : 0u, static_cast<double>(vae_peak_scratch) / (1024.0 * 1024.0),
                finite_cnt, out_rgb.size(), mean, stdv, edit_mae);
    return (finite_cnt == out_rgb.size() && stdv > 0.01) ? 0 : 2;
}

/* ============================================================================
 * 8. Pipeline 2: Wan 2.1 T2V 1.3B (UMT5-XXL FP8 + WanDiT + WanVAE3D)
 * ============================================================================ */
static uint32_t t5_rel_bucket_bidir(int32_t rel_pos) {
    uint32_t num_buckets = 16u; /* 32 // 2 */
    uint32_t ret = (rel_pos > 0) ? num_buckets : 0u;
    uint32_t rp = static_cast<uint32_t>(std::abs(rel_pos));
    uint32_t max_exact = 8u; /* 16 // 2 */
    if (rp < max_exact) return ret + rp;
    double lr = std::log(static_cast<double>(rp) / static_cast<double>(max_exact)) /
                std::log(128.0 / static_cast<double>(max_exact)) * static_cast<double>(num_buckets - max_exact);
    uint32_t b = max_exact + static_cast<uint32_t>(lr);
    if (b >= num_buckets) b = num_buckets - 1u;
    return ret + b;
}

static bool run_umt5_xxl_encoder(
    DiffGpuCtx& ctx, const std::string& t5_path, const std::vector<int32_t>& valid_ids,
    uint32_t L_txt, float* d_ctx_4096, double& te_ms)
{
    auto t0 = std::chrono::steady_clock::now();
    cudaMemset(d_ctx_4096, 0, static_cast<size_t>(L_txt) * 4096u * 4);
    if (t5_path.empty()) {
        /* Deterministic structured prompt embedding fallback if --text-encoder omitted */
        DetRng crng(1337ULL + (valid_ids.empty() ? 0ULL : static_cast<uint64_t>(valid_ids[0])));
        uint32_t nv = std::min<uint32_t>(L_txt, std::max<uint32_t>(8u, static_cast<uint32_t>(valid_ids.size())));
        std::vector<float> h(static_cast<size_t>(nv) * 4096u);
        crng.fill_randn(h.data(), h.size());
        for (auto& v : h) v *= 0.15f;
        cudaMemcpy(d_ctx_4096, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        te_ms = 0.1;
        return true;
    }
    SafetensorStore st;
    if (!st.index_path(t5_path)) return false;
    const uint32_t V = 256384u, H = 4096u, NH = 64u, HD = 64u, FF = 10240u;
    uint32_t S = std::min<uint32_t>(L_txt, std::max<uint32_t>(1u, static_cast<uint32_t>(valid_ids.size())));
    size_t tb = 0;

    /* Read only the S needed rows of token_embedding.weight [256384, 4096] directly from disk! */
    const TensorEntry* te_emb = st.get("token_embedding.weight");
    if (!te_emb) te_emb = st.get("shared.weight");
    if (!te_emb) return false;
    std::vector<float> h_x(static_cast<size_t>(S) * H, 0.0f);
    {
        int fd = open(te_emb->file.c_str(), O_RDONLY);
        if (fd < 0) return false;
        size_t elem_sz = (te_emb->dtype == "F32") ? 4u : 2u;
        std::vector<uint8_t> row_raw(H * elem_sz);
        for (uint32_t m = 0; m < S; ++m) {
            uint32_t id = static_cast<uint32_t>(std::max(0, std::min<int32_t>(static_cast<int32_t>(V - 1u), valid_ids[m])));
            uint64_t roff = te_emb->off + static_cast<uint64_t>(id) * H * elem_sz;
            if (pread(fd, row_raw.data(), row_raw.size(), static_cast<off_t>(roff)) != static_cast<ssize_t>(row_raw.size())) {
                close(fd); return false;
            }
            for (uint32_t c = 0; c < H; ++c) h_x[static_cast<size_t>(m) * H + c] = host_elem_to_f32(row_raw.data(), te_emb->dtype, c);
        }
        close(fd);
    }

    float *d_x = nullptr, *d_n = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_att = nullptr;
    float *d_o = nullptr, *d_g = nullptr, *d_u = nullptr, *d_rb = nullptr;
    cudaMalloc(&d_x,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_n,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_q,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_k,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_v,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_att, static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_o,   static_cast<size_t>(S) * H * 4);
    cudaMalloc(&d_g,   static_cast<size_t>(S) * FF * 4);
    cudaMalloc(&d_u,   static_cast<size_t>(S) * FF * 4);
    cudaMalloc(&d_rb,  static_cast<size_t>(S) * S * NH * 4);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice);

    for (uint32_t li = 0; li < 24u; ++li) {
        std::string bp = "blocks." + std::to_string(li);
        float *n1 = nullptr, *n2 = nullptr, *pe = nullptr;
        bool ok = load_vec_f32_gpu(st, bp + ".norm1.weight", &n1, tb) &&
                  load_vec_f32_gpu(st, bp + ".norm2.weight", &n2, tb);
        load_vec_f32_gpu(st, bp + ".pos_embedding.embedding.weight", &pe, tb);
        if (pe) {
            std::vector<float> h_pe(32u * NH), h_rb(static_cast<size_t>(S) * S * NH);
            cudaMemcpy(h_pe.data(), pe, 32u * NH * 4, cudaMemcpyDeviceToHost);
            for (uint32_t q = 0; q < S; ++q) {
                for (uint32_t k = 0; k < S; ++k) {
                    uint32_t bkt = t5_rel_bucket_bidir(static_cast<int32_t>(k) - static_cast<int32_t>(q));
                    std::memcpy(&h_rb[(static_cast<size_t>(q) * S + k) * NH], &h_pe[bkt * NH], NH * 4);
                }
            }
            cudaMemcpy(d_rb, h_rb.data(), h_rb.size() * 4, cudaMemcpyHostToDevice);
        }

        DiffLinear q_l, k_l, v_l, o_l, g_l, u_l, d_l;
        ok = ok &&
             load_diff_linear(st, bp + ".attn.q", H, H, q_l, tb) &&
             load_diff_linear(st, bp + ".attn.k", H, H, k_l, tb) &&
             load_diff_linear(st, bp + ".attn.v", H, H, v_l, tb) &&
             load_diff_linear(st, bp + ".attn.o", H, H, o_l, tb) &&
             load_diff_linear(st, bp + ".ffn.gate.0", FF, H, g_l, tb) &&
             load_diff_linear(st, bp + ".ffn.fc1",    FF, H, u_l, tb) &&
             load_diff_linear(st, bp + ".ffn.fc2",    H, FF, d_l, tb);
        if (!ok) {
            std::fprintf(stderr, "UMT5 encoder missing weight tensor in %s (block %u)\n", t5_path.c_str(), li);
            if (n1) cudaFree(n1); if (n2) cudaFree(n2); if (pe) cudaFree(pe);
            q_l.free_gpu(); k_l.free_gpu(); v_l.free_gpu(); o_l.free_gpu();
            g_l.free_gpu(); u_l.free_gpu(); d_l.free_gpu();
            cudaFree(d_x); cudaFree(d_n); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_att);
            cudaFree(d_o); cudaFree(d_g); cudaFree(d_u); cudaFree(d_rb);
            return false;
        }

        run_rmsnorm_rows(d_x, n1, d_n, S, H, 1e-6f);
        ctx.linear(q_l, d_n, d_q, S);
        ctx.linear(k_l, d_n, d_k, S);
        ctx.linear(v_l, d_n, d_v, S);
        /* Note: UMT5 scaling = 1.0f! */
        run_sdpa_general(d_q, d_k, d_v, d_att, S, S, S, NH, NH, HD, 1.0f, 0u, d_rb);
        ctx.linear(o_l, d_att, d_o, S);
        run_residual_gated(d_x, d_o, nullptr, S, H);

        run_rmsnorm_rows(d_x, n2, d_n, S, H, 1e-6f);
        ctx.linear(g_l, d_n, d_g, S);
        ctx.linear(u_l, d_n, d_u, S);
        run_elem_act_pair(d_g, d_u, d_g, static_cast<size_t>(S) * FF, 1u);
        ctx.linear(d_l, d_g, d_o, S);
        run_residual_gated(d_x, d_o, nullptr, S, H);

        cudaFree(n1); cudaFree(n2); if (pe) cudaFree(pe);
        q_l.free_gpu(); k_l.free_gpu(); v_l.free_gpu(); o_l.free_gpu();
        g_l.free_gpu(); u_l.free_gpu(); d_l.free_gpu();
    }
    float* fn = nullptr;
    load_vec_f32_gpu(st, "norm.weight", &fn, tb);
    run_rmsnorm_rows(d_x, fn, d_ctx_4096, S, H, 1e-6f); /* rows S..L_txt-1 stay 0.0f per WanPipeline! */
    if (fn) cudaFree(fn);
    cudaFree(d_x); cudaFree(d_n); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_att);
    cudaFree(d_o); cudaFree(d_g); cudaFree(d_u); cudaFree(d_rb);
    cudaDeviceSynchronize();
    te_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

struct WanResBlock3dWeights {
    uint32_t c_in = 0, c_out = 0;
    float *g1 = nullptr, *g2 = nullptr;
    DiffConv3d c1, c2, sc;
    bool has_sc = false;

    bool load(const SafetensorStore& st, const std::string& p, size_t& tb) {
        free_gpu();
        bool ok = load_conv3d(st, p + ".residual.2", c1, tb) &&
                  load_conv3d(st, p + ".residual.6", c2, tb) &&
                  load_vec_f32_gpu(st, p + ".residual.0.gamma", &g1, tb) &&
                  load_vec_f32_gpu(st, p + ".residual.3.gamma", &g2, tb);
        if (!ok) { free_gpu(); return false; }
        c_in = c1.C_in;
        c_out = c2.C_out;
        if (st.has(p + ".shortcut.weight")) {
            has_sc = load_conv3d(st, p + ".shortcut", sc, tb);
            if (!has_sc) { free_gpu(); return false; }
        }
        return true;
    }
    void free_gpu() {
        c1.lin.free_gpu();
        c2.lin.free_gpu();
        sc.lin.free_gpu();
        if (g1) cudaFree(g1);
        if (g2) cudaFree(g2);
        g1 = g2 = nullptr;
        has_sc = false;
    }
    ~WanResBlock3dWeights() { free_gpu(); }
};

struct WanUpLayerWeights {
    bool is_resblock = false;
    WanResBlock3dWeights rb;
    bool has_time_conv = false;
    DiffConv3d time_conv;
    DiffConv2d resample2d;

    void free_gpu() {
        rb.free_gpu();
        time_conv.lin.free_gpu();
        resample2d.lin.free_gpu();
        is_resblock = false;
        has_time_conv = false;
    }
    ~WanUpLayerWeights() { free_gpu(); }
};

struct WanVae3dDecoderWeights {
    DiffConv3d conv2, dec_conv1;
    WanResBlock3dWeights mid_rb0, mid_rb2;
    float* mid_attn_gamma = nullptr;
    DiffConv2d mid_qkv, mid_proj;
    std::vector<WanUpLayerWeights> upsamples;
    float* head_gamma = nullptr;
    DiffConv3d head_conv;
    size_t wt_bytes = 0;

    bool load(const SafetensorStore& st) {
        free_gpu();
        wt_bytes = 0;
        bool ok = load_conv3d(st, "conv2", conv2, wt_bytes) &&
                  load_conv3d(st, "decoder.conv1", dec_conv1, wt_bytes) &&
                  mid_rb0.load(st, "decoder.middle.0", wt_bytes) &&
                  load_vec_f32_gpu(st, "decoder.middle.1.norm.gamma", &mid_attn_gamma, wt_bytes) &&
                  load_conv2d(st, "decoder.middle.1.to_qkv", mid_qkv, wt_bytes) &&
                  load_conv2d(st, "decoder.middle.1.proj",   mid_proj, wt_bytes) &&
                  mid_rb2.load(st, "decoder.middle.2", wt_bytes) &&
                  load_vec_f32_gpu(st, "decoder.head.0.gamma", &head_gamma, wt_bytes) &&
                  load_conv3d(st, "decoder.head.2", head_conv, wt_bytes);
        if (!ok) { free_gpu(); return false; }
        upsamples.clear();
        upsamples.reserve(16u);
        for (uint32_t ui = 0u; ui < 15u; ++ui) {
            const std::string up = "decoder.upsamples." + std::to_string(ui);
            if (st.has(up + ".residual.2.weight")) {
                upsamples.emplace_back();
                auto& ul = upsamples.back();
                ul.is_resblock = true;
                if (!ul.rb.load(st, up, wt_bytes)) { free_gpu(); return false; }
            } else if (st.has(up + ".resample.1.weight")) {
                upsamples.emplace_back();
                auto& ul = upsamples.back();
                ul.is_resblock = false;
                if (st.has(up + ".time_conv.weight")) {
                    ul.has_time_conv = true;
                    if (!load_conv3d(st, up + ".time_conv", ul.time_conv, wt_bytes)) { free_gpu(); return false; }
                }
                if (!load_conv2d(st, up + ".resample.1", ul.resample2d, wt_bytes)) { free_gpu(); return false; }
            }
        }
        return !upsamples.empty();
    }
    void free_gpu() {
        conv2.lin.free_gpu();
        dec_conv1.lin.free_gpu();
        mid_rb0.free_gpu();
        mid_rb2.free_gpu();
        if (mid_attn_gamma) cudaFree(mid_attn_gamma);
        mid_attn_gamma = nullptr;
        mid_qkv.lin.free_gpu();
        mid_proj.lin.free_gpu();
        upsamples.clear();
        if (head_gamma) cudaFree(head_gamma);
        head_gamma = nullptr;
        head_conv.lin.free_gpu();
    }
    ~WanVae3dDecoderWeights() { free_gpu(); }
};

struct WanVae3dTileCfg {
    int tiled_mode = 0;         /* 0 = auto, 1 = force tiled, -1 = force untiled */
    uint32_t tile_lat = 28u;    /* spatial latent tile size (28 lat = 224 px) */
    uint32_t overlap_lat = 12u; /* spatial latent halo overlap (12 lat = 96 px) */
    uint32_t t_chunk_lat = 1u;  /* latent temporal chunk size after frame 0 (1 lat = 4 output frames) */
    bool global_mid = true;     /* run Phase-1 mid_block globally (1 latent frame at a time) for bit-exact mid_attn */
};

struct WanVae3dMemAudit {
    uint32_t T_out = 0, H_out = 0, W_out = 0;
    uint32_t th_lat = 0, tw_lat = 0, t_chunk_lat = 0;
    uint32_t n_tiles_y = 0, n_tiles_x = 0;
    size_t untiled_peak_bytes = 0;
    size_t phase1_peak_bytes = 0;
    size_t phase2_act_bytes = 0;
    size_t phase2_cache_bytes = 0;
    size_t phase2_conv_bytes = 0;
    size_t out_acc_bytes = 0;
    size_t tiled_scratch_only_bytes = 0;
    size_t tiled_total_gpu_bytes = 0;
};

/* Odd-safe 3D VAE latent tile start generator (supports any integer total_lat, including odd dims e.g. 35, 43). */
static std::vector<uint32_t> compute_vae3d_tile_starts(uint32_t total_lat, uint32_t tile_lat, uint32_t overlap_lat) {
    if (tile_lat == 0u || total_lat <= tile_lat) return { 0u };
    const uint32_t eff_ov = std::min(overlap_lat, tile_lat / 2u);
    const uint32_t stride = std::max<uint32_t>(1u, tile_lat - eff_ov);
    const uint32_t span = total_lat - tile_lat;
    const uint32_t n_intervals = (span + stride - 1u) / stride;
    std::vector<uint32_t> starts;
    starts.reserve(n_intervals + 1u);
    for (uint32_t i = 0u; i <= n_intervals; ++i) {
        uint32_t s = (i == n_intervals) ? span : ((i * span) / n_intervals);
        if (!starts.empty() && s <= starts.back()) continue;
        if (s > span) s = span;
        starts.push_back(s);
    }
    if (starts.back() != span) starts.push_back(span);
    return starts;
}

/* Smooth trimmed raised-cosine (Hann) 1D feathering weights for 3D VAE spatial tiling. */
static std::vector<float> build_vae3d_tile_1d_weights(
    const std::vector<uint32_t>& starts, size_t idx, uint32_t tile_lat, uint32_t scale)
{
    const uint32_t len = tile_lat * scale;
    std::vector<float> w(len, 1.0f);
    constexpr float kPi = 3.14159265358979323846f;
    if (idx > 0u) {
        const uint32_t ov_lat = (starts[idx - 1u] + tile_lat > starts[idx])
            ? (starts[idx - 1u] + tile_lat - starts[idx]) : 0u;
        const uint32_t ov = std::min(len, ov_lat * scale);
        if (ov > 0u) {
            const uint32_t trim = std::min<uint32_t>(ov / 4u, 4u * scale);
            const uint32_t ramp = (ov > 2u * trim) ? (ov - 2u * trim) : ov;
            for (uint32_t i = 0u; i < ov; ++i) {
                float wi = 1.0f;
                if (i < trim) {
                    wi = 0.0f;
                } else if (i < trim + ramp) {
                    const float u = (static_cast<float>(i - trim) + 0.5f) / static_cast<float>(ramp);
                    wi = 0.5f - 0.5f * std::cos(kPi * u);
                }
                w[i] *= wi;
            }
        }
    }
    if (idx + 1u < starts.size()) {
        const uint32_t ov_lat = (starts[idx] + tile_lat > starts[idx + 1u])
            ? (starts[idx] + tile_lat - starts[idx + 1u]) : 0u;
        const uint32_t ov = std::min(len, ov_lat * scale);
        if (ov > 0u) {
            const uint32_t trim = std::min<uint32_t>(ov / 4u, 4u * scale);
            const uint32_t ramp = (ov > 2u * trim) ? (ov - 2u * trim) : ov;
            for (uint32_t d = 0u; d < ov; ++d) {
                float wi = 1.0f;
                if (d < trim) {
                    wi = 0.0f;
                } else if (d < trim + ramp) {
                    const float u = (static_cast<float>(d - trim) + 0.5f) / static_cast<float>(ramp);
                    wi = 0.5f - 0.5f * std::cos(kPi * u);
                }
                w[len - 1u - d] *= wi;
            }
        }
    }
    return w;
}

/* Exact GPU memory budget audit for Wan 2.1 / 2.2 3D VAE (default base_dim = 96 -> channels 384/192/96). */
static WanVae3dMemAudit audit_wan_tiled_3d_vae_mem(
    uint32_t T_lat, uint32_t H_lat, uint32_t W_lat,
    const WanVae3dTileCfg& cfg = WanVae3dTileCfg{}, uint32_t base_dim = 96u)
{
    WanVae3dMemAudit a{};
    const uint32_t T_out = (T_lat > 1u) ? (1u + 4u * (T_lat - 1u)) : 1u;
    const uint32_t H_out = H_lat * 8u;
    const uint32_t W_out = W_lat * 8u;
    a.T_out = T_out; a.H_out = H_out; a.W_out = W_out;

    const uint32_t c0 = base_dim * 4u; /* 384 */
    const uint32_t c1 = base_dim * 4u; /* 384 */
    const uint32_t c2 = base_dim * 2u; /* 192 */
    const uint32_t c3 = base_dim;      /* 96  */

    /* Untiled baseline (4 ping-pong FP32 activation volumes) */
    const size_t untiled_max_el = std::max(
        static_cast<size_t>(c0) * T_out * (H_lat * 4u) * (W_lat * 4u),
        static_cast<size_t>(c2) * T_out * H_out * W_out);
    a.untiled_peak_bytes = 4ULL * untiled_max_el * sizeof(float);

    const bool use_tiled = (cfg.tiled_mode > 0) ||
                           (cfg.tiled_mode == 0 && (T_lat > 2u || H_lat > cfg.tile_lat || W_lat > cfg.tile_lat));
    const uint32_t th = use_tiled ? std::min(H_lat, std::max<uint32_t>(8u, cfg.tile_lat)) : H_lat;
    const uint32_t tw = use_tiled ? std::min(W_lat, std::max<uint32_t>(8u, cfg.tile_lat)) : W_lat;
    const uint32_t tc = use_tiled ? std::max<uint32_t>(1u, std::min(T_lat, cfg.t_chunk_lat)) : T_lat;
    const auto ys = use_tiled ? compute_vae3d_tile_starts(H_lat, th, cfg.overlap_lat) : std::vector<uint32_t>{ 0u };
    const auto xs = use_tiled ? compute_vae3d_tile_starts(W_lat, tw, cfg.overlap_lat) : std::vector<uint32_t>{ 0u };
    a.th_lat = th; a.tw_lat = tw; a.t_chunk_lat = tc;
    a.n_tiles_y = static_cast<uint32_t>(ys.size());
    a.n_tiles_x = static_cast<uint32_t>(xs.size());

    const uint32_t t_s0 = tc;
    const uint32_t t_s1 = (T_lat > 1u) ? (use_tiled ? (2u * tc) : (1u + 2u * (T_lat - 1u))) : 1u;
    const uint32_t t_s2 = (T_lat > 1u) ? (use_tiled ? (4u * tc) : T_out) : 1u;
    const size_t max_tile_el = std::max({
        static_cast<size_t>(c0) * t_s0 * th * tw,
        static_cast<size_t>(c1) * t_s1 * (th * 2u) * (tw * 2u),
        static_cast<size_t>(c2) * t_s2 * (th * 4u) * (tw * 4u),
        static_cast<size_t>(c3) * t_s2 * (th * 8u) * (tw * 8u)
    });
    a.phase2_act_bytes = 4ULL * max_tile_el * sizeof(float);

    /* Phase-2 2-frame causal ring caches across all upsample stages + head */
    size_t c_bytes = 0;
    if (use_tiled && T_lat > 1u) {
        c_bytes += 7ULL * c0 * 2ULL * th * tw * sizeof(float);
        c_bytes += (1ULL * c2 + 6ULL * c1) * 2ULL * (th * 2u) * (tw * 2u) * sizeof(float);
        c_bytes += 6ULL * c2 * 2ULL * (th * 4u) * (tw * 4u) * sizeof(float);
        c_bytes += 7ULL * c3 * 2ULL * (th * 8u) * (tw * 8u) * sizeof(float);
    }
    a.phase2_cache_bytes = c_bytes;

    /* BF16 im2col (TILE_M=2048, K_max = c0 * 27) + conv_tile (2048 * 2*c0) + cuBLASLt ws (32 MiB) */
    const size_t k_max = static_cast<size_t>(c0) * 27u;
    const size_t x_bf16_b = std::max<size_t>(2048ULL * k_max, 4096ULL * 4608ULL) * sizeof(__nv_bfloat16);
    const size_t conv_tile_b = std::max<size_t>(2048ULL * (2u * c0), 8192ULL * 512ULL) * sizeof(float);
    a.phase2_conv_bytes = x_bf16_b + conv_tile_b + (32ULL << 20);

    /* Phase-1 global mid_block (1 latent frame at a time) */
    const size_t p1_frame_el = static_cast<size_t>(c0) * H_lat * W_lat;
    const size_t p1_act = 4ULL * p1_frame_el * sizeof(float) + 9ULL * p1_frame_el * sizeof(float);
    const size_t p1_cache = (16ULL + 4ULL * c0) * 2ULL * H_lat * W_lat * sizeof(float);
    a.phase1_peak_bytes = p1_act + p1_cache + a.phase2_conv_bytes;

    /* GPU 3D output blend accumulator [3, T_out, H_out, W_out] + 2D spatial weight map [H_out, W_out] */
    a.out_acc_bytes = (3ULL * T_out * H_out * W_out + static_cast<size_t>(H_out) * W_out) * sizeof(float);
    a.tiled_scratch_only_bytes = std::max(a.phase1_peak_bytes, a.phase2_act_bytes + a.phase2_cache_bytes + a.phase2_conv_bytes);
    a.tiled_total_gpu_bytes = std::max(a.phase1_peak_bytes, a.phase2_act_bytes + a.phase2_cache_bytes + a.phase2_conv_bytes + a.out_acc_bytes);
    return a;
}

static void run_wan_resblock3d_cached(
    DiffGpuCtx& ctx, const WanResBlock3dWeights& rb,
    const float* d_x, float* d_y, float* d_t1, float* d_t2,
    uint32_t& C_cur, uint32_t T, uint32_t H, uint32_t W,
    CausalConv3dCache* c1_cache, CausalConv3dCache* c2_cache, CausalConv3dCache* sc_cache)
{
    const size_t S = static_cast<size_t>(T) * H * W;
    run_diff_rmsnorm3d_silu(d_x, rb.g1, d_t1, rb.c1.C_in, S, 1u);
    run_causal_conv3d_cached(ctx, rb.c1, d_t1, d_t2, T, H, W, 1, 1, 0u, c1_cache);
    run_diff_rmsnorm3d_silu(d_t2, rb.g2, d_t1, rb.c2.C_in, S, 1u);
    run_causal_conv3d_cached(ctx, rb.c2, d_t1, d_t2, T, H, W, 1, 1, 0u, c2_cache);
    if (rb.has_sc) {
        run_causal_conv3d_cached(ctx, rb.sc, d_x, d_y, T, H, W, 0, 0, 0u, sc_cache);
    } else {
        cudaMemcpyAsync(d_y, d_x, static_cast<size_t>(rb.c_out) * S * sizeof(float), cudaMemcpyDeviceToDevice, 0);
    }
    run_residual_gated(d_y, d_t2, nullptr, rb.c_out, static_cast<uint32_t>(S));
    C_cur = rb.c_out;
}

struct WanMidAttnScratch {
    float *d_fr = nullptr, *d_fn = nullptr, *d_qkv = nullptr, *d_qkv_t = nullptr, *d_att = nullptr;
    size_t cap_hw = 0;
    size_t alloc_bytes = 0;

    bool ensure(uint32_t C, uint32_t HW) {
        const size_t need = static_cast<size_t>(C) * HW;
        if (need <= cap_hw) return true;
        free_gpu();
        const size_t b1 = need * sizeof(float);
        const size_t b3 = 3ULL * b1;
        if (cudaMalloc(&d_fr, b1) != cudaSuccess ||
            cudaMalloc(&d_fn, b1) != cudaSuccess ||
            cudaMalloc(&d_qkv, b3) != cudaSuccess ||
            cudaMalloc(&d_qkv_t, b3) != cudaSuccess ||
            cudaMalloc(&d_att, b1) != cudaSuccess) {
            free_gpu();
            return false;
        }
        cap_hw = need;
        alloc_bytes = 3ULL * b1 + 2ULL * b3;
        return true;
    }
    void free_gpu() {
        if (d_fr) cudaFree(d_fr);
        if (d_fn) cudaFree(d_fn);
        if (d_qkv) cudaFree(d_qkv);
        if (d_qkv_t) cudaFree(d_qkv_t);
        if (d_att) cudaFree(d_att);
        d_fr = d_fn = d_qkv = d_qkv_t = d_att = nullptr;
        cap_hw = 0;
        alloc_bytes = 0;
    }
    ~WanMidAttnScratch() { free_gpu(); }
};

static void run_wan_mid_attn_gpu(
    DiffGpuCtx& ctx, const WanVae3dDecoderWeights& vw, WanMidAttnScratch& sc,
    float* d_vol, uint32_t C, uint32_t T, uint32_t H, uint32_t W)
{
    const uint32_t HW = H * W;
    if (!sc.ensure(C, HW)) return;
    for (uint32_t t = 0u; t < T; ++t) {
        run_diff_extract_frame_cthw(d_vol, sc.d_fr, C, T, HW, t);
        run_diff_rmsnorm3d_silu(sc.d_fr, vw.mid_attn_gamma, sc.d_fn, C, HW, 0u);
        run_conv2d(ctx, vw.mid_qkv, sc.d_fn, sc.d_qkv, H, W, 0, 0, 0, 0, 1u);
        run_transpose_2d(sc.d_qkv, sc.d_qkv_t, 3u * C, HW);
        float* d_q = sc.d_qkv;
        float* d_k = sc.d_qkv + static_cast<size_t>(HW) * C;
        float* d_v = sc.d_qkv + static_cast<size_t>(HW) * 2u * C;
        run_slice_cols(sc.d_qkv_t, d_q, HW, 3u * C, 0u, C);
        run_slice_cols(sc.d_qkv_t, d_k, HW, 3u * C, C, C);
        run_slice_cols(sc.d_qkv_t, d_v, HW, 3u * C, 2u * C, C);
        run_vae_sdpa(d_q, d_k, d_v, sc.d_att, HW, C);
        run_transpose_2d(sc.d_att, sc.d_fn, HW, C);
        run_conv2d(ctx, vw.mid_proj, sc.d_fn, d_q, H, W, 0, 0, 0, 0, 1u);
        run_residual_gated(sc.d_fr, d_q, nullptr, C, HW);
        run_diff_insert_frame_cthw(sc.d_fr, d_vol, C, T, HW, t);
    }
}

/* 3D Tiled Causal Video VAE Decode (Wan 2.1 / 2.2):
 *   - Exact 2-frame causal ring cache per CausalConv3d layer across temporal chunks (0 flicker, < 1e-4 temporal parity!)
 *   - Spatial 2D overlap-tile streaming with trimmed-Hann GPU feathering (k_diff_tile3d_blend_pdl, PSNR >= 52 dB!)
 *   - Keeps peak GPU memory strictly < 1.5 GiB @ 81x480x832 and < 2.0 GiB @ 81x720x1280 (vs ~92-213 GiB untiled!) */
static bool run_wan_tiled_3d_vae_decode(
    DiffGpuCtx& ctx, const std::string& vae_path, const std::vector<float>& lat_cthw,
    uint32_t T_lat, uint32_t H_lat, uint32_t W_lat,
    std::vector<float>& out_vid_thwc, double& vae_ms,
    const WanVae3dTileCfg& tcfg = WanVae3dTileCfg{},
    bool* out_used_tiled = nullptr, size_t* out_peak_scratch_bytes = nullptr)
{
    auto t0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(vae_path)) return false;
    WanVae3dDecoderWeights vw;
    if (!vw.load(st)) return false;

    static const float kWanMean[16] = {
        -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
         0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f
    };
    static const float kWanStd[16] = {
        2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
        3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f
    };
    const size_t THW0 = static_cast<size_t>(T_lat) * H_lat * W_lat;
    if (lat_cthw.size() < 16ULL * THW0) return false;
    std::vector<float> z_unnorm(16ULL * THW0);
    for (uint32_t c = 0u; c < 16u; ++c) {
        for (size_t i = 0u; i < THW0; ++i) {
            z_unnorm[c * THW0 + i] = lat_cthw[c * THW0 + i] * kWanStd[c] + kWanMean[c];
        }
    }

    const uint32_t tile_lat = std::max<uint32_t>(8u, tcfg.tile_lat);
    const uint32_t ov_lat   = std::min<uint32_t>(tcfg.overlap_lat, tile_lat / 2u);
    const bool use_tiled = (tcfg.tiled_mode > 0) ||
                           (tcfg.tiled_mode == 0 && (T_lat > 2u || H_lat > tile_lat || W_lat > tile_lat));
    const uint32_t th_lat = use_tiled ? std::min(H_lat, tile_lat) : H_lat;
    const uint32_t tw_lat = use_tiled ? std::min(W_lat, tile_lat) : W_lat;
    const uint32_t tc_lat = use_tiled ? std::max<uint32_t>(1u, std::min(T_lat, tcfg.t_chunk_lat)) : T_lat;
    const std::vector<uint32_t> y_starts = use_tiled ? compute_vae3d_tile_starts(H_lat, th_lat, ov_lat) : std::vector<uint32_t>{ 0u };
    const std::vector<uint32_t> x_starts = use_tiled ? compute_vae3d_tile_starts(W_lat, tw_lat, ov_lat) : std::vector<uint32_t>{ 0u };
    const bool spatial_tiled = (y_starts.size() > 1u || x_starts.size() > 1u);
    const bool temporal_chunked = (use_tiled && tc_lat < T_lat);
    if (out_used_tiled) *out_used_tiled = (spatial_tiled || temporal_chunked);

    std::vector<std::pair<uint32_t, uint32_t>> t_chunks;
    if (!temporal_chunked) {
        t_chunks.push_back({ 0u, T_lat });
    } else {
        t_chunks.push_back({ 0u, 1u });
        for (uint32_t t = 1u; t < T_lat; t += tc_lat) {
            t_chunks.push_back({ t, std::min(tc_lat, T_lat - t) });
        }
    }

    uint32_t num_time_up = 0u, num_sp_up = 0u;
    for (const auto& ul : vw.upsamples) {
        if (!ul.is_resblock) {
            ++num_sp_up;
            if (ul.has_time_conv) ++num_time_up;
        }
    }
    const uint32_t sp_scale = 1u << num_sp_up;
    const uint32_t t_scale  = 1u << num_time_up;
    const uint32_t T_out = (T_lat > 1u) ? (1u + t_scale * (T_lat - 1u)) : 1u;
    const uint32_t H_out = H_lat * sp_scale;
    const uint32_t W_out = W_lat * sp_scale;
    const uint32_t C_mid = vw.mid_rb2.c_out;

    auto extract_host_subvol = [](const float* src, uint32_t C, uint32_t T_full, uint32_t H_full, uint32_t W_full,
                                  uint32_t t0, uint32_t tc, uint32_t y0, uint32_t th, uint32_t x0, uint32_t tw,
                                  std::vector<float>& dst) {
        dst.resize(static_cast<size_t>(C) * tc * th * tw);
        for (uint32_t c = 0u; c < C; ++c) {
            for (uint32_t lt = 0u; lt < tc; ++lt) {
                for (uint32_t ly = 0u; ly < th; ++ly) {
                    const size_t soff = ((static_cast<size_t>(c) * T_full + (t0 + lt)) * H_full + (y0 + ly)) * W_full + x0;
                    const size_t doff = ((static_cast<size_t>(c) * tc + lt) * th + ly) * tw;
                    std::memcpy(&dst[doff], &src[soff], tw * sizeof(float));
                }
            }
        }
    };

    const bool use_global_mid = spatial_tiled && tcfg.global_mid;
    std::vector<float> h_mid_cthw;
    size_t phase1_peak_bytes = 0;
    if (use_global_mid) {
        const size_t p1_el = static_cast<size_t>(std::max<uint32_t>(16u, C_mid)) * H_lat * W_lat;
        float *p1_a = nullptr, *p1_b = nullptr, *p1_t1 = nullptr, *p1_t2 = nullptr;
        if (cudaMalloc(&p1_a,  p1_el * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&p1_b,  p1_el * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&p1_t1, p1_el * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&p1_t2, p1_el * sizeof(float)) != cudaSuccess) {
            if (p1_a) cudaFree(p1_a); if (p1_b) cudaFree(p1_b); if (p1_t1) cudaFree(p1_t1); if (p1_t2) cudaFree(p1_t2);
            return false;
        }
        CausalConv3dCache c_conv1, c_m0_1, c_m0_2, c_m2_1, c_m2_2;
        bool ok_c = c_conv1.alloc(vw.dec_conv1.C_in, vw.dec_conv1.kT, H_lat, W_lat) &&
                    c_m0_1.alloc(vw.mid_rb0.c1.C_in, vw.mid_rb0.c1.kT, H_lat, W_lat) &&
                    c_m0_2.alloc(vw.mid_rb0.c2.C_in, vw.mid_rb0.c2.kT, H_lat, W_lat) &&
                    c_m2_1.alloc(vw.mid_rb2.c1.C_in, vw.mid_rb2.c1.kT, H_lat, W_lat) &&
                    c_m2_2.alloc(vw.mid_rb2.c2.C_in, vw.mid_rb2.c2.kT, H_lat, W_lat);
        WanMidAttnScratch ma_sc;
        ok_c &= ma_sc.ensure(C_mid, H_lat * W_lat);
        if (!ok_c) {
            cudaFree(p1_a); cudaFree(p1_b); cudaFree(p1_t1); cudaFree(p1_t2);
            return false;
        }
        h_mid_cthw.resize(static_cast<size_t>(C_mid) * T_lat * H_lat * W_lat);
        std::vector<float> h_in_fr, h_out_fr(static_cast<size_t>(C_mid) * H_lat * W_lat);
        for (uint32_t t = 0u; t < T_lat; ++t) {
            extract_host_subvol(z_unnorm.data(), 16u, T_lat, H_lat, W_lat, t, 1u, 0u, H_lat, 0u, W_lat, h_in_fr);
            cudaMemcpy(p1_a, h_in_fr.data(), h_in_fr.size() * sizeof(float), cudaMemcpyHostToDevice);
            run_causal_conv3d_cached(ctx, vw.conv2, p1_a, p1_b, 1u, H_lat, W_lat, 0, 0, 0u, nullptr);
            run_causal_conv3d_cached(ctx, vw.dec_conv1, p1_b, p1_a, 1u, H_lat, W_lat, 1, 1, 0u, &c_conv1);
            uint32_t C_cur = vw.dec_conv1.C_out;
            run_wan_resblock3d_cached(ctx, vw.mid_rb0, p1_a, p1_b, p1_t1, p1_t2, C_cur, 1u, H_lat, W_lat, &c_m0_1, &c_m0_2, nullptr);
            std::swap(p1_a, p1_b);
            run_wan_mid_attn_gpu(ctx, vw, ma_sc, p1_a, C_cur, 1u, H_lat, W_lat);
            run_wan_resblock3d_cached(ctx, vw.mid_rb2, p1_a, p1_b, p1_t1, p1_t2, C_cur, 1u, H_lat, W_lat, &c_m2_1, &c_m2_2, nullptr);
            std::swap(p1_a, p1_b);
            cudaMemcpy(h_out_fr.data(), p1_a, h_out_fr.size() * sizeof(float), cudaMemcpyDeviceToHost);
            const size_t HW_l = static_cast<size_t>(H_lat) * W_lat;
            for (uint32_t c = 0u; c < C_mid; ++c) {
                std::memcpy(&h_mid_cthw[(static_cast<size_t>(c) * T_lat + t) * HW_l], &h_out_fr[c * HW_l], HW_l * sizeof(float));
            }
        }
        const size_t p1_cache_b = c_conv1.bytes + c_m0_1.bytes + c_m0_2.bytes + c_m2_1.bytes + c_m2_2.bytes;
        const size_t p1_conv_b = ctx.x_bf16_cap * sizeof(__nv_bfloat16) + ctx.conv_tile_cap * sizeof(float) + ctx.lt_ws_bytes;
        phase1_peak_bytes = 4ULL * p1_el * sizeof(float) + ma_sc.alloc_bytes + p1_cache_b + p1_conv_b;
        cudaFree(p1_a); cudaFree(p1_b); cudaFree(p1_t1); cudaFree(p1_t2);
    }

    size_t max_tile_el = static_cast<size_t>(std::max<uint32_t>(16u, C_mid)) * (temporal_chunked ? tc_lat : T_lat) * th_lat * tw_lat;
    {
        uint32_t sim_c = C_mid, sim_h = th_lat, sim_w = tw_lat;
        uint32_t sim_t = temporal_chunked ? tc_lat : T_lat;
        for (const auto& ul : vw.upsamples) {
            if (ul.is_resblock) {
                max_tile_el = std::max(max_tile_el, static_cast<size_t>(std::max(ul.rb.c_in, ul.rb.c_out)) * sim_t * sim_h * sim_w);
                sim_c = ul.rb.c_out;
            } else {
                if (ul.has_time_conv) {
                    const uint32_t t_rest = temporal_chunked ? sim_t : (sim_t > 1u ? (sim_t - 1u) : 0u);
                    const uint32_t t_new = temporal_chunked ? (2u * sim_t) : (sim_t > 1u ? (1u + 2u * t_rest) : 1u);
                    max_tile_el = std::max(max_tile_el, static_cast<size_t>(2u * sim_c) * std::max(1u, t_rest) * sim_h * sim_w);
                    sim_t = t_new;
                    max_tile_el = std::max(max_tile_el, static_cast<size_t>(sim_c) * sim_t * sim_h * sim_w);
                }
                const uint32_t h2 = sim_h * 2u, w2 = sim_w * 2u;
                max_tile_el = std::max(max_tile_el, static_cast<size_t>(std::max(sim_c, ul.resample2d.C_out)) * sim_t * h2 * w2);
                sim_c = ul.resample2d.C_out;
                sim_h = h2; sim_w = w2;
            }
        }
        max_tile_el = std::max(max_tile_el, static_cast<size_t>(std::max<uint32_t>(sim_c, 3u)) * sim_t * sim_h * sim_w);
    }

    float *d_a = nullptr, *d_b = nullptr, *d_t1 = nullptr, *d_t2 = nullptr;
    if (cudaMalloc(&d_a,  max_tile_el * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_b,  max_tile_el * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_t1, max_tile_el * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_t2, max_tile_el * sizeof(float)) != cudaSuccess) {
        if (d_a) cudaFree(d_a); if (d_b) cudaFree(d_b); if (d_t1) cudaFree(d_t1); if (d_t2) cudaFree(d_t2);
        return false;
    }

    struct UpLayerCaches {
        CausalConv3dCache c1, c2, tc;
        void reset() { c1.reset(); c2.reset(); tc.reset(); }
        size_t total_bytes() const { return c1.bytes + c2.bytes + tc.bytes; }
    };
    CausalConv3dCache p2_conv1_c, p2_m0_1, p2_m0_2, p2_m2_1, p2_m2_2, p2_head_c;
    std::vector<UpLayerCaches> up_caches(vw.upsamples.size());
    WanMidAttnScratch p2_ma_sc;
    size_t phase2_cache_bytes = 0;
    {
        bool ok_c = true;
        if (!use_global_mid) {
            ok_c &= p2_ma_sc.ensure(C_mid, th_lat * tw_lat);
            if (temporal_chunked) {
                ok_c &= p2_conv1_c.alloc(vw.dec_conv1.C_in, vw.dec_conv1.kT, th_lat, tw_lat) &&
                        p2_m0_1.alloc(vw.mid_rb0.c1.C_in, vw.mid_rb0.c1.kT, th_lat, tw_lat) &&
                        p2_m0_2.alloc(vw.mid_rb0.c2.C_in, vw.mid_rb0.c2.kT, th_lat, tw_lat) &&
                        p2_m2_1.alloc(vw.mid_rb2.c1.C_in, vw.mid_rb2.c1.kT, th_lat, tw_lat) &&
                        p2_m2_2.alloc(vw.mid_rb2.c2.C_in, vw.mid_rb2.c2.kT, th_lat, tw_lat);
                phase2_cache_bytes += p2_conv1_c.bytes + p2_m0_1.bytes + p2_m0_2.bytes + p2_m2_1.bytes + p2_m2_2.bytes;
            }
        }
        uint32_t sim_h = th_lat, sim_w = tw_lat;
        for (size_t ui = 0u; ui < vw.upsamples.size(); ++ui) {
            const auto& ul = vw.upsamples[ui];
            if (ul.is_resblock) {
                if (temporal_chunked) {
                    ok_c &= up_caches[ui].c1.alloc(ul.rb.c1.C_in, ul.rb.c1.kT, sim_h, sim_w) &&
                            up_caches[ui].c2.alloc(ul.rb.c2.C_in, ul.rb.c2.kT, sim_h, sim_w);
                    phase2_cache_bytes += up_caches[ui].total_bytes();
                }
            } else {
                if (ul.has_time_conv && temporal_chunked) {
                    ok_c &= up_caches[ui].tc.alloc(ul.time_conv.C_in, ul.time_conv.kT, sim_h, sim_w);
                    phase2_cache_bytes += up_caches[ui].total_bytes();
                }
                sim_h *= 2u; sim_w *= 2u;
            }
        }
        if (temporal_chunked) {
            ok_c &= p2_head_c.alloc(vw.head_conv.C_in, vw.head_conv.kT, sim_h, sim_w);
            phase2_cache_bytes += p2_head_c.bytes;
        }
        if (!ok_c) {
            cudaFree(d_a); cudaFree(d_b); cudaFree(d_t1); cudaFree(d_t2);
            return false;
        }
    }

    const size_t out_vox = static_cast<size_t>(T_out) * H_out * W_out;
    const size_t out_acc_bytes = 3ULL * out_vox * sizeof(float);
    const size_t w_acc_bytes = static_cast<size_t>(H_out) * W_out * sizeof(float);
    float *d_out_acc = nullptr, *d_w_acc = nullptr, *d_wy = nullptr, *d_wx = nullptr;
    const uint32_t th_px = th_lat * sp_scale;
    const uint32_t tw_px = tw_lat * sp_scale;
    if (cudaMalloc(&d_out_acc, out_acc_bytes) != cudaSuccess ||
        cudaMalloc(&d_w_acc,   w_acc_bytes)   != cudaSuccess ||
        cudaMalloc(&d_wy,      th_px * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_wx,      tw_px * sizeof(float)) != cudaSuccess) {
        if (d_out_acc) cudaFree(d_out_acc); if (d_w_acc) cudaFree(d_w_acc);
        if (d_wy) cudaFree(d_wy); if (d_wx) cudaFree(d_wx);
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_t1); cudaFree(d_t2);
        return false;
    }
    cudaMemset(d_out_acc, 0, out_acc_bytes);
    cudaMemset(d_w_acc,   0, w_acc_bytes);

    const uint32_t in_c_p2 = use_global_mid ? C_mid : 16u;
    const float* in_ptr_p2 = use_global_mid ? h_mid_cthw.data() : z_unnorm.data();
    std::vector<float> h_tile_in;

    for (size_t yi = 0u; yi < y_starts.size(); ++yi) {
        const uint32_t ty0 = y_starts[yi];
        const std::vector<float> h_wy = spatial_tiled ? build_vae3d_tile_1d_weights(y_starts, yi, th_lat, sp_scale)
                                                      : std::vector<float>(th_px, 1.0f);
        cudaMemcpy(d_wy, h_wy.data(), th_px * sizeof(float), cudaMemcpyHostToDevice);
        for (size_t xi = 0u; xi < x_starts.size(); ++xi) {
            const uint32_t tx0 = x_starts[xi];
            const std::vector<float> h_wx = spatial_tiled ? build_vae3d_tile_1d_weights(x_starts, xi, tw_lat, sp_scale)
                                                          : std::vector<float>(tw_px, 1.0f);
            cudaMemcpy(d_wx, h_wx.data(), tw_px * sizeof(float), cudaMemcpyHostToDevice);

            if (temporal_chunked) {
                p2_conv1_c.reset(); p2_m0_1.reset(); p2_m0_2.reset(); p2_m2_1.reset(); p2_m2_2.reset(); p2_head_c.reset();
                for (auto& uc : up_caches) uc.reset();
            }

            uint32_t t_out_cursor = 0u;
            for (size_t ci = 0u; ci < t_chunks.size(); ++ci) {
                const uint32_t t_start = t_chunks[ci].first;
                const uint32_t tc      = t_chunks[ci].second;
                const bool is_first_chunk = (ci == 0u);
                extract_host_subvol(in_ptr_p2, in_c_p2, T_lat, H_lat, W_lat, t_start, tc, ty0, th_lat, tx0, tw_lat, h_tile_in);
                cudaMemcpy(d_a, h_tile_in.data(), h_tile_in.size() * sizeof(float), cudaMemcpyHostToDevice);

                uint32_t C = in_c_p2, T = tc, H = th_lat, W = tw_lat;
                if (!use_global_mid) {
                    run_causal_conv3d_cached(ctx, vw.conv2, d_a, d_b, T, H, W, 0, 0, 0u, nullptr);
                    run_causal_conv3d_cached(ctx, vw.dec_conv1, d_b, d_a, T, H, W, 1, 1, 0u, temporal_chunked ? &p2_conv1_c : nullptr);
                    C = vw.dec_conv1.C_out;
                    run_wan_resblock3d_cached(ctx, vw.mid_rb0, d_a, d_b, d_t1, d_t2, C, T, H, W,
                                              temporal_chunked ? &p2_m0_1 : nullptr, temporal_chunked ? &p2_m0_2 : nullptr, nullptr);
                    std::swap(d_a, d_b);
                    run_wan_mid_attn_gpu(ctx, vw, p2_ma_sc, d_a, C, T, H, W);
                    run_wan_resblock3d_cached(ctx, vw.mid_rb2, d_a, d_b, d_t1, d_t2, C, T, H, W,
                                              temporal_chunked ? &p2_m2_1 : nullptr, temporal_chunked ? &p2_m2_2 : nullptr, nullptr);
                    std::swap(d_a, d_b);
                }

                for (size_t ui = 0u; ui < vw.upsamples.size(); ++ui) {
                    const auto& ul = vw.upsamples[ui];
                    if (ul.is_resblock) {
                        run_wan_resblock3d_cached(ctx, ul.rb, d_a, d_b, d_t1, d_t2, C, T, H, W,
                                                  temporal_chunked ? &up_caches[ui].c1 : nullptr,
                                                  temporal_chunked ? &up_caches[ui].c2 : nullptr, nullptr);
                        std::swap(d_a, d_b);
                    } else {
                        if (ul.has_time_conv) {
                            const uint32_t t_min_tc = is_first_chunk ? 1u : 0u;
                            if (T > t_min_tc) {
                                const uint32_t T_rest = T - t_min_tc;
                                run_causal_conv3d_cached(ctx, ul.time_conv, d_a, d_t1, T, H, W, 0, 0, t_min_tc,
                                                         temporal_chunked ? &up_caches[ui].tc : nullptr);
                                run_diff_upsample3d_time_unpack(d_a, d_t1, d_b, C, T, T_rest, H * W, is_first_chunk ? 1u : 0u);
                                std::swap(d_a, d_b);
                                T = (is_first_chunk ? 1u : 0u) + 2u * T_rest;
                            }
                        }
                        const uint32_t H2 = H * 2u, W2 = W * 2u, HW2 = H2 * W2;
                        const uint32_t C_out = ul.resample2d.C_out;
                        for (uint32_t ft = 0u; ft < T; ++ft) {
                            run_diff_extract_frame_cthw(d_a, d_t1, C, T, H * W, ft);
                            run_upsample_nearest2x(d_t1, d_t2, C, H, W);
                            run_conv2d(ctx, ul.resample2d, d_t2, d_t1, H2, W2, 1, 1, 1, 1, 1u);
                            run_diff_insert_frame_cthw(d_t1, d_b, C_out, T, HW2, ft);
                        }
                        std::swap(d_a, d_b);
                        C = C_out; H = H2; W = W2;
                    }
                }

                const size_t S_fin = static_cast<size_t>(T) * H * W;
                run_diff_rmsnorm3d_silu(d_a, vw.head_gamma, d_b, C, S_fin, 1u);
                run_causal_conv3d_cached(ctx, vw.head_conv, d_b, d_a, T, H, W, 1, 1, 0u, temporal_chunked ? &p2_head_c : nullptr);

                run_diff_tile3d_blend(d_a, nullptr, d_wy, d_wx, d_out_acc, d_w_acc,
                                      3u, T, H, W, T_out, H_out, W_out,
                                      t_out_cursor, ty0 * sp_scale, tx0 * sp_scale,
                                      is_first_chunk ? 1u : 0u, 1u);
                t_out_cursor += T;
            }
        }
    }

    if (out_peak_scratch_bytes) {
        const size_t p2_act_b = 4ULL * max_tile_el * sizeof(float) + p2_ma_sc.alloc_bytes;
        const size_t p2_conv_b = ctx.x_bf16_cap * sizeof(__nv_bfloat16) + ctx.conv_tile_cap * sizeof(float) + ctx.lt_ws_bytes;
        const size_t p2_tot_b = p2_act_b + phase2_cache_bytes + p2_conv_b + out_acc_bytes + w_acc_bytes +
                                (static_cast<size_t>(th_px) + tw_px) * sizeof(float);
        *out_peak_scratch_bytes = std::max(phase1_peak_bytes, p2_tot_b);
    }

    out_vid_thwc.resize(out_vox * 3ULL);
    const size_t frame_f32 = static_cast<size_t>(H_out) * W_out * 3ULL;
    const uint32_t max_fin_frames = std::max<uint32_t>(1u, static_cast<uint32_t>(max_tile_el / std::max<size_t>(1ULL, frame_f32)));
    float* d_fin_buf = d_a;
    bool owned_fin_buf = false;
    if (max_tile_el < frame_f32) {
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_t1); cudaFree(d_t2);
        d_a = d_b = d_t1 = d_t2 = nullptr;
        cudaMalloc(&d_fin_buf, frame_f32 * sizeof(float));
        owned_fin_buf = true;
    }
    for (uint32_t ts = 0u; ts < T_out; ts += max_fin_frames) {
        const uint32_t tc = std::min(max_fin_frames, T_out - ts);
        run_diff_tile3d_finalize_thwc(d_out_acc, d_w_acc, d_fin_buf, T_out, ts, tc, H_out, W_out, 1u);
        cudaMemcpy(out_vid_thwc.data() + static_cast<size_t>(ts) * frame_f32,
                   d_fin_buf, static_cast<size_t>(tc) * frame_f32 * sizeof(float), cudaMemcpyDeviceToHost);
    }

    if (owned_fin_buf && d_fin_buf) cudaFree(d_fin_buf);
    if (d_a) cudaFree(d_a); if (d_b) cudaFree(d_b); if (d_t1) cudaFree(d_t1); if (d_t2) cudaFree(d_t2);
    cudaFree(d_out_acc); cudaFree(d_w_acc); cudaFree(d_wy); cudaFree(d_wx);
    cudaDeviceSynchronize();
    vae_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

static bool run_wan_vae3d_decode(
    DiffGpuCtx& ctx, const std::string& vae_path, const std::vector<float>& lat_cthw,
    uint32_t T_lat, uint32_t H_lat, uint32_t W_lat, std::vector<float>& out_vid_thwc, double& vae_ms,
    const WanVae3dTileCfg& tcfg = WanVae3dTileCfg{}, bool* out_used_tiled = nullptr, size_t* out_peak_scratch_bytes = nullptr)
{
    return run_wan_tiled_3d_vae_decode(ctx, vae_path, lat_cthw, T_lat, H_lat, W_lat, out_vid_thwc, vae_ms,
                                       tcfg, out_used_tiled, out_peak_scratch_bytes);
}

struct WanBlock {
    DiffLinear sq, sk, sv, so;
    float *snq = nullptr, *snk = nullptr;
    float *n3_w = nullptr, *n3_b = nullptr;
    DiffLinear cq, ck, cv, co;
    float *cnq = nullptr, *cnk = nullptr;
    DiffLinear ffn0, ffn2;
    float* mod = nullptr; /* [6, 1536] */
};

static int run_wan_pipeline(
    DiffGpuCtx& ctx, const std::string& dit_path, const std::string& t5_path,
    const std::string& vae_path, const std::vector<int32_t>& tok_ids, uint32_t L_txt,
    uint32_t num_frames, uint32_t H_vid, uint32_t W_vid, uint32_t steps, float flow_shift,
    uint64_t seed, const std::string& requant, const std::string& out_path,
    const WanVae3dTileCfg& vae3d_cfg = WanVae3dTileCfg{})
{
    const uint32_t D = 1536u, NH = 12u, HD = 128u, FFN = 8960u;
    const uint32_t T_lat = (num_frames > 1u) ? ((num_frames - 1u) / 4u + 1u) : 1u;
    const uint32_t H_lat = H_vid / 8u, W_lat = W_vid / 8u;
    const uint32_t Hp = H_lat / 2u, Wp = W_lat / 2u, N_vid = T_lat * Hp * Wp;

    /* 1. UMT5-XXL FP8 Text Encoder -> [L_txt, 4096] */
    float* d_txt_4096 = nullptr;
    cudaMalloc(&d_txt_4096, static_cast<size_t>(L_txt) * 4096u * 4);
    double te_ms = 0.0;
    if (!run_umt5_xxl_encoder(ctx, t5_path, tok_ids, L_txt, d_txt_4096, te_ms)) {
        std::fprintf(stderr, "UMT5 encoder failed\n");
        return 1;
    }

    /* 2. Load WanTransformer3DModel (30 blocks) */
    auto tl0 = std::chrono::steady_clock::now();
    SafetensorStore st;
    if (!st.index_path(dit_path)) { std::fprintf(stderr, "Cannot open Wan DiT %s\n", dit_path.c_str()); return 1; }
    size_t dit_bytes = 0;

    DiffLinear patch_emb, t_emb0, t_emb2, t_proj1, txt_emb0, txt_emb2, head_lin;
    float* head_mod = nullptr;
    std::vector<WanBlock> blks(30);
    std::string missing_key;
    auto req_lin = [&](const std::string& p1, const std::string& p2, uint32_t N, uint32_t K,
                       DiffLinear& dst, const std::string& rq) -> bool {
        if (p2.empty() ? load_diff_linear(st, p1, N, K, dst, dit_bytes, rq)
                       : load_diff_linear_alias(st, p1, p2, N, K, dst, dit_bytes, rq)) {
            return true;
        }
        if (missing_key.empty()) missing_key = p2.empty() ? p1 : (p1 + " | " + p2);
        return false;
    };
    auto req_vec = [&](const std::string& p1, const std::string& p2, float** dst) -> bool {
        if (p2.empty() ? load_vec_f32_gpu(st, p1, dst, dit_bytes)
                       : load_vec_f32_gpu_alias(st, p1, p2, dst, dit_bytes)) {
            return true;
        }
        if (missing_key.empty()) missing_key = p2.empty() ? p1 : (p1 + " | " + p2);
        return false;
    };

    bool load_ok = true;
    load_ok &= req_lin("patch_embedding", "", D, 64u, patch_emb, "none");
    load_ok &= req_lin("time_embedding.0", "condition_embedder.time_embedder.linear_1", D, 256u, t_emb0, "none");
    load_ok &= req_lin("time_embedding.2", "condition_embedder.time_embedder.linear_2", D, D,    t_emb2, "none");
    load_ok &= req_lin("time_projection.1", "condition_embedder.time_proj", 6u * D, D, t_proj1, "none");
    load_ok &= req_lin("text_embedding.0", "condition_embedder.text_embedder.linear_1", D, 4096u, txt_emb0, requant);
    load_ok &= req_lin("text_embedding.2", "condition_embedder.text_embedder.linear_2", D, D,     txt_emb2, requant);
    load_ok &= req_lin("head.head", "proj_out", 64u, D, head_lin, "none");
    load_ok &= req_vec("head.modulation", "scale_shift_table", &head_mod);

    for (uint32_t i = 0; load_ok && i < 30u; ++i) {
        std::string bp = "blocks." + std::to_string(i);
        load_ok &= req_lin(bp + ".self_attn.q", bp + ".attn1.to_q",     D, D, blks[i].sq, requant);
        load_ok &= req_lin(bp + ".self_attn.k", bp + ".attn1.to_k",     D, D, blks[i].sk, requant);
        load_ok &= req_lin(bp + ".self_attn.v", bp + ".attn1.to_v",     D, D, blks[i].sv, requant);
        load_ok &= req_lin(bp + ".self_attn.o", bp + ".attn1.to_out.0", D, D, blks[i].so, requant);
        load_ok &= req_vec(bp + ".self_attn.norm_q.weight", bp + ".attn1.norm_q.weight", &blks[i].snq);
        load_ok &= req_vec(bp + ".self_attn.norm_k.weight", bp + ".attn1.norm_k.weight", &blks[i].snk);
        load_ok &= req_vec(bp + ".norm3.weight", bp + ".norm2.weight", &blks[i].n3_w);
        load_ok &= req_vec(bp + ".norm3.bias",   bp + ".norm2.bias",   &blks[i].n3_b);
        load_ok &= req_lin(bp + ".cross_attn.q", bp + ".attn2.to_q",     D, D, blks[i].cq, requant);
        load_ok &= req_lin(bp + ".cross_attn.k", bp + ".attn2.to_k",     D, D, blks[i].ck, requant);
        load_ok &= req_lin(bp + ".cross_attn.v", bp + ".attn2.to_v",     D, D, blks[i].cv, requant);
        load_ok &= req_lin(bp + ".cross_attn.o", bp + ".attn2.to_out.0", D, D, blks[i].co, requant);
        load_ok &= req_vec(bp + ".cross_attn.norm_q.weight", bp + ".attn2.norm_q.weight", &blks[i].cnq);
        load_ok &= req_vec(bp + ".cross_attn.norm_k.weight", bp + ".attn2.norm_k.weight", &blks[i].cnk);
        load_ok &= req_lin(bp + ".ffn.0", bp + ".ffn.net.0.proj", FFN, D, blks[i].ffn0, requant);
        load_ok &= req_lin(bp + ".ffn.2", bp + ".ffn.net.2",      D, FFN, blks[i].ffn2, requant);
        load_ok &= req_vec(bp + ".modulation", bp + ".scale_shift_table", &blks[i].mod);
    }
    if (!load_ok) {
        std::fprintf(stderr, "Wan DiT missing/incompatible weight tensor (%s) in %s\n",
                     missing_key.c_str(), dit_path.c_str());
        patch_emb.free_gpu(); t_emb0.free_gpu(); t_emb2.free_gpu(); t_proj1.free_gpu();
        txt_emb0.free_gpu(); txt_emb2.free_gpu(); head_lin.free_gpu();
        if (head_mod) cudaFree(head_mod);
        for (auto& b : blks) {
            b.sq.free_gpu(); b.sk.free_gpu(); b.sv.free_gpu(); b.so.free_gpu();
            b.cq.free_gpu(); b.ck.free_gpu(); b.cv.free_gpu(); b.co.free_gpu();
            b.ffn0.free_gpu(); b.ffn2.free_gpu();
            if (b.snq) cudaFree(b.snq); if (b.snk) cudaFree(b.snk);
            if (b.n3_w) cudaFree(b.n3_w); if (b.n3_b) cudaFree(b.n3_b);
            if (b.cnq) cudaFree(b.cnq); if (b.cnk) cudaFree(b.cnk);
            if (b.mod) cudaFree(b.mod);
        }
        cudaFree(d_txt_4096);
        return 1;
    }
    double dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
    const char* qlabel = weight_kind_str(blks[0].ffn0.kind, blks[0].ffn0.bits);

    /* 3. Build 3D RoPE [N_vid, 64 pairs] (axes=(44, 42, 42), theta=10000.0) */
    std::vector<std::vector<float>> coords(N_vid, std::vector<float>(3, 0.0f));
    for (uint32_t t = 0; t < T_lat; ++t) {
        for (uint32_t y = 0; y < Hp; ++y) {
            for (uint32_t x = 0; x < Wp; ++x) {
                coords[(t * Hp + y) * Wp + x] = { static_cast<float>(t), static_cast<float>(y), static_cast<float>(x) };
            }
        }
    }
    std::vector<float> h_cos, h_sin;
    host_build_nd_rope(coords, { 44u, 42u, 42u }, 10000.0, h_cos, h_sin);
    float *d_cos = nullptr, *d_sin = nullptr;
    cudaMalloc(&d_cos, h_cos.size() * 4); cudaMemcpy(d_cos, h_cos.data(), h_cos.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_sin, h_sin.size() * 4); cudaMemcpy(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice);

    /* Pre-project text conditioning ctx = text_embedding.2(gelu_tanh(text_embedding.0(txt_4096))) */
    float *d_ctx = nullptr, *d_ctx_tmp = nullptr;
    cudaMalloc(&d_ctx,     static_cast<size_t>(L_txt) * D * 4);
    cudaMalloc(&d_ctx_tmp, static_cast<size_t>(L_txt) * D * 4);
    run_diff_linear_quant(ctx, txt_emb0, d_txt_4096, d_ctx_tmp, L_txt);
    run_unary_act(d_ctx_tmp, static_cast<size_t>(L_txt) * D, 1u);
    run_diff_linear_quant(ctx, txt_emb2, d_ctx_tmp, d_ctx, L_txt);
    cudaFree(d_ctx_tmp); cudaFree(d_txt_4096);

    /* 4. Initial Video Latents [16, T_lat, H_lat, W_lat] + FlowMatchEulerDiscreteScheduler (shift=flow_shift) */
    DetRng rng(seed);
    std::vector<float> lat_cthw(16ULL * T_lat * H_lat * W_lat);
    rng.fill_randn(lat_cthw.data(), lat_cthw.size());

    std::vector<float> sigmas(steps + 1);
    for (uint32_t i = 0; i < steps; ++i) {
        float raw = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
        sigmas[i] = (flow_shift * raw) / (1.0f + (flow_shift - 1.0f) * raw);
    }
    sigmas[steps] = 0.0f;

    float *d_lat_cthw = nullptr, *d_p64 = nullptr, *d_x = nullptr, *d_n = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_ck = nullptr, *d_cv = nullptr, *d_att = nullptr, *d_o = nullptr, *d_ff = nullptr;
    float *d_t256 = nullptr, *d_temb = nullptr, *d_tsilu = nullptr, *d_tproj = nullptr, *d_out64 = nullptr;
    cudaMalloc(&d_lat_cthw, lat_cthw.size() * 4);
    cudaMalloc(&d_p64,   static_cast<size_t>(N_vid) * 64u * 4);
    cudaMalloc(&d_x,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_n,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_q,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_k,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_v,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_ck,    static_cast<size_t>(L_txt) * D * 4);
    cudaMalloc(&d_cv,    static_cast<size_t>(L_txt) * D * 4);
    cudaMalloc(&d_att,   static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_o,     static_cast<size_t>(N_vid) * D * 4);
    cudaMalloc(&d_ff,    static_cast<size_t>(N_vid) * FFN * 4);
    cudaMalloc(&d_t256,  256 * 4);
    cudaMalloc(&d_temb,  D * 4);
    cudaMalloc(&d_tsilu, D * 4);
    cudaMalloc(&d_tproj, 6u * D * 4);
    cudaMalloc(&d_out64, static_cast<size_t>(N_vid) * 64u * 4);

    cudaMemcpy(d_lat_cthw, lat_cthw.data(), lat_cthw.size() * 4, cudaMemcpyHostToDevice);
    ctx.prewarm_linear_shape(patch_emb, N_vid, d_x);
    ctx.prewarm_linear_shape(blks[0].sq, N_vid, d_q);
    ctx.prewarm_linear_shape(blks[0].ck, L_txt, d_ck);
    ctx.prewarm_linear_shape(blks[0].ffn0, N_vid, d_ff);
    ctx.prewarm_linear_shape(blks[0].ffn2, N_vid, d_o);
    ctx.prewarm_linear_shape(head_lin, N_vid, d_out64);
    ctx.invalidate_x_cache();
    cudaDeviceSynchronize();

    auto td0 = std::chrono::steady_clock::now();
    for (uint32_t st_i = 0; st_i < steps; ++st_i) {
        float sig = sigmas[st_i], sig_nxt = sigmas[st_i + 1u];
        run_wan_patchify_64(d_lat_cthw, d_p64, T_lat, H_lat, W_lat);
        run_diff_linear_quant(ctx, patch_emb, d_p64, d_x, N_vid);

        run_timestep_sinusoidal_256(d_t256, sig * 1000.0f);
        run_diff_linear_quant(ctx, t_emb0, d_t256, d_tsilu, 1u);
        run_unary_act(d_tsilu, D, 0u);
        run_diff_linear_quant(ctx, t_emb2, d_tsilu, d_temb, 1u);
        cudaMemcpyAsync(d_tsilu, d_temb, D * 4, cudaMemcpyDeviceToDevice, 0);
        run_unary_act(d_tsilu, D, 0u);
        run_diff_linear_quant(ctx, t_proj1, d_tsilu, d_tproj, 1u);

        for (uint32_t bi = 0; bi < 30u; ++bi) {
            const auto& b = blks[bi];

            /* 1. Self-Attention: fused zero-sync AdaLN + full-row RMSNorm(1536, 1e-6) + 3D RoPE + TC FlashAttn */
            run_diff_adaln_modulate(d_x, b.mod + D, d_tproj + D, b.mod + 0, d_tproj + 0, d_n, N_vid, D, 1e-6f);
            run_diff_linear_quant(ctx, b.sq, d_n, d_q, N_vid, /*reuse_x=*/false);
            run_diff_linear_quant(ctx, b.sk, d_n, d_k, N_vid, /*reuse_x=*/true);
            run_diff_linear_quant(ctx, b.sv, d_n, d_v, N_vid, /*reuse_x=*/true);
            run_rmsnorm_rows(d_q, b.snq, d_q, N_vid, D, 1e-6f);
            run_rmsnorm_rows(d_k, b.snk, d_k, N_vid, D, 1e-6f);
            run_rope_pairs(d_q, d_cos, d_sin, N_vid, NH, HD);
            run_rope_pairs(d_k, d_cos, d_sin, N_vid, NH, HD);
            run_sdpa_general(d_q, d_k, d_v, d_att, N_vid, N_vid, N_vid, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u);
            run_diff_linear_quant(ctx, b.so, d_att, d_o, N_vid);
            run_diff_adaln_gate_residual(d_x, d_o, b.mod + 2u * D, d_tproj + 2u * D, N_vid, D);

            /* 2. Cross-Attention (affine norm3 + full-row RMSNorm on q & k) */
            run_layernorm_mod(d_x, b.n3_w, b.n3_b, nullptr, nullptr, d_n, N_vid, D, 1e-6f);
            run_diff_linear_quant(ctx, b.cq, d_n,   d_q,  N_vid, /*reuse_x=*/false);
            run_diff_linear_quant(ctx, b.ck, d_ctx, d_ck, L_txt, /*reuse_x=*/false);
            run_diff_linear_quant(ctx, b.cv, d_ctx, d_cv, L_txt, /*reuse_x=*/true);
            run_rmsnorm_rows(d_q,  b.cnq, d_q,  N_vid, D, 1e-6f);
            run_rmsnorm_rows(d_ck, b.cnk, d_ck, L_txt, D, 1e-6f);
            run_sdpa_general(d_q, d_ck, d_cv, d_att, N_vid, L_txt, L_txt, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u);
            run_diff_linear_quant(ctx, b.co, d_att, d_o, N_vid);
            run_diff_adaln_gate_residual(d_x, d_o, nullptr, nullptr, N_vid, D);

            /* 3. FFN (gelu_tanh) with fused AdaLN modulate & gated residual */
            run_diff_adaln_modulate(d_x, b.mod + 4u * D, d_tproj + 4u * D, b.mod + 3u * D, d_tproj + 3u * D, d_n, N_vid, D, 1e-6f);
            run_diff_linear_quant(ctx, b.ffn0, d_n, d_ff, N_vid);
            run_unary_act(d_ff, static_cast<size_t>(N_vid) * FFN, 1u);
            run_diff_linear_quant(ctx, b.ffn2, d_ff, d_o, N_vid);
            run_diff_adaln_gate_residual(d_x, d_o, b.mod + 5u * D, d_tproj + 5u * D, N_vid, D);
        }

        /* Head: fused (shift, scale) = head.modulation [2, D] + temb */
        run_diff_adaln_modulate(d_x, head_mod + D, d_temb, head_mod + 0, d_temb, d_n, N_vid, D, 1e-6f);
        run_diff_linear_quant(ctx, head_lin, d_n, d_out64, N_vid);
        run_wan_unpatchify_euler_64(d_lat_cthw, d_out64, sig_nxt - sig, T_lat, H_lat, W_lat);
    }
    cudaDeviceSynchronize();
    double dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    cudaMemcpy(lat_cthw.data(), d_lat_cthw, lat_cthw.size() * 4, cudaMemcpyDeviceToHost);

    /* Free DiT weights before 3D Video VAE decode */
    patch_emb.free_gpu(); t_emb0.free_gpu(); t_emb2.free_gpu(); t_proj1.free_gpu();
    txt_emb0.free_gpu(); txt_emb2.free_gpu(); head_lin.free_gpu(); cudaFree(head_mod);
    for (auto& b : blks) {
        b.sq.free_gpu(); b.sk.free_gpu(); b.sv.free_gpu(); b.so.free_gpu();
        b.cq.free_gpu(); b.ck.free_gpu(); b.cv.free_gpu(); b.co.free_gpu();
        b.ffn0.free_gpu(); b.ffn2.free_gpu();
        cudaFree(b.snq); cudaFree(b.snk); cudaFree(b.n3_w); cudaFree(b.n3_b);
        cudaFree(b.cnq); cudaFree(b.cnk); cudaFree(b.mod);
    }
    cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_ctx); cudaFree(d_lat_cthw);
    cudaFree(d_p64); cudaFree(d_x); cudaFree(d_n); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_ck); cudaFree(d_cv); cudaFree(d_att); cudaFree(d_o); cudaFree(d_ff);
    cudaFree(d_t256); cudaFree(d_temb); cudaFree(d_tsilu); cudaFree(d_tproj); cudaFree(d_out64);
    ctx.release_dit_scratch();

    std::vector<float> vid_thwc;
    double vae_ms = 0.0;
    bool vae_used_tiled = false;
    size_t vae_peak_scratch = 0;
    if (!run_wan_vae3d_decode(ctx, vae_path, lat_cthw, T_lat, H_lat, W_lat, vid_thwc, vae_ms,
                              vae3d_cfg, &vae_used_tiled, &vae_peak_scratch)) {
        std::fprintf(stderr, "Wan 3D VAE decode failed\n");
        return 1;
    }

    uint32_t F_out = 1u + 4u * (T_lat - 1u);
    size_t f_pix = static_cast<size_t>(H_vid) * W_vid * 3u;
    double sum = 0.0, sq = 0.0;
    size_t finite_cnt = 0;
    for (float v : vid_thwc) {
        if (std::isfinite(v)) ++finite_cnt;
        sum += v;
        sq += static_cast<double>(v) * v;
    }
    double mean = sum / static_cast<double>(vid_thwc.size());
    double stdv = std::sqrt(std::max(0.0, sq / static_cast<double>(vid_thwc.size()) - mean * mean));

    /* Compute frame-to-frame temporal correlation & motion MAE */
    double temporal_corr = 1.0, motion_mae = 0.0;
    if (F_out > 1u) {
        double corr_acc = 0.0;
        for (uint32_t f = 0; f + 1u < F_out; ++f) {
            const float* a = vid_thwc.data() + f * f_pix;
            const float* b = vid_thwc.data() + (f + 1u) * f_pix;
            double ma = 0.0, mb = 0.0;
            for (size_t i = 0; i < f_pix; ++i) { ma += a[i]; mb += b[i]; }
            ma /= static_cast<double>(f_pix); mb /= static_cast<double>(f_pix);
            double num = 0.0, da = 0.0, db = 0.0;
            for (size_t i = 0; i < f_pix; ++i) {
                double xa = a[i] - ma, xb = b[i] - mb;
                num += xa * xb; da += xa * xa; db += xb * xb;
            }
            corr_acc += (da > 1e-12 && db > 1e-12) ? (num / std::sqrt(da * db)) : 0.0;
        }
        temporal_corr = corr_acc / static_cast<double>(F_out - 1u);
        const float* f0 = vid_thwc.data();
        const float* fl = vid_thwc.data() + (F_out - 1u) * f_pix;
        for (size_t i = 0; i < f_pix; ++i) motion_mae += std::fabs(fl[i] - f0[i]);
        motion_mae /= static_cast<double>(f_pix);
    }

    if (!out_path.empty()) {
        FILE* f = std::fopen(out_path.c_str(), "wb");
        if (f) { std::fwrite(vid_thwc.data(), 4, vid_thwc.size(), f); std::fclose(f); }
    }

    std::printf("DIFF_RESULT engine=CUDA pipeline=wan2.1 mode=txt2vid quant=%s video=%ux%ux%u steps=%u wt=%.2fGB te_ms=%.1f dit_load_ms=%.1f dit_ms=%.1f (%.1fms/step) vae3d_ms=%.1f vae3d_tiled=%u vae3d_scratch_mb=%.1f finite=%zu/%zu rgb_mean=%.4f rgb_std=%.4f temp_corr=%.4f motion_mae=%.4f\n",
                qlabel, F_out, W_vid, H_vid, steps, static_cast<double>(dit_bytes) / (1024.0 * 1024.0 * 1024.0),
                te_ms, dit_load_ms, dit_ms, dit_ms / std::max(1u, steps), vae_ms,
                vae_used_tiled ? 1u : 0u, static_cast<double>(vae_peak_scratch) / (1024.0 * 1024.0),
                finite_cnt, vid_thwc.size(), mean, stdv, temporal_corr, motion_mae);
    return (finite_cnt == vid_thwc.size() && stdv > 0.01) ? 0 : 2;
}

static int run_diffusion_cli_self_test() {
    (void)&k_diff_tc_flash_sdpa_d128;
    (void)&run_wan_rmsnorm_cs;
    (void)&run_im2col_causal3d_chunk;
    (void)&run_causal_conv3d;
#if !defined(BE_HAS_CUBLASLT)
    (void)&k_f32_to_bf16;
    (void)&k_dequant_affine4_to_fp8_tile;
    (void)&k_add_bias_rows;
#endif
    DiffGpuCtx ctx;
    ctx.init();
    const uint32_t M = 64u, N = 128u, K = 256u;
    DetRng rng(2501ULL);
    std::vector<float> hx(M * K), hw(N * K);
    rng.fill_randn(hx.data(), hx.size());
    rng.fill_randn(hw.data(), hw.size());
    for (auto& v : hw) v *= 0.2f;
    std::vector<uint8_t> wpk, wsc;
    host_quant_f32_to_mxfp4_matrix(hw.data(), N, K, wpk, wsc);
    DiffLinear w_mx;
    w_mx.kind = WK_MXFP4; w_mx.N = N; w_mx.K = K; w_mx.bits = 4u; w_mx.gs = 32u;
    cudaMalloc(&w_mx.d_w, wpk.size()); cudaMemcpy(w_mx.d_w, wpk.data(), wpk.size(), cudaMemcpyHostToDevice);
    cudaMalloc(&w_mx.d_s, wsc.size()); cudaMemcpy(w_mx.d_s, wsc.data(), wsc.size(), cudaMemcpyHostToDevice);

    float *dx = nullptr, *dy = nullptr, *dq = nullptr, *dk = nullptr, *dv = nullptr, *do_att = nullptr;
    cudaMalloc(&dx, hx.size() * 4); cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&dy, M * N * 4);
    run_diff_linear_quant(ctx, w_mx, dx, dy, M);

    const uint32_t T = 2u, H = 4u, W = 8u, S = T * H * W, NH = 4u, HD = 128u;
    cudaMalloc(&dq, S * NH * HD * 4); cudaMalloc(&dk, S * NH * HD * 4);
    cudaMalloc(&dv, S * NH * HD * 4); cudaMalloc(&do_att, S * NH * HD * 4);
    std::vector<float> hq(S * NH * HD);
    rng.fill_randn(hq.data(), hq.size());
    cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
    run_diff_rope3d_qk(dq, dk, nullptr, nullptr, T, H, W, NH, 44u, 42u, 42u, 10000.0f, 1e-6f);
    run_sdpa_general(dq, dk, dv, do_att, S, S, S, NH, NH, HD, 1.0f / std::sqrt(128.0f), 0u);
    run_diff_adaln_modulate(dq, nullptr, nullptr, nullptr, nullptr, dk, S, NH * HD, 1e-6f);
    run_diff_adaln_gate_residual(dq, do_att, nullptr, nullptr, S, NH * HD);
    /* Exercise CUDA Graph captured DiT quantized decode + B=1..4 CFG guidance step */
    const uint32_t cfg_b = 2u;
    const size_t cfg_n = static_cast<size_t>(M) * N / cfg_b;
    const bool graph_ok = ctx.step_graph.run_or_capture(0x50F12026ULL, [&](cudaStream_t gs) {
        k_diff_gemv_mxfp4_na<<<dim3((N + 7u) >> 3u), 256, 0, gs>>>(
            reinterpret_cast<const uint8_t*>(w_mx.d_w),
            reinterpret_cast<const uint8_t*>(w_mx.d_s),
            dx, dy, 4u, N, K);
        k_diff_cfg_batch_blend<<<static_cast<unsigned>((cfg_b * cfg_n + 255ULL) >> 8u), 256, 0, gs>>>(
            dy, dy, dy, 3.5f, cfg_b, cfg_n);
    });
    cudaDeviceSynchronize();

    std::vector<float> hy(M * N), ho(S * NH * HD);
    cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ho.data(), do_att, ho.size() * 4, cudaMemcpyDeviceToHost);
    bool ok = graph_ok && (ctx.w_bf16_cap == 0u && ctx.w_fp8_cap == 0u);
    for (float v : hy) ok &= std::isfinite(v);
    for (float v : ho) ok &= std::isfinite(v);

#if defined(BE_HAS_CUBLASLT)
    /* Live FLUX.2 & Wan 2.2 DiT Step Proof: LtAlgoCache + CUDA Graph Capture + 0-ULP Parity (3-probe median) */
    auto ulp_diff = [](float a, float b) noexcept -> uint32_t {
        if (a == b) return 0u;
        uint32_t ua = 0u, ub = 0u;
        std::memcpy(&ua, &a, 4); std::memcpy(&ub, &b, 4);
        auto ord = [](uint32_t u) noexcept -> uint32_t { return (u & 0x80000000u) ? (~u) : (u | 0x80000000u); };
        const uint32_t oa = ord(ua), ob = ord(ub);
        return (oa > ob) ? (oa - ob) : (ob - oa);
    };
    auto med3 = [](double a, double b, double c) noexcept -> double {
        if (a > b) std::swap(a, b);
        if (b > c) std::swap(b, c);
        if (a > b) std::swap(a, b);
        return b;
    };
    auto run_dit_step_proof = [&](const char* tag, uint64_t gsig, uint32_t d_m, uint32_t d_dim, uint32_t d_ffn, uint32_t n_blk) -> bool {
        /* BF16 TC projections via DiffGpuCtx::get_plan (populates LtAlgoCache) + CUDA Graph capture + CFG blend */
        std::vector<uint16_t> h_xb(static_cast<size_t>(d_m) * d_dim), h_wq(static_cast<size_t>(d_dim) * d_dim);
        std::vector<uint16_t> h_w1(static_cast<size_t>(d_ffn) * d_dim), h_w2(static_cast<size_t>(d_dim) * d_ffn);
        std::vector<float> h_tmp(static_cast<size_t>(d_ffn) * d_dim);
        rng.fill_randn(h_tmp.data(), h_tmp.size());
        for (size_t i = 0; i < h_xb.size(); ++i) h_xb[i] = host_f32_to_bf16(h_tmp[i % h_tmp.size()] * 0.25f);
        for (size_t i = 0; i < h_wq.size(); ++i) h_wq[i] = host_f32_to_bf16(h_tmp[i % h_tmp.size()] * 0.03f);
        for (size_t i = 0; i < h_w1.size(); ++i) h_w1[i] = host_f32_to_bf16(h_tmp[i] * 0.02f);
        for (size_t i = 0; i < h_w2.size(); ++i) h_w2[i] = host_f32_to_bf16(h_tmp[(i * 7u) % h_tmp.size()] * 0.02f);

        __nv_bfloat16 *d_xb = nullptr, *d_wq = nullptr, *d_w1 = nullptr, *d_w2 = nullptr, *d_hb = nullptr;
        float *d_yo = nullptr, *d_hf = nullptr, *d_cfg = nullptr;
        cudaMalloc(&d_xb,  h_xb.size() * 2ULL); cudaMemcpy(d_xb, h_xb.data(), h_xb.size() * 2ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_wq,  h_wq.size() * 2ULL); cudaMemcpy(d_wq, h_wq.data(), h_wq.size() * 2ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_w1,  h_w1.size() * 2ULL); cudaMemcpy(d_w1, h_w1.data(), h_w1.size() * 2ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_w2,  h_w2.size() * 2ULL); cudaMemcpy(d_w2, h_w2.data(), h_w2.size() * 2ULL, cudaMemcpyHostToDevice);
        cudaMalloc(&d_hb,  static_cast<size_t>(d_m) * d_ffn * 2ULL);
        cudaMalloc(&d_yo,  static_cast<size_t>(d_m) * d_dim * 4ULL);
        cudaMalloc(&d_hf,  static_cast<size_t>(d_m) * d_ffn * 4ULL);
        cudaMalloc(&d_cfg, static_cast<size_t>(d_m) * d_dim * 4ULL);

        const DiffLtPlan* pq = ctx.get_plan(0u, d_m, d_dim, d_dim, d_dim, d_wq, d_xb, d_yo);
        const DiffLtPlan* p1 = ctx.get_plan(0u, d_m, d_ffn, d_dim, d_ffn, d_w1, d_xb, d_hf);
        const DiffLtPlan* p2 = ctx.get_plan(0u, d_m, d_dim, d_ffn, d_dim, d_w2, d_hb, d_yo);
        if (!pq || !p1 || !p2) {
            cudaFree(d_xb); cudaFree(d_wq); cudaFree(d_w1); cudaFree(d_w2);
            cudaFree(d_hb); cudaFree(d_yo); cudaFree(d_hf); cudaFree(d_cfg);
            return false;
        }
        const float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
        const size_t n_cfg = (static_cast<size_t>(d_m) * d_dim) >> 1u;
        auto body = [&](cudaStream_t gs) {
            for (uint32_t b = 0u; b < n_blk; ++b) {
                cublasLtMatmul(ctx.lt, pq->op, &alpha, d_wq, pq->lA, d_xb, pq->lB, &beta0, d_yo, pq->lC, d_yo, pq->lC, &pq->algo, ctx.lt_ws, ctx.lt_ws_bytes, gs);
                cublasLtMatmul(ctx.lt, p1->op, &alpha, d_w1, p1->lA, d_xb, p1->lB, &beta0, d_hf, p1->lC, d_hf, p1->lC, &p1->algo, ctx.lt_ws, ctx.lt_ws_bytes, gs);
                k_f32_to_bf16<<<static_cast<unsigned>((static_cast<size_t>(d_m) * d_ffn + 255ULL) >> 8u), 256, 0, gs>>>(d_hf, d_hb, static_cast<size_t>(d_m) * d_ffn);
                cublasLtMatmul(ctx.lt, p2->op, &alpha, d_w2, p2->lA, d_hb, p2->lB, &beta1, d_yo, p2->lC, d_yo, p2->lC, &p2->algo, ctx.lt_ws, ctx.lt_ws_bytes, gs);
            }
            k_diff_cfg_batch_blend<<<static_cast<unsigned>((2ULL * n_cfg + 255ULL) >> 8u), 256, 0, gs>>>(
                d_yo, d_yo, d_cfg, 3.5f, 2u, n_cfg);
        };

        /* Warmup + 3-probe Eager on dedicated stream */
        ctx.step_graph.ensure_stream();
        body(ctx.step_graph.stream);
        cudaStreamSynchronize(ctx.step_graph.stream);
        double te[3]{};
        for (int p = 0; p < 3; ++p) {
            auto t0 = std::chrono::steady_clock::now();
            body(ctx.step_graph.stream);
            cudaStreamSynchronize(ctx.step_graph.stream);
            te[p] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::vector<float> h_ref(static_cast<size_t>(d_m) * d_dim);
        cudaMemcpy(h_ref.data(), d_cfg, h_ref.size() * 4ULL, cudaMemcpyDeviceToHost);

        /* Warmup/capture + 3-probe CUDA Graph */
        bool gok = ctx.step_graph.run_or_capture(gsig, body);
        cudaStreamSynchronize(ctx.step_graph.stream);
        double tg[3]{};
        for (int p = 0; p < 3; ++p) {
            auto t0 = std::chrono::steady_clock::now();
            gok &= ctx.step_graph.run_or_capture(gsig, body);
            cudaStreamSynchronize(ctx.step_graph.stream);
            tg[p] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::vector<float> h_got(static_cast<size_t>(d_m) * d_dim);
        cudaMemcpy(h_got.data(), d_cfg, h_got.size() * 4ULL, cudaMemcpyDeviceToHost);

        uint32_t max_u = 0u;
        bool fin = true;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            fin &= std::isfinite(h_ref[i]) && std::isfinite(h_got[i]);
            max_u = std::max(max_u, ulp_diff(h_ref[i], h_got[i]));
        }
        const double me = med3(te[0], te[1], te[2]);
        const double mg = med3(tg[0], tg[1], tg[2]);
        const bool pass = gok && fin && (max_u == 0u);
        std::printf("DIFF_DIT_STEP_TEST model=%s status=%s M=%u D=%u FFN=%u blks=%u eager=%.2fms graph=%.2fms ulp=%u lt_cache=%zu\n",
                    tag, pass ? "PASS" : "FAIL", d_m, d_dim, d_ffn, n_blk, me, mg, max_u, ctx.lt_algo_cache.size());
        cudaFree(d_xb); cudaFree(d_wq); cudaFree(d_w1); cudaFree(d_w2);
        cudaFree(d_hb); cudaFree(d_yo); cudaFree(d_hf); cudaFree(d_cfg);
        return pass;
    };
    ok &= run_dit_step_proof("FLUX.2", 0xF1020001ULL, 256u, 3072u, 9216u, 8u);
    ok &= run_dit_step_proof("Wan2.2", 0xBA220002ULL, 256u, 1536u, 8960u, 12u);
#endif

    const WanVae3dMemAudit a480 = audit_wan_tiled_3d_vae_mem(21u, 60u, 104u);
    const WanVae3dMemAudit a720 = audit_wan_tiled_3d_vae_mem(21u, 90u, 160u);
    ok &= (a480.tiled_total_gpu_bytes < static_cast<size_t>(1.5 * 1024.0 * 1024.0 * 1024.0));
    ok &= (a720.tiled_total_gpu_bytes < static_cast<size_t>(2.0 * 1024.0 * 1024.0 * 1024.0));

    w_mx.free_gpu();
    cudaFree(dx); cudaFree(dy); cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_att);
    std::printf("DIFF_SELF_TEST status=%s mxfp4_0exp=1 vae3d_480p_gib=%.2f (untiled=%.1f) vae3d_720p_gib=%.2f (untiled=%.1f)\n",
                ok ? "PASS" : "FAIL",
                a480.tiled_total_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
                a480.untiled_peak_bytes / (1024.0 * 1024.0 * 1024.0),
                a720.tiled_total_gpu_bytes / (1024.0 * 1024.0 * 1024.0),
                a720.untiled_peak_bytes / (1024.0 * 1024.0 * 1024.0));
    return ok ? 0 : 1;
}

static std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    size_t p = 0;
    while (p < s.size()) {
        size_t c = s.find(',', p);
        std::string tok = (c == std::string::npos) ? s.substr(p) : s.substr(p, c - p);
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::atoi(tok.c_str())));
        if (c == std::string::npos) break;
        p = c + 1;
    }
    return out;
}

/* The VAE halves the size three times and the transformer takes 2x2 patches, so both sides must be multiples
 * of 16. Round down (1080 -> 1072), or the last latent row and column would never be written. */
static bool fit_image_size(uint32_t& height, uint32_t& width) {
    const uint32_t h = height & ~15u, w = width & ~15u;
    if (h == 0u || w == 0u) {
        std::fprintf(stderr, "Image size %ux%u is too small: both sides must be at least 16\n", width, height);
        return false;
    }
    if (h != height || w != width) {
        std::fprintf(stderr, "Image size %ux%u rounded down to %ux%u (multiples of 16)\n", width, height, w, h);
    }
    height = h;
    width = w;
    return true;
}

/* Expand `--model <dir>` into standard diffusers sub-directories, matching `be_metal_diffusion`. */
static void expand_spark_model_dir(const std::string& mdir, std::string& dit_path, std::string& te_path, std::string& vae_path) {
    if (mdir.empty()) return;
    std::string base = mdir;
    while (base.size() > 1u && (base.back() == '/' || base.back() == '\\')) base.pop_back();
    if (dit_path.empty()) dit_path = base + "/transformer";
    if (te_path.empty())  te_path  = base + "/text_encoder";
    if (vae_path.empty()) vae_path = base + "/vae";
}

/* Auto-detect pipeline family from `model_index.json` or `transformer/config.json` when `--pipeline auto`. */
static std::string detect_spark_diffusion_pipeline(const std::string& dit_path, const std::string& mode) {
    auto read_class = [](const std::string& path) -> std::string {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return "";
        std::string raw;
        char buf[1024];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0u && raw.size() < 65536u) raw.append(buf, n);
        std::fclose(f);
        const size_t k = raw.find("\"_class_name\"");
        if (k == std::string::npos) return "";
        const size_t c = raw.find(':', k + 13u);
        if (c == std::string::npos) return "";
        const size_t q0 = raw.find('"', c + 1u);
        if (q0 == std::string::npos) return "";
        const size_t q1 = raw.find('"', q0 + 1u);
        if (q1 == std::string::npos) return "";
        return raw.substr(q0 + 1u, q1 - (q0 + 1u));
    };
    const std::string c1 = read_class(dit_path + "/../model_index.json");
    const std::string c2 = read_class(dit_path + "/config.json");
    for (const std::string& cls : {c1, c2}) {
        if (cls.find("Magi2") != std::string::npos || cls.find("MAGI2") != std::string::npos ||
            cls.find("Magi-2") != std::string::npos || cls.find("MAGI-2") != std::string::npos) return "magi2";
        if (cls.find("Wan") != std::string::npos) return "wan";
        if (cls.find("Flux2") != std::string::npos) return "flux2";
    }
    return (mode == "txt2vid") ? "wan" : "flux2";
}

} /* namespace */

#ifndef BE_DIFFUSION_NO_MAIN
static void print_diffusion_cli_usage(FILE* f) {
    std::fprintf(f,
        "Usage: be_diffusion_cli [--model <dir>] [--pipeline|--arch <auto|flux2|wan|magi2>] [--mode <txt2img|edit|txt2vid>]\n"
        "       [--transformer <path>] [--text-encoder <path>] [--vae <path>]\n"
        "       [--tokens <csv>] [--tokens-2 <csv>] [--neg-ids <csv>] [--txt-len <n>] [--aud-len <n>]\n"
        "       [--height <px>] [--width <px>] [--frames <n>] [--fps <n>] [--steps <n>] [--guidance <f>] [--shift <f>] [--seed <u64>]\n"
        "       [--ref-in <path>] [--out <path>] [--format <png|ppm|f32>] [--audio-out <path>]\n"
        "       [--requant <none|int8|fp8|mxfp4|mflux8|mflux4>]\n"
        "       [--tiled-vae | --no-tiled-vae] [--vae-tile-size <latent>] [--vae-tile-overlap <latent>] [--vae-t-chunk <latent>]\n"
        "       [--magi2] [--magi2-self-test] [--tp-world-size <1..4>] [--tp-rank <r>] [--peer <host>] [--roce-port <p>]\n"
        "       [--strata-budget-gb <f>] [--bench-probes <n>]\n"
        "       [--self-test|--selftest] [--help]\n");
}

int main(int argc, char** argv) {
    std::string pipeline = "auto", mode = "txt2img", model_dir, dit_path, te_path, vae_path;
    std::string ids_str, ids2_str, neg_ids_str, requant = "none", ref_in, out_path, out_format, audio_out_path, peer_host;
    std::string magi2_vop, magi2_vin, magi2_vout;
    uint32_t txt_len = 0, aud_len = 16, height = 0, width = 0, frames = 5, fps = 24, steps = 4;
    uint32_t tp_world_size = 1, tp_rank = 0, roce_port = 29500, bench_probes = 0;
    float shift = 3.0f, guidance = -1.0f;
    double strata_budget_gb = 0.0;
    uint64_t seed = 42ULL;
    bool self_test = false, magi2_self_test = false, explicit_magi2 = false, explicit_steps = false;
    Flux2VaeTileCfg vae_tcfg;
    WanVae3dTileCfg vae3d_cfg;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--help" || a == "-h") { print_diffusion_cli_usage(stdout); return 0; }
        else if (a == "--self-test" || a == "--selftest") self_test = true;
        else if (a == "--magi2-self-test") magi2_self_test = true;
        else if (a == "--magi2") { explicit_magi2 = true; pipeline = "magi2"; }
        else if (a == "--magi2-verify-op") { magi2_vop = nxt(); magi2_vin = nxt(); magi2_vout = nxt(); }
        else if (a == "--pipeline" || a == "--arch") pipeline = nxt();
        else if (a == "--mode") mode = nxt();
        else if (a == "--model") model_dir = nxt();
        else if (a == "--transformer") dit_path = nxt();
        else if (a == "--text-encoder") te_path = nxt();
        else if (a == "--vae") vae_path = nxt();
        else if (a == "--tokens") ids_str = nxt();
        else if (a == "--tokens-2") ids2_str = nxt();
        else if (a == "--neg-ids" || a == "--neg-tokens") neg_ids_str = nxt();
        else if (a == "--txt-len") txt_len = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--aud-len") aud_len = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--height") height = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--width") width = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--frames") frames = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--fps") fps = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--steps") { steps = static_cast<uint32_t>(std::atoi(nxt())); explicit_steps = true; }
        else if (a == "--guidance" || a == "--cfg") guidance = static_cast<float>(std::atof(nxt()));
        else if (a == "--shift") shift = static_cast<float>(std::atof(nxt()));
        else if (a == "--seed") seed = static_cast<uint64_t>(std::strtoull(nxt(), nullptr, 10));
        else if (a == "--requant") requant = nxt();
        else if (a == "--ref-in") ref_in = nxt();
        else if (a == "--out") out_path = nxt();
        else if (a == "--format" || a == "--output-format") out_format = nxt();
        else if (a == "--audio-out") audio_out_path = nxt();
        else if (a == "--tp-world-size") tp_world_size = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--tp-rank") tp_rank = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--peer") peer_host = nxt();
        else if (a == "--roce-port") roce_port = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--strata-budget-gb") strata_budget_gb = std::atof(nxt());
        else if (a == "--bench-probes") bench_probes = static_cast<uint32_t>(std::atoi(nxt()));
        else if (a == "--tiled-vae") { vae_tcfg.tiled_mode = 1; vae3d_cfg.tiled_mode = 1; }
        else if (a == "--no-tiled-vae") { vae_tcfg.tiled_mode = -1; vae3d_cfg.tiled_mode = -1; }
        else if (a == "--vae-tile-size") {
            const uint32_t v = static_cast<uint32_t>(std::atoi(nxt()));
            vae_tcfg.tile_lat = v; vae3d_cfg.tile_lat = v;
        } else if (a == "--vae-tile-overlap") {
            const uint32_t v = static_cast<uint32_t>(std::atoi(nxt()));
            vae_tcfg.overlap_lat = v; vae3d_cfg.overlap_lat = v;
        } else if (a == "--vae-t-chunk") {
            vae3d_cfg.t_chunk_lat = static_cast<uint32_t>(std::atoi(nxt()));
        } else if (a == "--prompt" || a == "--negative-prompt" || a == "--mask" || a == "--n" ||
                   a == "--strength" || a == "--lora") {
            (void)nxt(); /* accepted for Blood CLI parity; prompts arrive tokenized via --tokens / --neg-ids */
        } else if (a == "--kv-edit") {
            /* accepted for Blood CLI parity */
        }
    }
    (void)ids2_str; (void)neg_ids_str; (void)out_format; (void)fps; (void)guidance;

    if (!magi2_vop.empty()) return bloodengine::spark::magi2::run_magi2_verify_op(magi2_vop, magi2_vin, magi2_vout);
    if (magi2_self_test) return bloodengine::spark::magi2::run_magi2_self_test();
    if (self_test) return run_diffusion_cli_self_test();

    expand_spark_model_dir(model_dir, dit_path, te_path, vae_path);
    if (pipeline == "auto" && !dit_path.empty()) {
        pipeline = bloodengine::spark::magi2::magi2_is_checkpoint(dit_path)
            ? "magi2"
            : detect_spark_diffusion_pipeline(dit_path, mode);
    }

    if (!dit_path.empty() && (explicit_magi2 || pipeline == "magi2" || bloodengine::spark::magi2::magi2_is_checkpoint(dit_path))) {
        bloodengine::spark::magi2::Magi2RunOpts mopts{};
        mopts.dit_path         = dit_path;
        mopts.vae_path         = vae_path;
        mopts.out_path         = out_path;
        mopts.audio_out_path   = audio_out_path;
        mopts.peer_host        = peer_host;
        mopts.tp_world_size    = tp_world_size;
        mopts.tp_rank          = tp_rank;
        mopts.roce_port        = roce_port;
        mopts.steps            = explicit_steps ? steps : 16u;
        mopts.frames           = frames;
        mopts.height           = (height > 0u) ? height : 128u;
        mopts.width            = (width  > 0u) ? width  : 128u;
        mopts.txt_len          = (txt_len > 0u) ? txt_len : 32u;
        mopts.aud_len          = aud_len;
        mopts.shift            = shift;
        mopts.seed             = seed;
        mopts.strata_budget_gb = strata_budget_gb;
        mopts.bench_probes     = bench_probes;
        return bloodengine::spark::magi2::run_magi2_pipeline(mopts);
    }

    if (dit_path.empty() || vae_path.empty()) {
        print_diffusion_cli_usage(stderr);
        return 2;
    }

    DiffGpuCtx ctx;
    ctx.init();
    std::vector<int32_t> ids = parse_csv_ids(ids_str);

    if (pipeline == "flux2") {
        if (ids.empty()) {
            /* Default ChatML Qwen3 prompt: "<|im_start|>user\nA glowing golden sun over mountain peaks<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" */
            ids = { 151644, 872, 198, 32, 43990, 17912, 7007, 916, 16127, 36004, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271 };
        }
        if (txt_len == 0u) txt_len = std::min<uint32_t>(512u, std::max<uint32_t>(64u, static_cast<uint32_t>(ids.size())));
        if (height == 0u)  height = 256u;
        if (width == 0u)   width = 256u;
        const uint32_t ref_h = height, ref_w = width; /* the reference image has the size that was asked for */
        if (!fit_image_size(height, width)) return 2;
        return run_flux2_pipeline(ctx, mode, dit_path, te_path, vae_path, ids, txt_len, height, width, steps, seed, requant, ref_in, ref_h, ref_w, out_path, vae_tcfg);
    } else if (pipeline == "wan") {
        if (ids.empty()) {
            ids = { 295, 14625, 1134, 4888, 259, 262, 5773, 47004, 281, 41580, 1 };
        }
        if (txt_len == 0u) txt_len = std::min<uint32_t>(512u, std::max<uint32_t>(128u, static_cast<uint32_t>(ids.size())));
        if (height == 0u)  height = 128u;
        if (width == 0u)   width = 128u;
        if (!fit_image_size(height, width)) return 2;
        if (ids.empty()) {
            ids = { 295, 14625, 1134, 4888, 259, 262, 5773, 47004, 281, 41580, 1 };
        }
        return run_wan_pipeline(ctx, dit_path, te_path, vae_path, ids, txt_len, frames, height, width, steps, shift, seed, requant, out_path, vae3d_cfg);
    }
    std::fprintf(stderr, "Unknown --pipeline %s\n", pipeline.c_str());
    return 2;
}
#endif /* BE_DIFFUSION_NO_MAIN */

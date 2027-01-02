/*
 * spark_engine.cu — Native GB10 Multi-Family LLM / Embedding / Vision Inference Engine.
 *
 * Implements:
 *   - Zero-page-cache O_DIRECT multi-shard Safetensors + Native GGUF v2/v3 loader
 *   - Unified BeMatrix linear execution (cuBLASLt Tensor Core prefill M >= 8, Zero-Copy M_PAD=8
 *     scratch, L1::no_allocate streaming GEMV for BF16/BF12/F32/F16/JANG Affine/JANGH2/GGUF Q4_0/Q8_0)
 *   - Default CUDA FP8 E4M3 KV cache + switchable BF16 & Compact TQ4 KV
 *   - CUDA Graph M=1 decode capture
 *   - O_DIRECT Terminal-Wait 4K-aligned SSD KV prefix cache save/restore
 *   - Rule-0 Adaptive N-Gram speculative decoding (exact greedy AR parity)
 *   - Continuous Batching B=1..16 ragged-KV FP8 decode
 *   - Dual-rail ConnectX-7 RoCEv2 TP=2 sharding & deterministic FP32 AllReduce
 *   - Multi-family forward passes: BERT/BGE, Llama, Qwen2/3, Qwen3-MoE, Qwen3.5 (GDN),
 *     Gemma-2/3, Muse-Glimmer (JANG_4M/6M/JANGH2 + Vision Tower), LFM2/2.5 (ShortConv)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#include "spark_engine.h"
#include "../../common/be_ct_scales.h"
#include "bloodengine_abi.h"
#include "be_ssd_cache.h"
#include "be_engram.h"
#include "spark_io_uring.h"
#include "spark_strata_pager.cuh"
#include "spark_mflashkv_uring.h"
#pragma push_macro("BE_ENGRAM_MODE_SSD")
#pragma push_macro("BE_ENGRAM_MODE_VRAM")
#undef BE_ENGRAM_MODE_SSD
#undef BE_ENGRAM_MODE_VRAM
#include "spark_sampling_gpu.cuh"
#include "spark_certified_sampler.cuh"
#pragma pop_macro("BE_ENGRAM_MODE_VRAM")
#pragma pop_macro("BE_ENGRAM_MODE_SSD")
#if !defined(__CUDACC__)
#undef BE_PDL_ENTRY
#undef BE_PDL_TAIL
#endif
#include "spark_roce.h"
#include "spark_kernels.cuh"
#include "spark_engine_kernels.cuh"
#ifdef BE_HAS_BLACKWELL
#include "blackwell_dispatch.h"
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef BE_HAS_CUBLASLT
#include <cublasLt.h>
#endif

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <map>
#include <memory>
#include <new>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>
#include <set>

using namespace bloodengine::spark;
using namespace bloodengine::spark::eng;

namespace {

/* ============================================================================
 * 1. Minimal Self-Contained JSON Parser (Safetensors Headers & config.json)
 * ============================================================================ */
struct JVal {
    enum Kind { JNull, JBool, JNum, JStr, JArr, JObj } kind = JNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;

    bool has(const std::string& k) const { return kind == JObj && obj.find(k) != obj.end(); }
    // An optional setting written as null counts as not given.
    bool has_value(const std::string& k) const {
        const JVal* v = get(k);
        return v && v->kind != JNull;
    }
    const JVal* get(const std::string& k) const {
        if (kind != JObj) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    int64_t get_i64(const std::string& k, int64_t def = 0) const {
        const JVal* v = get(k);
        return (v && v->kind == JNum) ? static_cast<int64_t>(llround(v->num)) : def;
    }
    double get_f64(const std::string& k, double def = 0.0) const {
        const JVal* v = get(k);
        return (v && v->kind == JNum) ? v->num : def;
    }
    bool get_bool(const std::string& k, bool def = false) const {
        const JVal* v = get(k);
        return (v && v->kind == JBool) ? v->b : def;
    }
    std::string get_str(const std::string& k, const std::string& def = "") const {
        const JVal* v = get(k);
        return (v && v->kind == JStr) ? v->str : def;
    }
};

struct JsonParser {
    const char* s;
    size_t len;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) ++pos;
    }
    bool parse_string(std::string& out) {
        if (pos >= len || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < len && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < len) {
                ++pos;
                char c = s[pos++];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else if (c == 'r') out.push_back('\r');
                else out.push_back(c);
            } else {
                out.push_back(s[pos++]);
            }
        }
        if (pos >= len || s[pos] != '"') return false;
        ++pos;
        return true;
    }
    bool parse_val(JVal& v) {
        skip_ws();
        if (pos >= len) return false;
        char c = s[pos];
        if (c == '"') { v.kind = JVal::JStr; return parse_string(v.str); }
        if (c == '{') {
            v.kind = JVal::JObj;
            ++pos;
            skip_ws();
            if (pos < len && s[pos] == '}') { ++pos; return true; }
            while (pos < len) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (pos >= len || s[pos] != ':') return false;
                ++pos;
                JVal child;
                if (!parse_val(child)) return false;
                v.obj[std::move(key)] = std::move(child);
                skip_ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == '}') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.kind = JVal::JArr;
            ++pos;
            skip_ws();
            if (pos < len && s[pos] == ']') { ++pos; return true; }
            while (pos < len) {
                JVal child;
                if (!parse_val(child)) return false;
                v.arr.push_back(std::move(child));
                skip_ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == ']') { ++pos; return true; }
                return false;
            }
            return false;
        }
        if (c == 't' && pos + 4 <= len && memcmp(s + pos, "true", 4) == 0) {
            v.kind = JVal::JBool; v.b = true; pos += 4; return true;
        }
        if (c == 'f' && pos + 5 <= len && memcmp(s + pos, "false", 5) == 0) {
            v.kind = JVal::JBool; v.b = false; pos += 5; return true;
        }
        if (c == 'n' && pos + 4 <= len && memcmp(s + pos, "null", 4) == 0) {
            v.kind = JVal::JNull; pos += 4; return true;
        }
        char* endp = nullptr;
        v.num = strtod(s + pos, &endp);
        if (endp == s + pos) return false;
        v.kind = JVal::JNum;
        pos = static_cast<size_t>(endp - s);
        return true;
    }
};

static bool parse_json(const std::string& text, JVal& out) {
    JsonParser p{ text.data(), text.size(), 0 };
    return p.parse_val(out);
}

static bool read_file_text(const std::string& path, std::string& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return false; }
    out.resize(static_cast<size_t>(sz));
    size_t n = fread(out.data(), 1, out.size(), f);
#if defined(__linux__)
    const int fd = fileno(f);
    if (fd >= 0) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    fclose(f);
    return n == out.size();
}

static std::vector<int32_t> read_eos_ids(const JVal& cfg, uint32_t vocab_size) {
    std::vector<int32_t> ids;
    const JVal* eos = cfg.get("eos_token_id");
    if (!eos) return ids;
    auto add = [&](const JVal& v) {
        if (v.kind == JVal::JNum && v.num >= 0 && v.num < vocab_size &&
            v.num <= INT32_MAX && std::floor(v.num) == v.num) {
            ids.push_back(static_cast<int32_t>(v.num));
        }
    };
    if (eos->kind == JVal::JArr) {
        for (const auto& id : eos->arr) add(id);
    } else {
        add(*eos);
    }
    return ids;
}

/* True file-backed page cache (`Cached - Shmem` from `/proc/meminfo`).
 * Linux accounts anonymous `Shmem` (including ~42-44 MB CUDA primary-context driver shmem)
 * inside `Cached:`; subtracting `Shmem:` isolates real model-file page-cache growth. */
static uint64_t read_cached_kb() {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t cached = 0, shmem = 0;
    bool got_c = false, got_s = false;
    while (fgets(line, sizeof(line), f)) {
        if (!got_c && strncmp(line, "Cached:", 7) == 0) {
            unsigned long long v = 0;
            if (sscanf(line + 7, "%llu", &v) == 1) { cached = static_cast<uint64_t>(v); got_c = true; }
        } else if (!got_s && strncmp(line, "Shmem:", 6) == 0) {
            unsigned long long v = 0;
            if (sscanf(line + 6, "%llu", &v) == 1) { shmem = static_cast<uint64_t>(v); got_s = true; }
        }
        if (got_c && got_s) break;
    }
    fclose(f);
    return (cached > shmem) ? (cached - shmem) : 0ULL;
}

static uint64_t read_memavailable_kb() {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long v = 0;
            if (sscanf(line + 13, "%llu", &v) == 1) kb = static_cast<uint64_t>(v);
            break;
        }
    }
    fclose(f);
    return kb;
}

/* Zero-Root GB10 UMA Fast-Page Decoy Guard:
 * Drains fragmented low-order buddy pages with temporary 1 GiB decoys before allocating persistent
 * weight/KV slabs so weights land on contiguous high-order LPDDR5X pages (+10-12% decode BW), then
 * releases all decoys immediately on scope exit with zero net UMA overhead! */
struct BeFastPageGuard {
    std::vector<void*> decoys;
    static uint64_t estimate_model_kb(const char* path, uint32_t tp_ws) {
        if (!path || !path[0]) return 0ULL;
        struct stat st{};
        if (stat(path, &st) != 0) return 0ULL;
        uint64_t total_bytes = 0ULL;
        if (S_ISREG(st.st_mode)) {
            total_bytes = static_cast<uint64_t>(st.st_size);
        } else if (S_ISDIR(st.st_mode)) {
            DIR* d = opendir(path);
            if (d) {
                while (struct dirent* ent = readdir(d)) {
                    const char* n = ent->d_name;
                    const size_t nl = strlen(n);
                    if ((nl > 12 && strcmp(n + nl - 12, ".safetensors") == 0) ||
                        (nl > 5  && strcmp(n + nl - 5,  ".gguf") == 0)) {
                        std::string fp = std::string(path) + "/" + n;
                        struct stat fst{};
                        if (stat(fp.c_str(), &fst) == 0 && S_ISREG(fst.st_mode)) {
                            total_bytes += static_cast<uint64_t>(fst.st_size);
                        }
                    }
                }
                closedir(d);
            }
        }
        const uint32_t div = std::max<uint32_t>(1u, tp_ws);
        return (total_bytes / div) >> 10u;
    }
    explicit BeFastPageGuard(const char* model_path = nullptr, uint32_t tp_ws = 1u) {
        const char* env = std::getenv("BE_FAST_PAGES");
        if (env && env[0] == '0') return;
        int is_uma = 0;
        if (cudaDeviceGetAttribute(&is_uma, cudaDevAttrIntegrated, 0) != cudaSuccess || !is_uma) return;
        constexpr uint64_t kKeepFreeKb = 24ULL << 20; /* Never drain below 24 GiB headroom after model weights */
        constexpr size_t   kSlabBytes  = 1ULL << 30;  /* 1 GiB decoy slabs */
        constexpr int      kMaxSlabs   = 12;
        const uint64_t est_rank_kb = estimate_model_kb(model_path, tp_ws);
        const uint64_t init_avail_kb = read_memavailable_kb();
        if (init_avail_kb <= est_rank_kb + kKeepFreeKb + (1ULL << 20)) return;
        const uint64_t budget_slabs = (init_avail_kb - est_rank_kb - kKeepFreeKb) >> 20u;
        const int max_slabs = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(kMaxSlabs), budget_slabs));
        for (int i = 0; i < max_slabs; ++i) {
            uint64_t avail_kb = read_memavailable_kb();
            if (avail_kb <= est_rank_kb + kKeepFreeKb + (1ULL << 20)) break;
            void* p = nullptr;
            if (cudaMalloc(&p, kSlabBytes) != cudaSuccess || !p) break;
            cudaMemset(p, 0, kSlabBytes); /* Full physical page fault drains fragmented buddy pages for +10-12% UMA BW! */
            decoys.push_back(p);
        }
        if (!decoys.empty()) cudaDeviceSynchronize();
    }
    ~BeFastPageGuard() {
        for (void* p : decoys) cudaFree(p);
        decoys.clear();
    }
};

/* Persistent zero-page-cache O_DIRECT FD cache + reusable 4K-aligned staging buffer.
 * Eliminates thousands of open()/posix_memalign()/close() syscalls during multi-shard model load
 * and keeps Linux /proc/meminfo Cached delta near 0.0 MiB. */
struct DioSliceCache {
    struct FdEnt { int fd; bool is_dio; size_t file_sz; uint64_t version; uint32_t dio_align; };

    // Identify the local file we actually opened, including in-place rewrites.
    static uint64_t file_version(const struct stat& st) {
        const uint64_t fields[] = { uint64_t(st.st_dev), uint64_t(st.st_ino), uint64_t(st.st_size),
            uint64_t(st.st_mtim.tv_sec), uint64_t(st.st_mtim.tv_nsec),
            uint64_t(st.st_ctim.tv_sec), uint64_t(st.st_ctim.tv_nsec) };
        return be_ssd_fnv1a_64(fields, sizeof(fields));
    }
    std::unordered_map<std::string, FdEnt> fds;
    void* buf = nullptr;
    size_t buf_cap = 0;

    void drop_page_cache_and_close() {
        for (auto& kv : fds) {
            if (kv.second.fd >= 0) {
#if defined(__linux__)
                (void)posix_fadvise(kv.second.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                close(kv.second.fd);
                kv.second.fd = -1;
            }
        }
        fds.clear();
        if (buf) {
            free(buf);
            buf = nullptr;
            buf_cap = 0;
        }
    }

    ~DioSliceCache() {
        drop_page_cache_and_close();
    }

    bool read_slice(const std::string& path, uint64_t off, void* dst, size_t len, bool use_dio) {
        if (len == 0) return true;
        auto it = fds.find(path);
        if (it == fds.end()) {
            int fd = -1;
            bool is_dio = false;
            if (use_dio && be_spark_dio_open_readonly(path.c_str(), &fd) == BE_OK) {
                is_dio = true;
            } else {
                fd = open(path.c_str(), O_RDONLY);
            }
            if (fd < 0) return false;
            struct stat st{};
            uint64_t version = fstat(fd, &st) == 0 ? file_version(st) : 0;
            uint32_t dio_align = is_dio ? be_spark_dio_query_align(fd) : BE_SPARK_DIO_ALIGN;
            if (dio_align == 0u || (dio_align & (dio_align - 1u)) != 0u) dio_align = BE_SPARK_DIO_ALIGN;
            it = fds.emplace(path, FdEnt{ fd, is_dio, static_cast<size_t>(st.st_size), version, dio_align }).first;
        }
        const FdEnt& fe = it->second;
        if (fe.is_dio) {
            const uint64_t align_sz = fe.dio_align ? static_cast<uint64_t>(fe.dio_align) : static_cast<uint64_t>(BE_SPARK_DIO_ALIGN);
            const uint64_t amask = align_sz - 1ULL;
            uint64_t a_off = off & ~amask;
            size_t head = static_cast<size_t>(off - a_off);
            size_t a_len = static_cast<size_t>((static_cast<uint64_t>(head) + len + amask) & ~amask);
            size_t max_a = (fe.file_sz > a_off) ? static_cast<size_t>((fe.file_sz - a_off + amask) & ~amask) : 0;
            size_t actual_read_len = std::min(a_len, max_a);
            if (actual_read_len > buf_cap) {
                if (buf) free(buf);
                buf = nullptr;
                size_t new_cap = std::max(actual_read_len, static_cast<size_t>(32ULL << 20));
                size_t mem_align = std::max<size_t>(static_cast<size_t>(align_sz), 4096u);
                if (posix_memalign(&buf, mem_align, new_cap) != 0) { buf_cap = 0; return false; }
                buf_cap = new_cap;
            }
            size_t done = 0;
            while (done < actual_read_len) {
                size_t chunk = std::min<size_t>(actual_read_len - done, 16ULL << 20);
                ssize_t n = pread(fe.fd, static_cast<uint8_t*>(buf) + done, chunk, static_cast<off_t>(a_off + done));
                if (n <= 0) break;
                done += static_cast<size_t>(n);
            }
            if (done >= head + len) {
                memcpy(dst, static_cast<uint8_t*>(buf) + head, len);
                return true;
            }
        }
        size_t done = 0;
        while (done < len) {
            ssize_t n = pread(fe.fd, static_cast<uint8_t*>(dst) + done, len - done, static_cast<off_t>(off + done));
            if (n <= 0) return false;
            done += static_cast<size_t>(n);
        }
        return true;
    }
};

static bool read_file_slice_dio(const std::string& path, uint64_t off, void* dst, size_t len, bool use_dio) {
    DioSliceCache tmp;
    return tmp.read_slice(path, off, dst, len, use_dio);
}

/* ============================================================================
 * 2. Unified Tensor Index (Multi-Shard Safetensors & Native GGUF v2/v3)
 * ============================================================================ */
struct TensorEntry {
    std::string file;
    std::string dtype; /* F32, BF16, F16, U32, I32, GGUF_Q4_0, GGUF_Q8_0 */
    std::vector<uint64_t> shape;
    uint64_t data_off = 0;
    uint64_t byte_len = 0;
};

struct TensorLoadError { std::string name; };
struct OutOfMemory : TensorLoadError {};

struct TensorStore {
    bool is_gguf = false;
    bool use_dio = true;
    mutable DioSliceCache dio;
    mutable std::unordered_map<std::string, TensorEntry> map;
    mutable std::string indexed_dir;
    /* Tensors of files that the index leaves out: missing shards, other files, old copies. */
    mutable std::vector<std::unordered_map<std::string, TensorEntry>> unindexed;
    std::vector<std::string> absent; // Named by the index, but in no file of the directory.
    std::map<std::string, std::string> gguf_str_kv;
    std::map<std::string, uint64_t>    gguf_u64_kv;
    std::map<std::string, double>      gguf_f64_kv;
    std::map<std::string, std::vector<uint64_t>> gguf_u64_arr_kv;

    bool has(const std::string& name) const { return map.find(name) != map.end(); }
    const TensorEntry* get(const std::string& name) const {
        auto it = map.find(name);
        return (it == map.end()) ? nullptr : &it->second;
    }

    bool index_safetensors_dir(const std::string& dir) {
        std::set<std::string> files;
        const std::string index_path = dir + "/model.safetensors.index.json";
        struct stat st{};
        JVal index;
        const JVal* weights = nullptr;
        if (lstat(index_path.c_str(), &st) == 0 || errno != ENOENT) {
            std::string text;
            if (read_file_text(index_path, text) && parse_json(text, index)) {
                weights = index.get("weight_map");
            }
            if (weights && weights->kind == JVal::JObj) {
                for (const auto& kv : weights->obj) {
                    const std::string& name = kv.second.str;
                    if (kv.second.kind != JVal::JStr || name.empty() || name.front() == '/' ||
                        ("/" + name + "/").find("/../") != std::string::npos) {
                        files.clear();
                        break;
                    }
                    files.insert(name);
                }
            }
            if (!files.empty() && index_safetensors_files(dir, files, weights)) {
                bool complete = true;
                for (const auto& kv : weights->obj) {
                    const auto* tensor = get(kv.first);
                    if (!tensor || tensor->file != dir + "/" + kv.second.str) {
                        complete = false;
                        break;
                    }
                }
                if (complete) {
                    indexed_dir = dir;
                    return true;
                }
            }
            // Repacked directories can still have a complete set of renamed weights.
            fprintf(stderr, "Spark: stale or invalid model.safetensors.index.json, scanning directory\n");
            map.clear();
        }
        const bool found = scan_safetensors_dir(dir);
        if (weights && weights->kind == JVal::JObj)
            for (const auto& kv : weights->obj)
                if (!has(kv.first)) absent.push_back(kv.first);
        return found;
    }
    // Stop for a part that did not load although the index names it, as after an interrupted download.
    void require(bool loaded, const std::string& part) const {
        for (const auto& name : absent)
            if (!loaded && name.find(part) != std::string::npos) throw TensorLoadError{name};
    }

    // Read the files that the index leaves out. Shards of the indexed set come before other names,
    // and files that repeat an indexed tensor are old copies. An unreadable file is skipped alone.
    void read_unindexed() const {
        if (!unindexed.empty()) return;
        unindexed.resize(3);
        std::set<std::string> indexed;
        for (const auto& kv : map) indexed.insert(kv.second.file.substr(indexed_dir.size() + 1));
        for (const auto& name : list_safetensors(indexed_dir)) {
            if (indexed.count(name)) continue;
            TensorStore file;
            if (!file.index_safetensors_files(indexed_dir, {name}, nullptr)) {
                fprintf(stderr, "Spark: cannot read %s, skipping it\n", name.c_str());
                continue;
            }
            size_t rank = 1;
            for (const auto& known : indexed) {
                const size_t of = known.rfind("-of-"), number = known.rfind('-', of - 1);
                if (of == std::string::npos || of == 0 || number == std::string::npos) continue;
                if (name.size() == known.size() && !name.compare(0, number, known, 0, number) &&
                    !name.compare(of, std::string::npos, known, of, std::string::npos)) rank = 0;
            }
            for (const auto& kv : file.map) if (has(kv.first)) { rank = 2; break; }
            for (const auto& kv : file.map) unindexed[rank][kv.first] = kv.second;
        }
    }

    static bool is_weight(const std::string& tensor) {
        std::string spelling, module;
        return !projections(tensor, spelling, module).empty();
    }

    // The matrix or norm that a bias, scale or the like belongs to.
    static std::string owner_of(const std::string& tensor) {
        std::string owner = tensor.substr(0, tensor.rfind('.'));
        if (owner.size() > 7 && !owner.compare(owner.size() - 7, 7, ".weight")) owner.resize(owner.size() - 7); // .weight.absmax
        return owner;
    }

    // Scales beside a plain float weight are left over from another form, and so are signs that came with them.
    bool fits_weight(const std::string& tensor) const {
        const std::string owner = owner_of(tensor), scales = owner + ".scales";
        const TensorEntry* weight = get(owner + ".weight");
        if (!weight || (weight->dtype != "F32" && weight->dtype != "F16" && weight->dtype != "BF16")) return true;
        if (tensor == owner + ".signs")
            return std::none_of(unindexed.begin(), unindexed.end(), [&](const auto& files) { return files.count(scales); });
        // bitsandbytes can pack 4-bit weights into one column of a float type.
        if (!tensor.compare(0, owner.size() + 8, owner + ".weight.")) return weight->shape.size() != 2 || weight->shape[1] == 1;
        return tensor != scales && tensor != owner + ".biases";
    }

    static void report_unindexed(const std::map<std::string, TensorEntry>& found) {
        if (!found.empty()) fprintf(stderr, "Spark: incomplete model.safetensors.index.json, found %s (%zu tensors) by scanning directory\n",
                                    found.begin()->first.c_str(), found.size());
    }

    // Look for one weight that the index leaves out, in old copies last. Its scales can be in another file.
    void find_unindexed(const std::string& prefix) const {
        if (indexed_dir.empty()) return;
        read_unindexed();
        std::map<std::string, TensorEntry> found;
        size_t own = 0;
        for (; own < unindexed.size(); ++own) {
            for (const auto& kv : unindexed[own])
                if (!kv.first.compare(0, prefix.size(), prefix) && !has(kv.first) && is_weight(kv.first)) found.insert(kv);
            if (!found.empty()) break;
        }
        if (found.empty()) return;
        map.insert(found.begin(), found.end());
        for (const size_t rank : {own, size_t(0), size_t(1)})
            for (const auto& kv : unindexed[rank])
                if (!kv.first.compare(0, prefix.size(), prefix) && !has(kv.first) && !is_weight(kv.first) && fits_weight(kv.first)) {
                    found.insert(kv);
                    map.insert(kv);
                }
        report_unindexed(found);
    }

    // The projection or norm that a tensor holds, under one name for every spelling the loader knows.
    // `spelling` tells those apart, where a layer's experts count as one. `module` is the full name.
    static std::vector<std::string> projections(const std::string& tensor, std::string& spelling, std::string& module) {
        static const char* const codecs[] = {".weight", ".qweight", ".weight_packed", "._weight_qdata", ".trellis", ".tq2_packed", ".jt_packed"};
        module.clear();
        for (const char* c : codecs) {
            const size_t len = strlen(c);
            if (tensor.size() > len && !tensor.compare(tensor.size() - len, len, c)) { module = tensor.substr(0, tensor.size() - len); break; }
        }
        if (module.empty()) return {}; // Biases, scales and the like belong to a weight and never compete with it.
        spelling = module;
        const size_t expert = spelling.find(".experts.");
        if (expert != std::string::npos) {
            const size_t end = spelling.find('.', expert + 9);
            if (end != std::string::npos) spelling.erase(expert + 8, end - expert - 8);
        }
        std::string base = spelling;
        for (const auto& alias : {std::make_pair(".switch_mlp.", ".experts."), std::make_pair(".feed_forward.", ".mlp."),
                                  std::make_pair(".block_sparse_moe.", ".mlp."), std::make_pair(".shared_experts", ".shared_expert")}) {
            const size_t at = base.find(alias.first);
            if (at != std::string::npos) base.replace(at, strlen(alias.first), alias.second);
        }
        const size_t dot = base.rfind('.') + 1;
        const std::string name = base.substr(dot);
        base.resize(dot);
        if (name == "qkv_proj") return {base + "q_proj", base + "k_proj", base + "v_proj"};
        if (name == "gate_up_proj") return {base + "gate_proj", base + "up_proj"};
        static const char* const aliases[][2] = {
            {"w1", "gate_proj"}, {"w2", "down_proj"}, {"w3", "up_proj"}, {"out_proj", "o_proj"},
            {"operator_norm", "input_layernorm"}, {"ffn_norm", "post_attention_layernorm"}, {"embedding_norm", "norm"}};
        for (const auto& alias : aliases) if (name == alias[0]) return {base + alias[1]};
        return {base + name};
    }

    // Add the files that the index leaves out, but not old copies, and no second form of a projection.
    void find_left_out_files(const std::string& prefix) const {
        if (indexed_dir.empty()) return;
        read_unindexed();
        std::map<std::string, std::string> spellings;
        std::set<std::string> modules;
        std::string spelling, module;
        auto note = [&](const std::string& tensor) {
            for (const auto& projection : projections(tensor, spelling, module)) spellings[projection] = spelling;
            if (!module.empty()) modules.insert(module);
        };
        for (const auto& kv : map) note(kv.first);
        std::map<std::string, TensorEntry> added;
        std::set<std::string> second_forms[2];
        for (size_t rank = 0; rank < 2; ++rank) {
            for (const auto& kv : unindexed[rank])
                for (const auto& projection : projections(kv.first, spelling, module)) {
                    auto it = spellings.find(projection);
                    if (modules.count(module) || (it != spellings.end() && it->second != spelling)) second_forms[rank].insert(module);
                }
            std::map<std::string, TensorEntry> found;
            for (const auto& kv : unindexed[rank])
                if (!kv.first.compare(0, prefix.size(), prefix) && !has(kv.first) && is_weight(kv.first) &&
                    !second_forms[rank].count(kv.first.substr(0, kv.first.rfind('.')))) found.insert(kv);
            map.insert(found.begin(), found.end());
            added.insert(found.begin(), found.end());
            for (const auto& kv : found) note(kv.first);
        }
        // Biases and scales come after all weights, because they must fit the weight that was chosen.
        for (size_t rank = 0; rank < 2; ++rank)
            for (const auto& kv : unindexed[rank])
                if (!kv.first.compare(0, prefix.size(), prefix) && !has(kv.first) && !is_weight(kv.first) &&
                    !second_forms[rank].count(owner_of(kv.first)) && fits_weight(kv.first)) {
                    map.insert(kv);
                    added.insert(kv);
                }
        report_unindexed(added);
    }

    static std::set<std::string> list_safetensors(const std::string& dir) {
        std::set<std::string> files;
        DIR* d = opendir(dir.c_str());
        if (!d) return files;
        while (struct dirent* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") files.insert(n);
        }
        closedir(d);
        return files;
    }

    bool scan_safetensors_dir(const std::string& dir) {
        return index_safetensors_files(dir, list_safetensors(dir), nullptr);
    }

    bool index_safetensors_files(const std::string& dir, const std::set<std::string>& files,
                                 const JVal* weights) {
        for (const auto& name : files) {
            const std::string fp = dir + "/" + name;
            struct stat st{};
            if (stat(fp.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                if (weights && errno == ENOENT) {
                    fprintf(stderr, "Spark: warning: model.safetensors.index.json names missing safetensors file %s\n", name.c_str());
                } else {
                    fprintf(stderr, "Spark: cannot stat safetensors file %s\n", name.c_str());
                }
                return false;
            }
            const uint64_t file_size = static_cast<uint64_t>(st.st_size);
            if (file_size == 0ULL) {
                fprintf(stderr, "Spark: safetensors file %s is empty\n", name.c_str());
                return false;
            }
            if (file_size < 8ULL) {
                fprintf(stderr, "Spark: safetensors file %s is truncated (%llu bytes, header length missing)\n",
                        name.c_str(), static_cast<unsigned long long>(file_size));
                return false;
            }
            FILE* f = fopen(fp.c_str(), "rb");
            if (!f) {
                fprintf(stderr, "Spark: cannot open safetensors file %s\n", name.c_str());
                return false;
            }
            uint64_t hlen = 0;
            if (fread(&hlen, 8, 1, f) != 1 || hlen == 0) {
                fprintf(stderr, "Spark: safetensors file %s has empty or unreadable header length\n", name.c_str());
                fclose(f);
                return false;
            }
            if (hlen > (128ULL << 20)) {
                fprintf(stderr, "Spark: safetensors file %s header size %llu exceeds 128 MiB limit\n",
                        name.c_str(), static_cast<unsigned long long>(hlen));
                fclose(f);
                return false;
            }
            if (hlen > file_size - 8ULL) {
                fprintf(stderr, "Spark: safetensors file %s is truncated inside header (need %llu bytes, file has %llu)\n",
                        name.c_str(), static_cast<unsigned long long>(8ULL + hlen),
                        static_cast<unsigned long long>(file_size));
                fclose(f);
                return false;
            }
            std::string htxt(hlen, '\0');
            if (fread(htxt.data(), 1, hlen, f) != hlen) {
                fprintf(stderr, "Spark: safetensors file %s short read inside header\n", name.c_str());
#if defined(__linux__)
                if (fileno(f) >= 0) (void)posix_fadvise(fileno(f), 0, 0, POSIX_FADV_DONTNEED);
#endif
                fclose(f);
                return false;
            }
#if defined(__linux__)
            if (fileno(f) >= 0) (void)posix_fadvise(fileno(f), 0, 0, POSIX_FADV_DONTNEED);
#endif
            fclose(f);
            JVal hdr;
            if (!parse_json(htxt, hdr) || hdr.kind != JVal::JObj) {
                fprintf(stderr, "Spark: safetensors file %s header is not a valid JSON object\n", name.c_str());
                return false;
            }
            uint64_t base = 8ULL + hlen;
            for (const auto& kv : hdr.obj) {
                if (kv.first == "__metadata__" || kv.second.kind != JVal::JObj) continue;
                // Keep the indexed copy if a later shard repeats this tensor.
                if (weights) {
                    const auto* prior = get(kv.first);
                    const auto* owner = weights->get(kv.first);
                    if (prior && owner && prior->file == dir + "/" + owner->str) continue;
                }
                TensorEntry te;
                te.file = fp;
                te.dtype = kv.second.get_str("dtype");
                if (te.dtype.empty()) {
                    fprintf(stderr, "Spark: safetensors entry %s in %s has empty dtype\n", kv.first.c_str(), name.c_str());
                    return false;
                }
                if (const JVal* sh = kv.second.get("shape")) {
                    if (sh->kind != JVal::JArr) return false;
                    for (const auto& x : sh->arr) {
                        if (x.kind != JVal::JNum || !std::isfinite(x.num) || x.num < 0.0) {
                            fprintf(stderr, "Spark: safetensors entry %s in %s has invalid shape\n", kv.first.c_str(), name.c_str());
                            return false;
                        }
                        te.shape.push_back(static_cast<uint64_t>(llround(x.num)));
                    }
                }
                const JVal* ofs = kv.second.get("data_offsets");
                if (!ofs || ofs->kind != JVal::JArr || ofs->arr.size() != 2 ||
                    ofs->arr[0].kind != JVal::JNum || ofs->arr[1].kind != JVal::JNum ||
                    !std::isfinite(ofs->arr[0].num) || !std::isfinite(ofs->arr[1].num) ||
                    ofs->arr[0].num < 0.0 || ofs->arr[1].num < 0.0) {
                    fprintf(stderr, "Spark: safetensors entry %s in %s has invalid data_offsets\n", kv.first.c_str(), name.c_str());
                    return false;
                }
                uint64_t s0 = static_cast<uint64_t>(llround(ofs->arr[0].num));
                uint64_t s1 = static_cast<uint64_t>(llround(ofs->arr[1].num));
                if (s1 < s0 || s0 > file_size - base || s1 > file_size - base) {
                    fprintf(stderr, "Spark: safetensors entry %s in %s has out-of-bounds data_offsets [%llu, %llu] (payload %llu)\n",
                            kv.first.c_str(), name.c_str(),
                            static_cast<unsigned long long>(s0), static_cast<unsigned long long>(s1),
                            static_cast<unsigned long long>(file_size - base));
                    return false;
                }
                te.data_off = base + s0;
                te.byte_len = s1 - s0;
                map[kv.first] = std::move(te);
            }
        }
        return !map.empty();
    }

    static bool gguf_skip_val(FILE* f, uint32_t vtype, std::string* s_out, uint64_t* u_out, double* f_out, std::vector<uint64_t>* arr_out = nullptr) {
        auto rd = [&](void* p, size_t n) { return fread(p, 1, n, f) == n; };
        switch (vtype) {
            case 0: { uint8_t x; if (!rd(&x, 1)) return false; if (u_out) *u_out = x; return true; }
            case 1: { int8_t x; if (!rd(&x, 1)) return false; if (u_out) *u_out = static_cast<uint64_t>(x); return true; }
            case 2: { uint16_t x; if (!rd(&x, 2)) return false; if (u_out) *u_out = x; return true; }
            case 3: { int16_t x; if (!rd(&x, 2)) return false; if (u_out) *u_out = static_cast<uint64_t>(x); return true; }
            case 4: { uint32_t x; if (!rd(&x, 4)) return false; if (u_out) *u_out = x; return true; }
            case 5: { int32_t x; if (!rd(&x, 4)) return false; if (u_out) *u_out = static_cast<uint64_t>(x); return true; }
            case 6: { float x; if (!rd(&x, 4)) return false; if (f_out) *f_out = x; return true; }
            case 7: { uint8_t x; if (!rd(&x, 1)) return false; if (u_out) *u_out = x; return true; }
            case 8: {
                uint64_t sl = 0; if (!rd(&sl, 8)) return false;
                if (s_out) { s_out->resize(sl); return sl == 0 || rd(s_out->data(), sl); }
                return fseek(f, static_cast<long>(sl), SEEK_CUR) == 0;
            }
            case 9: {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!rd(&et, 4) || !rd(&cnt, 8)) return false;
                const bool cap_u = (arr_out != nullptr) && (cnt <= 256ULL) &&
                    (et == 0u || et == 1u || et == 2u || et == 3u || et == 4u || et == 5u || et == 7u || et == 10u || et == 11u);
                if (cap_u) arr_out->reserve(static_cast<size_t>(cnt));
                for (uint64_t i = 0; i < cnt; ++i) {
                    uint64_t eu = 0;
                    if (!gguf_skip_val(f, et, nullptr, cap_u ? &eu : nullptr, nullptr, nullptr)) return false;
                    if (cap_u) arr_out->push_back(eu);
                }
                return true;
            }
            case 10: { uint64_t x; if (!rd(&x, 8)) return false; if (u_out) *u_out = x; return true; }
            case 11: { int64_t x; if (!rd(&x, 8)) return false; if (u_out) *u_out = static_cast<uint64_t>(x); return true; }
            case 12: { double x; if (!rd(&x, 8)) return false; if (f_out) *f_out = x; return true; }
            default: return false;
        }
    }

    bool index_gguf_file(const std::string& path) {
        is_gguf = true;
        auto index_one_gguf = [&](const std::string& fpath, bool parse_kv) -> bool {
            struct stat st{};
            if (stat(fpath.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                fprintf(stderr, "Spark: cannot stat GGUF file %s\n", fpath.c_str());
                return false;
            }
            const uint64_t file_size = static_cast<uint64_t>(st.st_size);
            FILE* f = fopen(fpath.c_str(), "rb");
            if (!f) {
                fprintf(stderr, "Spark: cannot open GGUF file %s\n", fpath.c_str());
                return false;
            }
            char magic[4]; uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0;
            if (fread(magic, 1, 4, f) != 4) {
                fprintf(stderr, "Spark: GGUF file %s is truncated (missing GGUF header magic)\n", fpath.c_str());
                fclose(f);
                return false;
            }
            if (memcmp(magic, "GGUF", 4) != 0) {
                fprintf(stderr, "Spark: %s is not a GGUF file (bad magic)\n", fpath.c_str());
                fclose(f);
                return false;
            }
            if (fread(&ver, 4, 1, f) != 1 || fread(&n_tensors, 8, 1, f) != 1 || fread(&n_kv, 8, 1, f) != 1) {
                fprintf(stderr, "Spark: GGUF file %s is truncated inside header\n", fpath.c_str());
                fclose(f);
                return false;
            }
            if (n_tensors > (1ULL << 22) || n_kv > (1ULL << 22)) {
                fprintf(stderr, "Spark: GGUF file %s header counts out of range (tensors=%llu, kv=%llu)\n",
                        fpath.c_str(), static_cast<unsigned long long>(n_tensors), static_cast<unsigned long long>(n_kv));
                fclose(f);
                return false;
            }
            uint64_t align = 32;
            for (uint64_t i = 0; i < n_kv; ++i) {
                uint64_t klen = 0; uint32_t vtype = 0;
                if (fread(&klen, 8, 1, f) != 1 || klen > (1ULL << 20)) {
                    fprintf(stderr, "Spark: GGUF file %s is truncated or invalid inside header KV table\n", fpath.c_str());
                    fclose(f);
                    return false;
                }
                std::string key(klen, '\0');
                if (klen && fread(key.data(), 1, klen, f) != klen) {
                    fprintf(stderr, "Spark: GGUF file %s is truncated inside header KV key\n", fpath.c_str());
                    fclose(f);
                    return false;
                }
                if (fread(&vtype, 4, 1, f) != 1) {
                    fprintf(stderr, "Spark: GGUF file %s is truncated inside header KV type for %s\n", fpath.c_str(), key.c_str());
                    fclose(f);
                    return false;
                }
                std::string sv; uint64_t uv = 0; double fv = 0.0;
                std::vector<uint64_t> av;
                if (!gguf_skip_val(f, vtype, (vtype == 8) ? &sv : nullptr, &uv, &fv, (vtype == 9) ? &av : nullptr)) {
                    fprintf(stderr, "Spark: GGUF file %s is truncated or invalid inside header KV value for %s\n", fpath.c_str(), key.c_str());
                    fclose(f);
                    return false;
                }
                if (key == "general.alignment" && uv > 0) {
                    if ((uv & (uv - 1ULL)) != 0ULL || uv > (1ULL << 20)) {
                        fprintf(stderr, "Spark: GGUF file %s has invalid general.alignment %llu\n",
                                fpath.c_str(), static_cast<unsigned long long>(uv));
                        fclose(f);
                        return false;
                    }
                    align = uv;
                }
                if (!parse_kv) continue;
                // A skipped array or nonstandard pattern must suppress schedule inference.
                if (key.find(".attention.sliding_window") != std::string::npos && vtype != 4 && vtype != 10) {
                    gguf_u64_kv[key] = UINT64_MAX;
                    if (vtype == 9 && !av.empty()) gguf_u64_arr_kv[key] = std::move(av);
                } else if (vtype == 8) gguf_str_kv[key] = sv;
                else if (vtype == 6 || vtype == 12) gguf_f64_kv[key] = fv;
                else if (vtype == 9) {
                    if (!av.empty()) gguf_u64_arr_kv[key] = std::move(av);
                } else {
                    if (vtype == 7 && (key == "tokenizer.ggml.eos_token_id" ||
                                       key == "tokenizer.ggml.eot_token_id" ||
                                       key == "tokenizer.ggml.eom_token_id")) continue;
                    gguf_u64_kv[key] = uv;
                }
            }
            struct RawT { std::string name; std::vector<uint64_t> dims; uint32_t gtype; uint64_t rel_off; };
            std::vector<RawT> raw(n_tensors);
            for (uint64_t i = 0; i < n_tensors; ++i) {
                uint64_t nlen = 0; uint32_t nd = 0;
                if (fread(&nlen, 8, 1, f) != 1 || nlen > (1ULL << 20)) {
                    fprintf(stderr, "Spark: GGUF file %s is truncated inside tensor header table\n", fpath.c_str());
                    fclose(f);
                    return false;
                }
                raw[i].name.resize(nlen);
                if (nlen && fread(raw[i].name.data(), 1, nlen, f) != nlen) {
                    fprintf(stderr, "Spark: GGUF file %s is truncated inside tensor name\n", fpath.c_str());
                    fclose(f);
                    return false;
                }
                if (fread(&nd, 4, 1, f) != 1 || nd > 8u) {
                    fprintf(stderr, "Spark: GGUF file %s is truncated or has invalid rank for tensor %s\n", fpath.c_str(), raw[i].name.c_str());
                    fclose(f);
                    return false;
                }
                raw[i].dims.resize(nd);
                for (uint32_t d = 0; d < nd; ++d) {
                    if (fread(&raw[i].dims[d], 8, 1, f) != 1) {
                        fprintf(stderr, "Spark: GGUF file %s is truncated inside dims of tensor %s\n", fpath.c_str(), raw[i].name.c_str());
                        fclose(f);
                        return false;
                    }
                }
                if (fread(&raw[i].gtype, 4, 1, f) != 1 || fread(&raw[i].rel_off, 8, 1, f) != 1) {
                    fprintf(stderr, "Spark: GGUF file %s is truncated inside metadata of tensor %s\n", fpath.c_str(), raw[i].name.c_str());
                    fclose(f);
                    return false;
                }
            }
            long cur_pos = ftell(f);
#if defined(__linux__)
            if (fileno(f) >= 0) (void)posix_fadvise(fileno(f), 0, 0, POSIX_FADV_DONTNEED);
#endif
            fclose(f);
            if (cur_pos < 0) {
                fprintf(stderr, "Spark: failed to determine header size of GGUF file %s\n", fpath.c_str());
                return false;
            }
            uint64_t cur = static_cast<uint64_t>(cur_pos);
            if (cur > UINT64_MAX - (align - 1ULL)) {
                fprintf(stderr, "Spark: GGUF file %s header alignment overflow\n", fpath.c_str());
                return false;
            }
            uint64_t data_base = (cur + align - 1ULL) & ~(align - 1ULL);
            if (data_base > file_size) {
                fprintf(stderr, "Spark: truncated GGUF file %s (data_base %llu > size %llu)\n",
                        fpath.c_str(), static_cast<unsigned long long>(data_base),
                        static_cast<unsigned long long>(file_size));
                return false;
            }
            auto checked_bytes = [](uint64_t ne, uint64_t qk, uint64_t bsz, uint64_t& out_bytes) -> bool {
                if (qk == 0ULL || (ne % qk) != 0ULL) return false;
                uint64_t nblk = ne / qk;
                if (bsz > 0ULL && nblk > UINT64_MAX / bsz) return false;
                out_bytes = nblk * bsz;
                return true;
            };
            for (const auto& r : raw) {
                TensorEntry te;
                te.file = fpath;
                /* GGUF stores dims reversed (ne0=K, ne1=N); convert to [N, K] */
                for (int d = static_cast<int>(r.dims.size()) - 1; d >= 0; --d) te.shape.push_back(r.dims[d]);
                uint64_t ne = 1;
                for (auto x : te.shape) {
                    if (x > 0 && ne > UINT64_MAX / x) {
                        fprintf(stderr, "Spark: GGUF tensor %s shape overflows 64-bit element count\n", r.name.c_str());
                        return false;
                    }
                    ne *= x;
                }
                const bool required_tensor =
                    (r.name == "output.weight" || r.name == "token_embd.weight" ||
                     r.name == "output_norm.weight" || r.name.compare(0, 4, "blk.") == 0);
                bool sz_ok = true;
                if (r.gtype == 0)      { te.dtype = "F32";         sz_ok = checked_bytes(ne, 1, 4, te.byte_len); }
                else if (r.gtype == 1) { te.dtype = "F16";         sz_ok = checked_bytes(ne, 1, 2, te.byte_len); }
                else if (r.gtype == 30){ te.dtype = "BF16";        sz_ok = checked_bytes(ne, 1, 2, te.byte_len); }
                else if (r.gtype == 2) { te.dtype = "GGUF_Q4_0";   sz_ok = checked_bytes(ne, 32, 18, te.byte_len); }
                else if (r.gtype == 3) { te.dtype = "GGUF_Q4_1";   sz_ok = checked_bytes(ne, 32, 20, te.byte_len); }
                else if (r.gtype == 6) { te.dtype = "GGUF_Q5_0";   sz_ok = checked_bytes(ne, 32, 22, te.byte_len); }
                else if (r.gtype == 7) { te.dtype = "GGUF_Q5_1";   sz_ok = checked_bytes(ne, 32, 24, te.byte_len); }
                else if (r.gtype == 8) { te.dtype = "GGUF_Q8_0";   sz_ok = checked_bytes(ne, 32, 34, te.byte_len); }
                else if (r.gtype == 10){ te.dtype = "GGUF_Q2_K";   sz_ok = checked_bytes(ne, 256, 84, te.byte_len); }
                else if (r.gtype == 11){ te.dtype = "GGUF_Q3_K";   sz_ok = checked_bytes(ne, 256, 110, te.byte_len); }
                else if (r.gtype == 12){ te.dtype = "GGUF_Q4_K";   sz_ok = checked_bytes(ne, 256, 144, te.byte_len); }
                else if (r.gtype == 13){ te.dtype = "GGUF_Q5_K";   sz_ok = checked_bytes(ne, 256, 176, te.byte_len); }
                else if (r.gtype == 14){ te.dtype = "GGUF_Q6_K";   sz_ok = checked_bytes(ne, 256, 210, te.byte_len); }
                else if (r.gtype == 20){ te.dtype = "GGUF_IQ4_NL"; sz_ok = checked_bytes(ne, 32, 18, te.byte_len); }
                else if (r.gtype == 26){ te.dtype = "I32";         sz_ok = checked_bytes(ne, 1, 4, te.byte_len); }
                else if (r.gtype == 27){ te.dtype = "I64";         sz_ok = checked_bytes(ne, 1, 8, te.byte_len); }
                else {
                    uint32_t qk = 0, bsz = 0;
                    if (be_gguf_ext_geom(r.gtype, &qk, &bsz)) {
                        te.dtype = "GGUF_EXT:" + std::to_string(r.gtype);
                        sz_ok = checked_bytes(ne, qk, bsz, te.byte_len);
                    } else if (required_tensor) {
                        fprintf(stderr, "Spark cannot read GGUF type %u of %s\n", r.gtype, r.name.c_str());
                        return false;
                    } else {
                        continue;
                    }
                }
                if (!sz_ok) {
                    fprintf(stderr, "Spark: invalid GGUF tensor size for %s (type %u)\n", r.name.c_str(), r.gtype);
                    return false;
                }
                if (r.rel_off > file_size - data_base || te.byte_len > (file_size - data_base) - r.rel_off) {
                    if (required_tensor) {
                        fprintf(stderr, "Spark: GGUF tensor %s exceeds file size\n", r.name.c_str());
                        return false;
                    }
                    continue;
                }
                te.data_off = data_base + r.rel_off;
                map[r.name] = std::move(te);
            }
            return true;
        };
        if (!index_one_gguf(path, true)) return false;
        /* Auto-discover multi-shard GGUF siblings (*-00001-of-0000N.gguf) & PLE/MTP sidecars in same dir */
        const size_t slash = path.rfind('/');
        const std::string dir = (slash == std::string::npos) ? "." : path.substr(0, slash);
        const std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
        const size_t of_pos = fname.rfind("-of-");
        if (of_pos != std::string::npos && of_pos >= 6 && fname.size() > of_pos + 9 &&
            fname.substr(fname.size() - 5) == ".gguf") {
            const size_t dash = fname.rfind('-', of_pos - 1);
            if (dash != std::string::npos) {
                const std::string pfx = fname.substr(0, dash + 1);
                const std::string sfx = fname.substr(of_pos);
                const int n_shards = atoi(fname.substr(of_pos + 4, 5).c_str());
                for (int si = 1; si <= n_shards && si <= 64; ++si) {
                    char buf[16];
                    snprintf(buf, sizeof(buf), "%05d", si);
                    std::string sib = dir + "/" + pfx + buf + sfx;
                    if (sib != path) {
                        struct stat sst{};
                        if (stat(sib.c_str(), &sst) == 0 && S_ISREG(sst.st_mode)) {
                            (void)index_one_gguf(sib, false);
                        }
                    }
                }
            }
        }
        return !map.empty();
    }

    bool read_tensor_host(const std::string& name, std::vector<uint8_t>& out) const {
        const TensorEntry* e = get(name);
        if (!e) return false;
        out.resize(e->byte_len);
        return dio.read_slice(e->file, e->data_off, out.data(), e->byte_len, use_dio);
    }
    void read_named(const std::string& name, uint64_t offset, void* dst, size_t len) const {
        const TensorEntry* e = get(name);
        // A short tensor can be followed by another tensor in the same shard.
        if (!e || offset > e->byte_len || len > e->byte_len - offset ||
            !dio.read_slice(e->file, e->data_off + offset, dst, len, use_dio)) {
            throw TensorLoadError{name};
        }
    }
    bool read_slice(const std::string& file, uint64_t off, void* dst, size_t len) const {
        return dio.read_slice(file, off, dst, len, use_dio);
    }
};

} // namespace

/* ============================================================================
 * 3. Unified Device Matrix (Supports BF16/BF12/F32/F16/JANG Affine/JANGH2/GGUF)
 * ============================================================================ */
enum MatKind {
    MAT_NONE = 0,
    MAT_F32,
    MAT_BF16,
    MAT_F16,
    MAT_BF12,
    MAT_JANG_AFFINE,
    MAT_JANGH2,
    MAT_GGUF_Q4_0,
    MAT_GGUF_Q4_1,
    MAT_GGUF_Q5_0,
    MAT_GGUF_Q5_1,
    MAT_GGUF_Q8_0,
    MAT_GGUF_IQ4_NL,
    MAT_GGUF_Q2_K,
    MAT_GGUF_Q3_K,
    MAT_GGUF_Q4_K,
    MAT_GGUF_Q5_K,
    MAT_GGUF_Q6_K,
    MAT_BLOCK_FP8,
    MAT_FP4_MICRO, /* bits=1 -> NVFP4 (F8_E4M3 gs=16 + global_mult), bits=0 -> MXFP4 (UE8M0 gs=32) */
    MAT_NF4,       /* bitsandbytes 4-bit NF4 / FP4 (U32 [N, K/8] + BF16 absmax [N, K/gs] + F32[16] qmap) */
    MAT_GGUF_EXT,  /* bits=gtype, gs=qk, wpr=bsz (all 18 extended IQ/TQ/Microscale/Binary GGUF codecs) */
    MAT_JANGT,     /* JANGT v1 (.jt_packed U32 + .jt_scale F32 + .jt_su F32 + .jt_ocol I32 + .jt_wout F16 [+ .jt_cs F32]) */
    MAT_MXFP8,     /* OCP / MLX MXFP8 (F8_E4M3 bytes + UE8M0 block-32 shared exponent) */
    MAT_EXL3,      /* Native Compressed GPU ExLlamaV3 (.trellis U16 [K/16, N_pad/16, 8*bits2] + su[K] + sv[N_pad]) */
};

struct BeMatrix {
    MatKind kind = MAT_NONE;
    uint32_t N = 0, K = 0;
    uint32_t bits = 0, gs = 0, wpr = 0;
    uint32_t exl3_n_pad = 0, exl3_variant = 0;
    float global_mult = 1.0f;
    uint32_t had_block = 0;
    float* d_signs = nullptr; /* Prism Hadamard Bonsai input/embedding sign vector [K], or JANGT .jt_su [K] */
    float* d_exl3_su = nullptr; /* EXL3 pre-Hadamard sign/scale [K] */
    float* d_exl3_sv = nullptr; /* EXL3 post-Hadamard sign/scale [exl3_n_pad] */
    float* d_jt_cs = nullptr; /* JANGT optional .jt_cs [K] */
    int32_t* d_jt_ocol = nullptr; /* JANGT .jt_ocol [O] */
    BeJangtParams jangt_p{};
    void* d_w = nullptr;
    void* d_s = nullptr;
    void* d_b = nullptr;
    float* d_bias = nullptr; /* optional additive linear bias [N] */
    float* d_fp8_sw = nullptr; /* precomputed per-row FP8 E4M3 scale [N] for zero-Pass-1 Affine dequant */
    uint32_t* d_bf12_shadow = nullptr; /* optional lossless per-row BF12 decode shadow [N, (K/8)*3] (M <= 8) */
    uint8_t*  d_bf12_ebase  = nullptr; /* per-row exponent window base [N] for lossless BF12 shadow */
    uint64_t bytes = 0;

    void free_gpu() {
        if (d_w) cudaFree(d_w);
        if (d_s) cudaFree(d_s);
        if (d_b) cudaFree(d_b);
        if (d_signs) cudaFree(d_signs);
        if (d_exl3_su) cudaFree(d_exl3_su);
        if (d_exl3_sv) cudaFree(d_exl3_sv);
        if (d_jt_cs) cudaFree(d_jt_cs);
        if (d_jt_ocol) cudaFree(d_jt_ocol);
        if (d_bias) cudaFree(d_bias);
        if (d_fp8_sw) cudaFree(d_fp8_sw);
        if (d_bf12_shadow) cudaFree(d_bf12_shadow);
        if (d_bf12_ebase) cudaFree(d_bf12_ebase);
        d_w = d_s = d_b = nullptr; d_signs = nullptr; d_exl3_su = nullptr; d_exl3_sv = nullptr;
        d_jt_cs = nullptr; d_jt_ocol = nullptr; d_bias = nullptr; d_fp8_sw = nullptr;
        d_bf12_shadow = nullptr; d_bf12_ebase = nullptr;
        exl3_n_pad = 0; exl3_variant = 0; kind = MAT_NONE; bytes = 0;
    }
};

#include "spark_exl3_gguf.cuh"
#ifdef BE_HAS_CUBLASLT
#include "spark_fp8_int8_prefill.cuh"
#endif
#include "spark_dflash2.cuh"
#include "spark_fast_verify.cuh"
#include "spark_dp4a_decode.cuh"
#if defined(__CUDACC__)
#include "spark_hybrids.cuh"
#include "spark_gguf_mmq2.cuh"
#endif

namespace {

static bool load_vec_f32(const TensorStore& ts, const std::string& name, float** out_d, uint32_t* out_len = nullptr, uint64_t* tot_bytes = nullptr,
                         uint32_t start = 0, uint32_t count = 0, uint32_t expected_len = 0) {
    const TensorEntry* e = ts.get(name);
    if (!e) { *out_d = nullptr; return false; }
    if (e->dtype != "F32" && e->dtype != "BF16" && e->dtype != "F16") {
        fprintf(stderr, "Spark: unsupported dtype '%s' for tensor %s\n", e->dtype.c_str(), name.c_str());
        throw TensorLoadError{name};
    }
    if (expected_len > 0u && e->shape.size() != 1) {
        fprintf(stderr, "Spark: tensor %s has %zu axes, expected 1\n", name.c_str(), e->shape.size());
        throw TensorLoadError{name};
    }
    uint64_t n = 1;
    for (auto d : e->shape) {
        if (d > 0 && n > UINT64_MAX / d) throw TensorLoadError{name};
        n *= d;
    }
    const size_t elem = e->dtype == "F32" ? 4u : 2u;
    if (start > n || count > n - start) return false;
    if (count) n = count;
    if (expected_len > 0u && n != expected_len) {
        fprintf(stderr, "Spark: tensor %s has %llu elements, expected %u\n",
                name.c_str(), static_cast<unsigned long long>(n), expected_len);
        throw TensorLoadError{name};
    }
    if (uint64_t(start) + n > e->byte_len / elem) throw TensorLoadError{name};
    std::vector<uint8_t> raw(n * elem);
    ts.read_named(name, uint64_t(start) * elem, raw.data(), raw.size());
    std::vector<float> f32(n);
    if (e->dtype == "F32") {
        memcpy(f32.data(), raw.data(), n * 4);
    } else if (e->dtype == "BF16") {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(raw.data());
        for (uint64_t i = 0; i < n; ++i) f32[i] = __bfloat162float(p[i]);
    } else if (e->dtype == "F16") {
        const __half* p = reinterpret_cast<const __half*>(raw.data());
        for (uint64_t i = 0; i < n; ++i) f32[i] = __half2float(p[i]);
    } else {
        return false;
    }
    for (uint64_t i = 0; i < n; ++i) {
        if (!std::isfinite(f32[i])) {
            fprintf(stderr, "Spark: non-finite weight value in %s\n", name.c_str());
            throw TensorLoadError{name};
        }
    }
    if (n > 0) {
        if (cudaMalloc(out_d, n * 4) != cudaSuccess || !*out_d) {
            *out_d = nullptr;
            throw OutOfMemory{name};
        }
        cudaMemcpy(*out_d, f32.data(), n * 4, cudaMemcpyHostToDevice);
    } else {
        *out_d = nullptr;
    }
    if (out_len) *out_len = static_cast<uint32_t>(n);
    if (tot_bytes) *tot_bytes += n * 4;
    return true;
}

static inline uint16_t host_f32_to_bf16(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float host_elem_to_f32(const uint8_t* raw, const std::string& dtype, size_t idx) {
    if (dtype == "F32") {
        float v = 0.0f; memcpy(&v, raw + idx * 4, 4); return v;
    } else if (dtype == "BF16") {
        uint16_t b = 0; memcpy(&b, raw + idx * 2, 2);
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float v = 0.0f; memcpy(&v, &u, 4); return v;
    } else {
        __half h; memcpy(&h, raw + idx * 2, 2);
        return __half2float(h);
    }
}

// Llama 3 GGUF stores a divisor for each rotary pair.
static std::vector<float> gguf_llama_inv_freq(const TensorStore& ts, uint32_t dim, float theta, float scale) {
    const auto* t = ts.get("rope_freqs.weight");
    if (!t || !dim || dim > 256 || dim % 2 || t->shape.size() != 1 || t->shape[0] != dim / 2 ||
        (t->dtype != "F32" && t->dtype != "F16" && t->dtype != "BF16")) return {};

    // Ignore an unusable optional table as a whole, preserving scalar scaling.
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host("rope_freqs.weight", raw)) return {};
    std::vector<float> inv(dim / 2);
    for (size_t p = 0; p < inv.size(); ++p) {
        const double divisor = host_elem_to_f32(raw.data(), t->dtype, p);
        if (!std::isfinite(divisor) || divisor <= 0) return {};
        inv[p] = static_cast<float>(std::pow(double(theta), -2.0 * p / dim) / (divisor * scale));
        if (!std::isfinite(inv[p]) || inv[p] <= 0) return {};
    }
    return inv;
}

[[maybe_unused]] static bool load_vec_bf16(const TensorStore& ts, const std::string& name, __nv_bfloat16** out_d, uint64_t* tot_bytes = nullptr) {
    const TensorEntry* e = ts.get(name);
    if (!e) { *out_d = nullptr; return false; }
    std::vector<uint8_t> raw;
    if (!ts.read_tensor_host(name, raw)) return false;
    uint64_t n = 1;
    for (auto d : e->shape) n *= d;
    const size_t nbytes = static_cast<size_t>(n) * 2ULL;
    if (cudaMalloc(out_d, nbytes) != cudaSuccess) { *out_d = nullptr; return false; }
    if (e->dtype == "BF16") {
        cudaMemcpy(*out_d, raw.data(), nbytes, cudaMemcpyHostToDevice);
    } else if (e->dtype == "F32" || e->dtype == "F16") {
        std::vector<uint16_t> bf(static_cast<size_t>(n));
        for (uint64_t i = 0; i < n; ++i) {
            bf[static_cast<size_t>(i)] = host_f32_to_bf16(host_elem_to_f32(raw.data(), e->dtype, static_cast<size_t>(i)));
        }
        cudaMemcpy(*out_d, bf.data(), nbytes, cudaMemcpyHostToDevice);
    } else {
        cudaFree(*out_d);
        *out_d = nullptr;
        return false;
    }
    if (tot_bytes) *tot_bytes += nbytes;
    return true;
}

static bool has_any_matrix(const TensorStore& ts, const std::string& prefix) {
    return ts.has(prefix + ".weight") || ts.has(prefix + ".qweight") ||
           ts.has(prefix + ".weight_packed") || ts.has(prefix + "._weight_qdata") ||
           ts.has(prefix + ".trellis") || ts.has(prefix + ".tq2_packed") ||
           ts.has(prefix + ".jt_packed") || ts.has(prefix);
}

static inline float host_fp16_bits_to_f32(uint16_t b) {
    __half h; memcpy(&h, &b, 2); return __half2float(h);
}
static inline uint16_t host_f32_to_fp16_bits(float v) {
    __half h = __float2half_rn(v); uint16_t b = 0; memcpy(&b, &h, 2); return b;
}

static void host_fwht128_inplace(double* v) {
    for (uint32_t h = 1u; h < 128u; h <<= 1u) {
        for (uint32_t i = 0u; i < 128u; i += (h << 1u)) {
            for (uint32_t j = i; j < i + h; ++j) {
                double a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
}

struct GgufPairedRows {
    uint32_t heads;
    bool bias;
    uint32_t rotated; // Leading rows of each head that hold pairs. 0 means all of them.
};

/* Load matrix with optional tensor parallel sharding:
 *   shard_mode: 0=none, 1=col-shard rows, 2=row-shard cols, 3=Block-16 cyclic row shard (lm_head!)
 * and optional row sub-slice `sub_r0` (for fused qkv_proj & gate_up_proj across ALL codecs!) */
static bool read_matrix(
    const TensorStore& ts, const std::string& prefix,
    uint32_t full_N, uint32_t full_K,
    uint32_t shard_mode, uint32_t tp_rank, uint32_t tp_ws,
    uint32_t weight_mode, BeMatrix& out, uint64_t& total_bytes, bool allow_bias,
    uint32_t sub_r0, GgufPairedRows pairs, uint32_t sub_c0, uint32_t sub_k_loc)
{
    if (full_N == 0u || full_K == 0u) return false;
    uint32_t r0 = 0, n_loc = full_N, c0 = sub_c0, k_loc = (sub_k_loc > 0u) ? sub_k_loc : full_K;
    if (tp_ws > 1u && (shard_mode == 1u || shard_mode == 3u)) {
        n_loc = full_N / tp_ws;
        r0 = (shard_mode == 1u) ? (tp_rank * n_loc) : 0u;
    }
    if (sub_k_loc == 0u && tp_ws > 1u && shard_mode == 2u) { k_loc = full_K / tp_ws; c0 = tp_rank * k_loc; }
    if (n_loc == 0u || k_loc == 0u) return false;
    const uint32_t base_r = sub_r0 + r0;
    const bool split_k = (k_loc != full_K);
    const bool is_b16_cyclic = (tp_ws > 1u && shard_mode == 3u);
    if (tp_ws > 1u && (((shard_mode == 1u || shard_mode == 3u) && (full_N % tp_ws)) ||
                       (sub_k_loc == 0u && shard_mode == 2u && (full_K % tp_ws)))) return false;
    auto src_row_for = [&](uint32_t r) -> uint32_t {
        return is_b16_cyclic ? ((((r >> 4u) * tp_ws + tp_rank) << 4u) + (r & 15u)) : (base_r + r);
    };

    // Strides and offsets are bytes in the source tensor. Batch contiguous
    // reads so a column split needs neither a full host copy nor one I/O per row.
    auto read_rows = [&](const TensorEntry* t, size_t stride, size_t off, size_t width, void* dst) {
        if (!stride || off > stride || width > stride - off) return false;
        if (is_b16_cyclic) {
            const uint32_t max_sr = src_row_for(n_loc - 1u);
            if (static_cast<uint64_t>(max_sr) + 1ULL > t->byte_len / stride) return false;
            std::vector<uint8_t> all(t->byte_len);
            if (!ts.dio.read_slice(t->file, t->data_off, all.data(), t->byte_len, ts.use_dio)) return false;
            for (uint32_t r = 0; r < n_loc; ++r) {
                memcpy(static_cast<uint8_t*>(dst) + static_cast<size_t>(r) * width,
                       all.data() + static_cast<size_t>(src_row_for(r)) * stride + off, width);
            }
            return true;
        }
        if ((uint64_t(base_r) + n_loc) > t->byte_len / stride) return false;
        const uint64_t begin = t->data_off + uint64_t(base_r) * stride;
        if (stride == width) return ts.dio.read_slice(t->file, begin, dst, size_t(n_loc) * width, ts.use_dio);
        const size_t batch = std::min<size_t>(n_loc, std::max<size_t>(1, (4u << 20) / stride));
        std::vector<uint8_t> buf(batch * stride);
        for (size_t row = 0; row < n_loc; row += batch) {
            size_t n = std::min<size_t>(batch, n_loc - row);
            if (!ts.dio.read_slice(t->file, begin + row * stride, buf.data(), n * stride, ts.use_dio)) return false;
            for (size_t i = 0; i < n; ++i)
                memcpy(static_cast<uint8_t*>(dst) + (row + i) * width, buf.data() + i * stride + off, width);
        }
        return true;
    };

    // The GGUF converter stores rotary pairs next to each other within every Q or K
    // head: row 0, half, 1, half + 1 and so on. Put whole encoded rows back in order.
    const uint32_t paired_dim = pairs.heads ? full_N / pairs.heads : 0u;
    const uint32_t paired_rows = pairs.rotated ? pairs.rotated : paired_dim;
    const bool paired = paired_dim && paired_rows % 2u == 0u && paired_rows <= paired_dim && base_r % paired_dim == 0u && n_loc % paired_dim == 0u;
    auto unpair_rows = [&](std::vector<uint8_t>& rows) {
        if (!paired || rows.empty()) return;
        const std::vector<uint8_t> file(rows);
        const size_t width = rows.size() / n_loc;
        for (uint32_t r = 0; r < n_loc; ++r) {
            const uint32_t lane = r % paired_dim;
            if (lane >= paired_rows) continue;
            const uint32_t to = r - lane + lane / 2u + (lane % 2u) * (paired_rows / 2u);
            memcpy(rows.data() + to * width, file.data() + r * width, width);
        }
    };

    // A partial index can omit an entire shard. Only rescan on a missing
    // projection and keep all previously indexed tensors in preference to duplicates.
    if (!ts.indexed_dir.empty() && !has_any_matrix(ts, prefix)) {
        ts.find_unindexed(prefix + ".");
        ts.find_left_out_files("");
    }

    auto attach_optional_bias = [&]() {
        if (allow_bias && ts.has(prefix + ".bias") && (shard_mode != 2 || tp_rank == 0)) {
            float* db = nullptr;
            uint32_t blen = 0;
            load_vec_f32(ts, prefix + ".bias", &db, &blen, &total_bytes);
            if (db && (base_r > 0 || n_loc < blen)) {
                float* dsub = nullptr;
                if (cudaMalloc(&dsub, n_loc * 4) != cudaSuccess || !dsub) {
                    cudaFree(db);
                    throw OutOfMemory{prefix + ".bias"};
                }
                cudaMemcpy(dsub, db + base_r, n_loc * 4, cudaMemcpyDeviceToDevice);
                cudaFree(db);
                out.d_bias = dsub;
            } else {
                out.d_bias = db;
            }
            if (out.d_bias && pairs.bias && paired) {
                std::vector<uint8_t> hb(static_cast<size_t>(n_loc) * 4);
                cudaMemcpy(hb.data(), out.d_bias, hb.size(), cudaMemcpyDeviceToHost);
                unpair_rows(hb);
                cudaMemcpy(out.d_bias, hb.data(), hb.size(), cudaMemcpyHostToDevice);
            }
        }
        if (out.d_signs == nullptr && ts.has(prefix + ".signs")) {
            load_vec_f32(ts, prefix + ".signs", &out.d_signs, nullptr, &total_bytes, c0, k_loc);
            if (out.had_block == 0u) out.had_block = 512u;
        }
    };

    /* 1. Check JANGH2 (tq2_packed + tq2_scales; supports standard 2D/1D and rank-3/rank-2 leading singleton [1, N, words] / [1, N]) */
    if (ts.has(prefix + ".tq2_packed")) {
        const TensorEntry* pw = ts.get(prefix + ".tq2_packed");
        const TensorEntry* ps = ts.get(prefix + ".tq2_scales");
        if (!pw || !ps) return false;
        const bool pw_r2    = (pw->shape.size() == 2);
        const bool pw_r3_s1 = (pw->shape.size() == 3 && pw->shape[0] == 1);
        const bool ps_r1    = (ps->shape.size() == 1);
        const bool ps_r2_s1 = (ps->shape.size() == 2 && ps->shape[0] == 1);
        if ((!pw_r2 && !pw_r3_s1) || (!ps_r1 && !ps_r2_s1)) return false;
        const uint64_t pw_rows = pw_r3_s1 ? pw->shape[1] : pw->shape[0];
        const uint64_t ps_rows = ps_r2_s1 ? ps->shape[1] : ps->shape[0];
        const uint64_t need_rows = is_b16_cyclic ? (static_cast<uint64_t>(src_row_for(n_loc - 1u)) + 1ULL)
                                                 : (static_cast<uint64_t>(base_r) + n_loc);
        if (pw_rows < need_rows || ps_rows < need_rows) return false;
        uint32_t full_words = static_cast<uint32_t>(pw->shape.back());
        uint32_t bits = (full_words * 32u) / full_K;
        if (bits == 0u || bits > 8u || static_cast<uint64_t>(full_words) * 32ULL != static_cast<uint64_t>(full_K) * bits) return false;
        uint32_t loc_words = (k_loc * bits) / 32u;
        uint32_t word_off  = (c0 * bits) / 32u;

        if (split_k && ((k_loc % 32u) || (c0 % 32u))) return false;
        std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * loc_words);
        if (!read_rows(pw, full_words * 4, word_off * 4, loc_words * 4, hw.data())) return false;
        std::vector<uint16_t> hs(n_loc);
        if (ps->dtype == "F16") {
            if (!read_rows(ps, 2, 0, 2, hs.data())) return false;
        } else {
            const size_t sesz = (ps->dtype == "F32") ? 4u : 2u;
            std::vector<uint8_t> rs(static_cast<size_t>(n_loc) * sesz);
            if (!read_rows(ps, sesz, 0, sesz, rs.data())) return false;
            for (uint32_t r = 0; r < n_loc; ++r) {
                hs[r] = host_f32_to_fp16_bits(host_elem_to_f32(rs.data(), ps->dtype, r));
            }
        }

        out.kind = MAT_JANGH2; out.N = n_loc; out.K = k_loc; out.bits = bits; out.gs = 32; out.wpr = loc_words; out.had_block = 32u;
        cudaMalloc(&out.d_w, hw.size() * 4); cudaMemcpy(out.d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, hs.size() * 2); cudaMemcpy(out.d_s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
        out.bytes = hw.size() * 4 + hs.size() * 2;
        total_bytes += out.bytes;
        attach_optional_bias();
        return true;
    }

    /* 1b. Check JANGT v1 (.jt_packed U32 + .jt_scale F32 + .jt_su F32 + .jt_ocol I32 + .jt_wout F16 [+ .jt_cs F32]) */
    if (ts.has(prefix + ".jt_packed") && ts.has(prefix + ".jt_scale") && ts.has(prefix + ".jt_su")) {
        const TensorEntry* pw = ts.get(prefix + ".jt_packed");
        const TensorEntry* ps = ts.get(prefix + ".jt_scale");
        if (!pw || !ps || pw->shape.size() < 2 || ps->shape.empty() || (k_loc % 128u) != 0u) return false;
        const uint64_t need_rows = is_b16_cyclic ? (static_cast<uint64_t>(src_row_for(n_loc - 1u)) + 1ULL)
                                                 : (static_cast<uint64_t>(base_r) + n_loc);
        if (pw->shape[0] < need_rows || ps->shape[0] < need_rows) return false;
        const uint32_t full_w = static_cast<uint32_t>(pw->shape.back());
        BeJangtParams jp{};
        if (!be_jangt_resolve_rate(full_K, full_w, &jp)) return false;
        // Each 128-column rotation starts on a word boundary. The last 12-bit
        // state can overlap the next shard, so keep its lookahead words too.
        const uint32_t W = be_jangt_words_for_rate(k_loc, jp.b2);
        std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * W);
        if (!read_rows(pw, full_w * 4, (c0 / 64u) * jp.b2 * 4, W * 4, hw.data())) return false;
        std::vector<uint8_t> rs;
        if (!ts.read_tensor_host(prefix + ".jt_scale", rs)) return false;
        std::vector<float> hs(n_loc);
        for (uint32_t r = 0; r < n_loc; ++r) hs[r] = host_elem_to_f32(rs.data(), ps->dtype, src_row_for(r));
        if (!load_vec_f32(ts, prefix + ".jt_su", &out.d_signs, nullptr, &total_bytes, c0, k_loc) ||
            (ts.has(prefix + ".jt_cs") &&
             !load_vec_f32(ts, prefix + ".jt_cs", &out.d_jt_cs, nullptr, &total_bytes, c0, k_loc))) return false;
        uint32_t O = 0;
        if (ts.has(prefix + ".jt_ocol") && ts.has(prefix + ".jt_wout")) {
            const TensorEntry* po = ts.get(prefix + ".jt_ocol");
            const TensorEntry* pwo = ts.get(prefix + ".jt_wout");
            if (po && pwo && !po->shape.empty()) {
                O = static_cast<uint32_t>(po->shape.back());
                std::vector<int32_t> ro(O);
                std::vector<uint8_t> rwo(static_cast<size_t>(n_loc) * O * 2);
                ts.read_named(prefix + ".jt_ocol", 0, ro.data(), size_t(O) * 4);
                // Both kernels ignore negative columns. Preserve the [N,O] outlier stride.
                if (split_k) for (auto& index : ro) {
                    const uint32_t col = static_cast<uint32_t>(index) - c0;
                    index = col < k_loc ? static_cast<int32_t>(col) : -1;
                }
                if (O) {
                    if (!read_rows(pwo, size_t(O) * 2, 0, size_t(O) * 2, rwo.data())) throw TensorLoadError{prefix + ".jt_wout"};
                    cudaMalloc(&out.d_jt_ocol, O * 4);
                    cudaMemcpy(out.d_jt_ocol, ro.data(), O * 4, cudaMemcpyHostToDevice);
                    cudaMalloc(&out.d_b, rwo.size());
                    cudaMemcpy(out.d_b, rwo.data(), rwo.size(), cudaMemcpyHostToDevice);
                    total_bytes += O * 4 + rwo.size();
                }
            }
        }
        out.kind = MAT_JANGT; out.N = n_loc; out.K = k_loc; out.wpr = W; out.gs = O; out.bits = jp.b2; out.jangt_p = jp;
        cudaMalloc(&out.d_w, hw.size() * 4); cudaMemcpy(out.d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, hs.size() * 4); cudaMemcpy(out.d_s, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        out.bytes = hw.size() * 4 + hs.size() * 4;
        total_bytes += out.bytes;
        attach_optional_bias();
        return true;
    }

    /* 2. Check JANG / MLX Affine (.weight U32 + .scales [BF16/F16/F32] + .biases [BF16/F16/F32]) */
    if (ts.has(prefix + ".scales") && ts.has(prefix + ".biases") && ts.has(prefix + ".weight")) {
        const TensorEntry* pw = ts.get(prefix + ".weight");
        const TensorEntry* ps = ts.get(prefix + ".scales");
        const TensorEntry* pb = ts.get(prefix + ".biases");
        if (!pw || !ps || !pb || pw->dtype != "U32") return false;
        if (pw->shape.size() != 2 || ps->shape.size() != 2 || pb->shape.size() != 2) {
            fprintf(stderr, "Spark: affine matrix %s has unexpected axis count (%zu/%zu/%zu, expected 2)\n",
                    prefix.c_str(), pw->shape.size(), ps->shape.size(), pb->shape.size());
            throw TensorLoadError{prefix + ".weight"};
        }
        if (ps->shape != pb->shape) return false;
        const uint64_t need_rows = is_b16_cyclic ? (static_cast<uint64_t>(src_row_for(n_loc - 1u)) + 1ULL)
                                                 : (static_cast<uint64_t>(base_r) + n_loc);
        if (pw->shape[0] < need_rows || ps->shape[0] < need_rows || pb->shape[0] < need_rows) return false;
        uint32_t full_words = static_cast<uint32_t>(pw->shape.back());
        uint32_t full_g     = static_cast<uint32_t>(ps->shape.back());
        if (full_words == 0u || full_g == 0u || full_g > full_K || (full_K % full_g) != 0u) return false;
        uint32_t bits = static_cast<uint32_t>((static_cast<uint64_t>(full_words) * 32ULL) / full_K);
        if (bits == 0u || bits > 8u || static_cast<uint64_t>(full_words) * 32ULL != static_cast<uint64_t>(full_K) * bits) return false;
        uint32_t gs   = full_K / full_g;
        if (gs == 0u || (k_loc % gs) != 0u || (c0 % gs) != 0u) return false;
        if (split_k && ((k_loc * bits) % 32u || (c0 * bits) % 32u)) return false;
        uint32_t loc_words = (k_loc * bits) / 32u;
        uint32_t word_off  = (c0 * bits) / 32u;
        uint32_t loc_g     = k_loc / gs;
        uint32_t g_off     = c0 / gs;
        const size_t sb_elem = (ps->dtype == "F32") ? 4u : 2u;
        const size_t bb_elem = (pb->dtype == "F32") ? 4u : 2u;

        std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * loc_words);
        std::vector<uint16_t> hs(static_cast<size_t>(n_loc) * loc_g);
        std::vector<uint16_t> hb(static_cast<size_t>(n_loc) * loc_g);

        if (split_k || is_b16_cyclic) {
            std::vector<uint8_t> rw, rs, rb;
            if (!ts.read_tensor_host(prefix + ".weight", rw) ||
                !ts.read_tensor_host(prefix + ".scales", rs) ||
                !ts.read_tensor_host(prefix + ".biases", rb)) return false;
            if (rw.size() < need_rows * full_words * 4ULL ||
                rs.size() < need_rows * full_g * sb_elem ||
                rb.size() < need_rows * full_g * bb_elem) return false;
            const uint32_t* sw = reinterpret_cast<const uint32_t*>(rw.data());
            for (uint32_t r = 0; r < n_loc; ++r) {
                const uint32_t sr = src_row_for(r);
                memcpy(hw.data() + static_cast<size_t>(r) * loc_words, sw + static_cast<size_t>(sr) * full_words + word_off, loc_words * 4);
                for (uint32_t g = 0; g < loc_g; ++g) {
                    size_t si = static_cast<size_t>(sr) * full_g + g_off + g;
                    hs[static_cast<size_t>(r) * loc_g + g] = (ps->dtype == "BF16")
                        ? reinterpret_cast<const uint16_t*>(rs.data())[si]
                        : host_f32_to_bf16(host_elem_to_f32(rs.data(), ps->dtype, si));
                    hb[static_cast<size_t>(r) * loc_g + g] = (pb->dtype == "BF16")
                        ? reinterpret_cast<const uint16_t*>(rb.data())[si]
                        : host_f32_to_bf16(host_elem_to_f32(rb.data(), pb->dtype, si));
                }
            }
        } else {
            const uint64_t w_off = static_cast<uint64_t>(base_r) * full_words * 4ULL;
            const uint64_t w_len = static_cast<uint64_t>(hw.size()) * 4ULL;
            const uint64_t s_off = static_cast<uint64_t>(base_r) * full_g * sb_elem;
            const uint64_t s_len = static_cast<uint64_t>(hs.size()) * sb_elem;
            const uint64_t b_off = static_cast<uint64_t>(base_r) * full_g * bb_elem;
            const uint64_t b_len = static_cast<uint64_t>(hb.size()) * bb_elem;
            if (w_off > pw->byte_len || w_len > pw->byte_len - w_off ||
                s_off > ps->byte_len || s_len > ps->byte_len - s_off ||
                b_off > pb->byte_len || b_len > pb->byte_len - b_off) return false;
            if (!ts.read_slice(pw->file, pw->data_off + w_off, hw.data(), static_cast<size_t>(w_len))) return false;
            if (ps->dtype == "BF16" && pb->dtype == "BF16") {
                if (!ts.read_slice(ps->file, ps->data_off + s_off, hs.data(), static_cast<size_t>(s_len))) return false;
                if (!ts.read_slice(pb->file, pb->data_off + b_off, hb.data(), static_cast<size_t>(b_len))) return false;
            } else {
                std::vector<uint8_t> rs(static_cast<size_t>(s_len)), rb(static_cast<size_t>(b_len));
                if (!ts.read_slice(ps->file, ps->data_off + s_off, rs.data(), rs.size())) return false;
                if (!ts.read_slice(pb->file, pb->data_off + b_off, rb.data(), rb.size())) return false;
                for (size_t i = 0; i < hs.size(); ++i) {
                    hs[i] = host_f32_to_bf16(host_elem_to_f32(rs.data(), ps->dtype, i));
                    hb[i] = host_f32_to_bf16(host_elem_to_f32(rb.data(), pb->dtype, i));
                }
            }
        }
        out.kind = MAT_JANG_AFFINE; out.N = n_loc; out.K = k_loc; out.bits = bits; out.gs = gs; out.wpr = loc_words;
        cudaMalloc(&out.d_w, hw.size() * 4); cudaMemcpy(out.d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, hs.size() * 2); cudaMemcpy(out.d_s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_b, hb.size() * 2); cudaMemcpy(out.d_b, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);
        out.bytes = hw.size() * 4 + hs.size() * 2 + hb.size() * 2;
        if (ts.has(prefix + ".signs")) {
            load_vec_f32(ts, prefix + ".signs", &out.d_signs, nullptr, &total_bytes, c0, k_loc);
            out.had_block = 512u;
        }
        total_bytes += out.bytes;
        attach_optional_bias();
        return true;
    }

    /* 2a-1. MLX NVFP4 / MXFP4 (.weight U32/U8 + .scales U8/F8_E4M3 without .biases!) */
    if (ts.has(prefix + ".scales") && !ts.has(prefix + ".biases") && ts.has(prefix + ".weight")) {
        const TensorEntry* pw = ts.get(prefix + ".weight");
        const TensorEntry* ps = ts.get(prefix + ".scales");
        if (pw && ps && pw->shape.size() >= 2 && ps->shape.size() >= 2 &&
            ((pw->dtype == "U32" && pw->shape.back() * 8 == full_K) ||
             (pw->dtype == "U8" && pw->shape.back() * 2 == full_K)) &&
            (ps->dtype == "U8" || ps->dtype == "F8_E4M3")) {
            uint32_t full_g = static_cast<uint32_t>(ps->shape.back());
            if (!full_g) return false;
            uint32_t gs = full_K / full_g;
            if (gs == 16u || gs == 32u) {
                if (split_k && k_loc % gs) return false;
                const bool is_nvfp4 = (gs == 16u || ps->dtype == "F8_E4M3");
                const uint32_t loc_words = k_loc / 8u, loc_g = k_loc / gs;
                std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * loc_words);
                std::vector<uint8_t>  hs(static_cast<size_t>(n_loc) * loc_g);
                if (!read_rows(pw, full_K / 2, c0 / 2, k_loc / 2, hw.data())) return false;
                if (!read_rows(ps, full_g, c0 / gs, loc_g, hs.data())) return false;
                out.kind = MAT_FP4_MICRO; out.N = n_loc; out.K = k_loc;
                out.bits = is_nvfp4 ? 1u : 0u; out.gs = gs; out.wpr = loc_words; out.global_mult = 1.0f;
                cudaMalloc(&out.d_w, hw.size() * 4); cudaMemcpy(out.d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
                cudaMalloc(&out.d_s, hs.size());     cudaMemcpy(out.d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
                out.bytes = hw.size() * 4 + hs.size(); total_bytes += out.bytes;
                attach_optional_bias();
                return true;
            }
        }
        /* MLX / OCP MXFP8 (.weight F8_E4M3 or U32 [N, K/4] + .scales U8 [N, K/32] without .biases!) */
        if (pw && ps && pw->shape.size() >= 2 && ps->shape.size() >= 2 &&
            (pw->dtype == "F8_E4M3" || pw->dtype == "U32" || pw->dtype == "U8") &&
            (ps->dtype == "U8" || ps->dtype == "F8_E8M0") &&
            ps->shape.back() * 32u == full_K &&
            (pw->dtype == "F8_E4M3" || pw->shape.back() * 4ULL == full_K || pw->shape.back() == full_K)) {
            if (split_k && k_loc % 32u) return false;
            constexpr uint32_t gs = 32;
            uint32_t full_g = full_K / gs, loc_g = k_loc / gs;
            std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * k_loc), hs(static_cast<size_t>(n_loc) * loc_g);
            if (!read_rows(pw, full_K, c0, k_loc, hw.data())) return false;
            if (!read_rows(ps, full_g, c0 / gs, loc_g, hs.data())) return false;
            out.kind = MAT_MXFP8; out.N = n_loc; out.K = k_loc; out.gs = 32u;
            cudaMalloc(&out.d_w, hw.size()); cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
            cudaMalloc(&out.d_s, hs.size()); cudaMemcpy(out.d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
            out.bytes = hw.size() + hs.size(); total_bytes += out.bytes;
            attach_optional_bias();
            return true;
        }
    }

    /* 2a-2. TorchAO _weight_qdata (F8_E4M3 -> MAT_BLOCK_FP8, I8 -> 8-bit MAT_JANG_AFFINE) */
    if (ts.has(prefix + "._weight_qdata") && ts.has(prefix + "._weight_scale")) {
        const TensorEntry* pw = ts.get(prefix + "._weight_qdata");
        const TensorEntry* ps = ts.get(prefix + "._weight_scale");
        if (!pw || !ps) return false;
        std::vector<uint8_t> rsc;
        if (!ts.read_tensor_host(prefix + "._weight_scale", rsc)) return false;
        if (pw->dtype == "F8_E4M3") {
            std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * k_loc);
            if (!read_rows(pw, full_K, c0, k_loc, hw.data())) return false;
            std::vector<float> sf(n_loc);
            for (uint32_t r = 0; r < n_loc; ++r) sf[r] = host_elem_to_f32(rsc.data(), ps->dtype, src_row_for(r));
            out.kind = MAT_BLOCK_FP8; out.N = n_loc; out.K = k_loc; out.bits = 1u; out.gs = k_loc;
            cudaMalloc(&out.d_w, hw.size()); cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
            cudaMalloc(&out.d_s, sf.size() * 4); cudaMemcpy(out.d_s, sf.data(), sf.size() * 4, cudaMemcpyHostToDevice);
            out.bytes = hw.size() + sf.size() * 4; total_bytes += out.bytes;
            attach_optional_bias();
            return true;
        } else if (pw->dtype == "I8") {
            std::vector<int8_t> raw_i8(static_cast<size_t>(n_loc) * k_loc);
            if ((split_k && k_loc % 16u) || !read_rows(pw, full_K, c0, k_loc, raw_i8.data())) return false;
            std::vector<uint8_t> rzp;
            bool has_zp = ts.has(prefix + "._weight_zero_point") && ts.read_tensor_host(prefix + "._weight_zero_point", rzp);
            uint32_t gs = ((k_loc % 128u) == 0u) ? 128u : (((k_loc % 64u) == 0u) ? 64u : 16u);
            uint32_t loc_g = k_loc / gs, loc_words = k_loc / 4u;
            std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * loc_words);
            uint8_t* dst_u8 = reinterpret_cast<uint8_t*>(hw.data());
            for (size_t i = 0; i < raw_i8.size(); ++i) dst_u8[i] = static_cast<uint8_t>(static_cast<int>(raw_i8[i]) + 128);
            std::vector<uint16_t> hs(static_cast<size_t>(n_loc) * loc_g), hb(static_cast<size_t>(n_loc) * loc_g);
            for (uint32_t r = 0; r < n_loc; ++r) {
                float sc = host_elem_to_f32(rsc.data(), ps->dtype, src_row_for(r));
                float zp = has_zp ? static_cast<float>(reinterpret_cast<const int8_t*>(rzp.data())[src_row_for(r)]) : 0.0f;
                uint16_t bs = host_f32_to_bf16(sc), bb = host_f32_to_bf16((-128.0f - zp) * sc);
                for (uint32_t g = 0; g < loc_g; ++g) { hs[static_cast<size_t>(r) * loc_g + g] = bs; hb[static_cast<size_t>(r) * loc_g + g] = bb; }
            }
            out.kind = MAT_JANG_AFFINE; out.N = n_loc; out.K = k_loc; out.bits = 8u; out.gs = gs; out.wpr = loc_words;
            cudaMalloc(&out.d_w, hw.size() * 4); cudaMemcpy(out.d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
            cudaMalloc(&out.d_s, hs.size() * 2); cudaMemcpy(out.d_s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
            cudaMalloc(&out.d_b, hb.size() * 2); cudaMemcpy(out.d_b, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);
            out.bytes = hw.size() * 4 + hs.size() * 2 + hb.size() * 2; total_bytes += out.bytes;
            attach_optional_bias();
            return true;
        }
    }

    /* 2a-3. bitsandbytes NF4 / FP4 (single & nested double-quant!) */
    if (ts.has(prefix + ".weight.absmax") && ts.has(prefix + ".weight.quant_map") && ts.has(prefix + ".weight")) {
        const TensorEntry* pw = ts.get(prefix + ".weight");
        const TensorEntry* pa = ts.get(prefix + ".weight.absmax");
        const TensorEntry* pqm = ts.get(prefix + ".weight.quant_map");
        if (!pw || !pa || !pqm) return false;
        uint32_t gs = 64u, nested_gs = 256u;
        float nested_off = 0.0f;
        for (const char* qst : { ".weight.quant_state.bitsandbytes__nf4", ".weight.quant_state.bitsandbytes__fp4" }) {
            if (ts.has(prefix + qst)) {
                std::vector<uint8_t> rjs;
                if (ts.read_tensor_host(prefix + qst, rjs)) {
                    std::string jstr(reinterpret_cast<const char*>(rjs.data()), rjs.size());
                    JVal jv;
                    if (parse_json(jstr, jv)) {
                        gs = static_cast<uint32_t>(jv.get_i64("blocksize", 64));
                        nested_gs = static_cast<uint32_t>(jv.get_i64("nested_blocksize", 256));
                        nested_off = static_cast<float>(jv.get_f64("nested_offset", 0.0));
                    }
                }
            }
        }
        std::vector<uint8_t> rw, ra, rqm;
        if (!ts.read_tensor_host(prefix + ".weight", rw) ||
            !ts.read_tensor_host(prefix + ".weight.absmax", ra) ||
            !ts.read_tensor_host(prefix + ".weight.quant_map", rqm)) return false;
        size_t num_blks = (static_cast<size_t>(full_N) * full_K) / gs;
        std::vector<float> abs_f32(num_blks);
        if (ts.has(prefix + ".weight.nested_absmax") && ts.has(prefix + ".weight.nested_quant_map")) {
            std::vector<uint8_t> rna, rnqm;
            if (!ts.read_tensor_host(prefix + ".weight.nested_absmax", rna) ||
                !ts.read_tensor_host(prefix + ".weight.nested_quant_map", rnqm)) return false;
            const float* nabs = reinterpret_cast<const float*>(rna.data());
            const float* nqm  = reinterpret_cast<const float*>(rnqm.data());
            for (size_t b = 0; b < num_blks; ++b) abs_f32[b] = nqm[ra[b]] * nabs[b / nested_gs] + nested_off;
        } else {
            for (size_t b = 0; b < num_blks; ++b) abs_f32[b] = host_elem_to_f32(ra.data(), pa->dtype, b);
        }
        /* Repack bnb [high nibble = even idx, low nibble = odd idx] -> LSB-first U32 [n_loc, k_loc/8] */
        if (split_k && (k_loc % gs || k_loc % 8u)) return false;
        uint32_t loc_words = k_loc / 8u, loc_g = k_loc / gs, full_g = full_K / gs;
        std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * loc_words, 0u);
        std::vector<uint16_t> hs(static_cast<size_t>(n_loc) * loc_g);
        for (uint32_t r = 0; r < n_loc; ++r) {
            size_t src_elem0 = static_cast<size_t>(src_row_for(r)) * full_K + c0;
            uint32_t* drow = hw.data() + static_cast<size_t>(r) * loc_words;
            for (uint32_t c = 0; c < k_loc; c += 2u) {
                uint8_t byte = rw[(src_elem0 + c) >> 1u];
                uint32_t q0 = (byte >> 4u) & 0xFu, q1 = byte & 0xFu;
                drow[c >> 3u] |= (q0 << ((c & 7u) * 4u)) | (q1 << (((c + 1u) & 7u) * 4u));
            }
            for (uint32_t g = 0; g < loc_g; ++g) {
                hs[static_cast<size_t>(r) * loc_g + g] = host_f32_to_bf16(abs_f32[static_cast<size_t>(src_row_for(r)) * full_g + (c0 / gs) + g]);
            }
        }
        out.kind = MAT_NF4; out.N = n_loc; out.K = k_loc; out.bits = 4u; out.gs = gs; out.wpr = loc_words;
        cudaMalloc(&out.d_w, hw.size() * 4); cudaMemcpy(out.d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, hs.size() * 2); cudaMemcpy(out.d_s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_b, 16 * 4);        cudaMemcpy(out.d_b, rqm.data(), 16 * 4, cudaMemcpyHostToDevice);
        out.bytes = hw.size() * 4 + hs.size() * 2 + 64; total_bytes += out.bytes;
        attach_optional_bias();
        return true;
    }

    /* 2a-4. ExLlamaV3 EXL3 (.trellis I16 [K/16, N/16, 8*bits2] + .suh/.su + .svh/.sv + .mcg/.mul1)
     * Native Compressed GPU MAT_EXL3 (zero CPU decompress, 45x faster load, 3.1x less VRAM,
     * native Trellis GEMV for M=1..16 + GPU superblock FP8 TC prefill for M>=17)! */
    if (ts.has(prefix + ".trellis") && (ts.has(prefix + ".suh") || ts.has(prefix + ".su"))) {
        const TensorEntry* pt = ts.get(prefix + ".trellis");
        if (!pt || pt->shape.size() != 3) return false;
        const uint32_t tk = static_cast<uint32_t>(pt->shape[0]);
        const uint32_t tn = static_cast<uint32_t>(pt->shape[1]);
        const uint32_t words = static_cast<uint32_t>(pt->shape[2]);
        const uint32_t bits2 = words / 8u;
        const uint32_t variant = ts.has(prefix + ".mul1") ? 2u : (ts.has(prefix + ".mcg") ? 1u : 0u);

        std::vector<float> su(tk * 16u), sv(tn * 16u);
        auto read_side = [&](const std::string& s_f16, const std::string& s_i16, std::vector<float>& dst) -> bool {
            if (ts.has(s_f16)) {
                std::vector<uint8_t> r; if (!ts.read_tensor_host(s_f16, r)) return false;
                const TensorEntry* pe = ts.get(s_f16);
                for (size_t i = 0; i < dst.size(); ++i) dst[i] = host_elem_to_f32(r.data(), pe->dtype, i);
                return true;
            }
            if (ts.has(s_i16)) {
                std::vector<uint8_t> r; if (!ts.read_tensor_host(s_i16, r)) return false;
                const uint16_t* pk = reinterpret_cast<const uint16_t*>(r.data());
                for (size_t i = 0; i < dst.size(); ++i) dst[i] = ((pk[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
                return true;
            }
            return false;
        };
        if (!read_side(prefix + ".suh", prefix + ".su", su) ||
            !read_side(prefix + ".svh", prefix + ".sv", sv)) return false;

        const uint32_t full_k_pad = tk * 16u;
        const uint32_t full_n_pad = tn * 16u;
        const bool full_row_slice = (base_r == 0u && n_loc == full_N && full_N <= full_n_pad);
        const bool aligned_row_slice = ((base_r & 127u) == 0u && (n_loc & 127u) == 0u && (base_r + n_loc <= full_n_pad));
        const bool aligned_col_slice = (full_k_pad == full_K) && ((c0 & 127u) == 0u) && ((k_loc & 127u) == 0u) && (c0 + k_loc <= full_k_pad);
        const bool native_exl3_ok = !is_b16_cyclic && (weight_mode != BE_WEIGHT_BF12) &&
            (bits2 >= 2u && bits2 <= 16u) && ((tk & 7u) == 0u) && ((tn & 7u) == 0u) &&
            aligned_col_slice && (full_row_slice || aligned_row_slice);

        if (native_exl3_ok) {
            const uint32_t tk_off = c0 >> 4u;
            const uint32_t tk_loc = k_loc >> 4u;
            const uint32_t tn_off = base_r >> 4u;
            const uint32_t tn_loc = full_row_slice ? tn : (n_loc >> 4u);
            const uint32_t n_pad_loc = tn_loc << 4u;
            const size_t trel_elems = static_cast<size_t>(tk_loc) * tn_loc * words;
            const size_t trel_bytes = trel_elems * sizeof(uint16_t);
            std::vector<uint16_t> htrel(trel_elems);
            if (tn_loc == tn) {
                /* Contiguous in file (TP=1 replicated OR TP=2/3/4 row-shard cols!) -> zero extra host buffer! */
                const uint64_t byte_off = pt->data_off + static_cast<uint64_t>(tk_off) * tn * words * sizeof(uint16_t);
                if (!ts.read_slice(pt->file, byte_off, htrel.data(), trel_bytes)) return false;
            } else {
                /* Col-shard rows: slice [tk_off..tk_off+tk_loc, tn_off..tn_off+tn_loc, 0..words] */
                const size_t slice_row_bytes = static_cast<size_t>(tn_loc) * words * sizeof(uint16_t);
                const size_t full_k_stride   = static_cast<size_t>(tn) * words * sizeof(uint16_t);
                const uint64_t col_byte_off  = static_cast<uint64_t>(tn_off) * words * sizeof(uint16_t);
                for (uint32_t ik = 0u; ik < tk_loc; ++ik) {
                    const uint64_t off = pt->data_off + static_cast<uint64_t>(tk_off + ik) * full_k_stride + col_byte_off;
                    if (!ts.read_slice(pt->file, off,
                                       reinterpret_cast<uint8_t*>(htrel.data()) + static_cast<size_t>(ik) * slice_row_bytes,
                                       slice_row_bytes)) return false;
                }
            }
            out.kind = MAT_EXL3;
            out.N = n_loc;
            out.K = k_loc;
            out.bits = bits2;
            out.wpr = words;
            out.exl3_n_pad = n_pad_loc;
            out.exl3_variant = variant;
            cudaMalloc(&out.d_w, trel_bytes);
            cudaMemcpy(out.d_w, htrel.data(), trel_bytes, cudaMemcpyHostToDevice);
            cudaMalloc(&out.d_exl3_su, static_cast<size_t>(k_loc) * sizeof(float));
            cudaMemcpy(out.d_exl3_su, su.data() + c0, static_cast<size_t>(k_loc) * sizeof(float), cudaMemcpyHostToDevice);
            cudaMalloc(&out.d_exl3_sv, static_cast<size_t>(n_pad_loc) * sizeof(float));
            cudaMemcpy(out.d_exl3_sv, sv.data() + base_r, static_cast<size_t>(n_pad_loc) * sizeof(float), cudaMemcpyHostToDevice);
            out.bytes = trel_bytes + static_cast<size_t>(k_loc + n_pad_loc) * sizeof(float);
            total_bytes += out.bytes;
            attach_optional_bias();
            return true;
        }

        static std::vector<float> cb_cache[3];
        if (cb_cache[variant].empty()) {
            cb_cache[variant].resize(65536);
            for (uint32_t x = 0; x < 65536u; ++x) {
                double val = 0.0;
                if (variant <= 1u) {
                    uint32_t p = (variant == 0u) ? (x * 89226354u + 64248484u) : (x * 0xcbac1fedu);
                    uint32_t h = (p & 0x8fff8fffu) ^ 0x3b603b60u;
                    val = static_cast<double>(host_fp16_bits_to_f32(static_cast<uint16_t>(h))) +
                          static_cast<double>(host_fp16_bits_to_f32(static_cast<uint16_t>(h >> 16)));
                } else {
                    uint32_t p = x * 0x83dcd12du;
                    uint32_t s = (p & 0xffu) + ((p >> 8) & 0xffu) + ((p >> 16) & 0xffu) + (p >> 24);
                    val = static_cast<double>(1024u + s) * static_cast<double>(host_fp16_bits_to_f32(0x1eeeu)) +
                          static_cast<double>(host_fp16_bits_to_f32(0xc931u));
                }
                cb_cache[variant][x] = host_fp16_bits_to_f32(host_f32_to_fp16_bits(static_cast<float>(val)));
            }
        }
        const float* cb = cb_cache[variant].data();

        std::vector<uint8_t> rt;
        if (!ts.read_tensor_host(prefix + ".trellis", rt)) return false;

        const uint16_t* trel = reinterpret_cast<const uint16_t*>(rt.data());
        std::vector<uint16_t> hbf16(static_cast<size_t>(n_loc) * k_loc);
        const uint32_t kb128 = tk / 8u, nb128 = tn / 8u;
        const uint32_t ring_bits = words * 16u;
        uint32_t nth = std::min<uint32_t>(8u, std::max(1u, kb128));
        std::vector<std::thread> pool;
        for (uint32_t th = 0; th < nth; ++th) {
            pool.emplace_back([&, th]() {
                std::vector<double> blk(128 * 128);
                double col[128];
                for (uint32_t bk = th; bk < kb128; bk += nth) {
                    uint32_t k0 = bk * 128u;
                    if (k0 + 128u <= c0 || k0 >= c0 + k_loc) continue;
                    for (uint32_t bn = 0; bn < nb128; ++bn) {
                        uint32_t n0 = bn * 128u;
                        if (n0 + 128u <= base_r || n0 >= base_r + n_loc) continue;
                        for (uint32_t sk = 0; sk < 8u; ++sk) {
                            for (uint32_t sn = 0; sn < 8u; ++sn) {
                                const uint16_t* pk = trel + (static_cast<size_t>(bk * 8u + sk) * tn + (bn * 8u + sn)) * words;
                                uint32_t end = 0;
                                for (uint32_t i = 0; i < 256u; ++i) {
                                    end += (bits2 >> 1u) + (((bits2 & 1u) != 0u) ? (i & 1u) : 0u);
                                    uint16_t state = 0;
                                    for (uint32_t b = 0; b < 16u; ++b) {
                                        uint32_t pos = (end + ring_bits - 16u + b) % ring_bits;
                                        uint32_t wi = pos >> 5u;
                                        uint32_t wd = static_cast<uint32_t>(pk[2u * wi]) | (static_cast<uint32_t>(pk[2u * wi + 1u]) << 16u);
                                        state = static_cast<uint16_t>((state << 1u) | ((wd >> (31u - (pos & 31u))) & 1u));
                                    }
                                    uint32_t ln = i >> 3u, j = i & 7u;
                                    uint32_t tr = 2u * (ln & 3u) + (j & 1u) + 8u * ((j >> 1u) & 1u);
                                    uint32_t tc = (ln >> 2u) + 8u * (j >> 2u);
                                    blk[(sk * 16u + tr) * 128u + (sn * 16u + tc)] = static_cast<double>(cb[state]);
                                }
                            }
                        }
                        for (uint32_t nl = 0; nl < 128u; ++nl) {
                            for (uint32_t kl = 0; kl < 128u; ++kl) col[kl] = blk[kl * 128u + nl];
                            host_fwht128_inplace(col);
                            for (uint32_t kl = 0; kl < 128u; ++kl) blk[kl * 128u + nl] = col[kl];
                        }
                        for (uint32_t kl = 0; kl < 128u; ++kl) host_fwht128_inplace(&blk[kl * 128u]);
                        for (uint32_t nl = 0; nl < 128u; ++nl) {
                            uint32_t gn = n0 + nl;
                            if (gn < base_r || gn >= base_r + n_loc) continue;
                            double sv_v = static_cast<double>(sv[gn]) * (1.0 / 128.0);
                            uint16_t* drow = hbf16.data() + static_cast<size_t>(gn - base_r) * k_loc;
                            for (uint32_t kl = 0; kl < 128u; ++kl) {
                                uint32_t gk = k0 + kl;
                                if (gk < c0 || gk >= c0 + k_loc) continue;
                                float wv = static_cast<float>(blk[kl * 128u + nl] * static_cast<double>(su[gk]) * sv_v);
                                drow[gk - c0] = host_f32_to_bf16(wv);
                            }
                        }
                    }
                }
            });
        }
        for (auto& t : pool) t.join();
        out.N = n_loc; out.K = k_loc;
        if (weight_mode == BE_WEIGHT_BF12 && (k_loc % 8u) == 0u && n_loc > 512u) {
            __nv_bfloat16* d_tmp = nullptr;
            cudaMalloc(&d_tmp, hbf16.size() * 2);
            cudaMemcpy(d_tmp, hbf16.data(), hbf16.size() * 2, cudaMemcpyHostToDevice);
            size_t w12_bytes = static_cast<size_t>(n_loc) * (k_loc / 8u) * 12u;
            cudaMalloc(&out.d_w, w12_bytes);
            size_t tot_g = static_cast<size_t>(n_loc) * (k_loc / 8u);
            k_spark_bf12_pack<<<static_cast<unsigned>((tot_g + 255) / 256), 256>>>(
                Bf12PackDesc{ d_tmp, reinterpret_cast<uint32_t*>(out.d_w), n_loc, k_loc });
            cudaDeviceSynchronize(); cudaFree(d_tmp);
            out.kind = MAT_BF12; out.bytes = w12_bytes;
        } else {
            out.kind = MAT_BF16; out.bytes = hbf16.size() * 2;
            cudaMalloc(&out.d_w, out.bytes);
            cudaMemcpy(out.d_w, hbf16.data(), out.bytes, cudaMemcpyHostToDevice);
        }
        total_bytes += out.bytes;
        attach_optional_bias();
        return true;
    }

    /* 2b-0. Compressed-Tensors NVFP4 / MXFP4 (.weight_packed U8 [N, K/2] + .weight_scale F8_E4M3/U8).
     * ModelOpt files name the same packed bytes ".weight" and add a scalar .weight_scale_2. */
    const TensorEntry* p_mo = ts.has(prefix + ".weight_packed") ? nullptr : ts.get(prefix + ".weight");
    const bool modelopt_nvfp4 = p_mo && p_mo->dtype == "U8" && p_mo->shape.size() == 2 &&
        static_cast<uint64_t>(p_mo->shape[1]) * 2u == full_K &&
        ts.has(prefix + ".weight_scale") && ts.get(prefix + ".weight_scale")->dtype == "F8_E4M3";
    if (modelopt_nvfp4 || (ts.has(prefix + ".weight_packed") && ts.has(prefix + ".weight_scale") &&
        ts.get(prefix + ".weight_packed")->dtype == "U8")) {
        const TensorEntry* pw = modelopt_nvfp4 ? p_mo : ts.get(prefix + ".weight_packed");
        const TensorEntry* ps = ts.get(prefix + ".weight_scale");
        if (!pw || !ps || pw->shape.size() < 2) return false;
        const bool is_nvfp4 = (ps->dtype == "F8_E4M3" || ts.has(prefix + ".weight_global_scale") || ts.has(prefix + ".weight_scale_2"));
        const uint32_t gs = is_nvfp4 ? 16u : 32u;
        if (split_k && k_loc % gs) return false;
        const uint32_t full_g = full_K / gs, loc_g = k_loc / gs, loc_words = k_loc / 8u;
        float gmult = 1.0f;
        if (ts.has(prefix + ".weight_global_scale")) {
            std::vector<uint8_t> rg;
            if (ts.read_tensor_host(prefix + ".weight_global_scale", rg) && rg.size() >= 4) {
                float gv = 1.0f; memcpy(&gv, rg.data(), 4);
                if (gv != 0.0f) gmult = 1.0f / gv; /* NvFp4Reciprocal! */
            }
        } else if (ts.has(prefix + ".weight_scale_2")) {
            std::vector<uint8_t> rg;
            if (ts.read_tensor_host(prefix + ".weight_scale_2", rg) && rg.size() >= 4) memcpy(&gmult, rg.data(), 4);
        }
        std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * loc_words);
        std::vector<uint8_t>  hs(static_cast<size_t>(n_loc) * loc_g);
        if (!read_rows(pw, full_K / 2, c0 / 2, k_loc / 2, hw.data())) return false;
        if (!read_rows(ps, full_g, c0 / gs, loc_g, hs.data())) return false;
        out.kind = MAT_FP4_MICRO; out.N = n_loc; out.K = k_loc;
        out.bits = is_nvfp4 ? 1u : 0u; out.gs = gs; out.wpr = loc_words; out.global_mult = gmult;
        cudaMalloc(&out.d_w, hw.size() * 4); cudaMemcpy(out.d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, hs.size());     cudaMemcpy(out.d_s, hs.data(), hs.size(), cudaMemcpyHostToDevice);
        out.bytes = hw.size() * 4 + hs.size(); total_bytes += out.bytes;
        attach_optional_bias();
        return true;
    }

    /* Compressed-Tensors integer scales and zero points, as affine scales and biases. Tables that can't be used end
     * the load: many callers treat a matrix that returns false as absent. */
    auto ct_scales = [&](const TensorEntry* ps, uint64_t file_rows, uint32_t bits, uint32_t& gs,
                         std::vector<uint16_t>& hs, std::vector<uint16_t>& hb) {
        const TensorEntry* pz = ts.get(prefix + ".weight_zero_point");
        const TensorEntry* po = ts.get(prefix + ".weight_g_idx");
        std::vector<uint8_t> rs, rz, ro;
        if (!ts.read_tensor_host(prefix + ".weight_scale", rs) ||
            (pz && !ts.read_tensor_host(prefix + ".weight_zero_point", rz)) ||
            (po && !ts.read_tensor_host(prefix + ".weight_g_idx", ro))) throw TensorLoadError{prefix + ".weight_scale"};
        BeCtScales sc;
        const char* why = be_ct_scales(ps->shape, file_rows, full_K, bits, pz ? pz->dtype : "", std::move(rz),
                                       po ? po->dtype : "", ro, sc);
        if (!why && sc.rows > 1u && src_row_for(n_loc - 1u) >= sc.rows) why = "the scales don't fit the weight";
        gs = sc.kept_group(k_loc, c0);
        if (why) {
            fprintf(stderr, "Spark: %s.weight_scale: %s\n", prefix.c_str(), why);
            throw TensorLoadError{prefix + ".weight_scale"};
        }
        const uint32_t loc_g = k_loc / gs;
        hs.resize(static_cast<size_t>(n_loc) * loc_g);
        hb.resize(static_cast<size_t>(n_loc) * loc_g);
        for (uint32_t r = 0; r < n_loc; ++r) {
            for (uint32_t g = 0; g < loc_g; ++g) {
                const uint64_t sr = src_row_for(r), sk = static_cast<uint64_t>(c0) + static_cast<uint64_t>(g) * gs;
                const float v = host_elem_to_f32(rs.data(), ps->dtype, sc.index(sr, sk));
                const uint16_t s = host_f32_to_bf16(v);
                hs[static_cast<size_t>(r) * loc_g + g] = s;
                hb[static_cast<size_t>(r) * loc_g + g] = host_f32_to_bf16(sc.bias(sr, sk, s));
            }
        }
    };

    /* 2b. Compressed-Tensors pack-quantized (.weight_packed I32 [N, K*bits/32] + .weight_scale) */
    if (ts.has(prefix + ".weight_packed") && ts.has(prefix + ".weight_scale")) {
        const TensorEntry* pw = ts.get(prefix + ".weight_packed");
        const TensorEntry* ps = ts.get(prefix + ".weight_scale");
        if (!pw || !ps || pw->shape.size() < 2) return false;
        const uint32_t full_words = static_cast<uint32_t>(pw->shape[1]);
        const uint32_t bits = static_cast<uint32_t>(static_cast<uint64_t>(full_words) * 32u / full_K);
        if (bits < 2u || bits > 8u || static_cast<uint64_t>(full_words) * 32u != static_cast<uint64_t>(full_K) * bits)
            throw TensorLoadError{prefix + ".weight_packed"};
        if (split_k && ((k_loc | c0) % 16u || (k_loc * bits) % 32u || (c0 * bits) % 32u)) return false;
        if (k_loc % 16u) throw TensorLoadError{prefix + ".weight_packed"};
        const uint32_t loc_words = (k_loc * bits) / 32u, word_off = (c0 * bits) / 32u;
        uint32_t gs = 0;
        std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * loc_words);
        std::vector<uint16_t> hs, hb;
        if (!read_rows(pw, full_words * 4, word_off * 4, loc_words * 4, hw.data())) return false;
        ct_scales(ps, static_cast<uint64_t>(pw->shape[0]), bits, gs, hs, hb);
        out.kind = MAT_JANG_AFFINE; out.N = n_loc; out.K = k_loc; out.bits = bits; out.gs = gs; out.wpr = loc_words;
        cudaMalloc(&out.d_w, hw.size() * 4); cudaMemcpy(out.d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, hs.size() * 2); cudaMemcpy(out.d_s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_b, hb.size() * 2); cudaMemcpy(out.d_b, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);
        out.bytes = hw.size() * 4 + hs.size() * 2 + hb.size() * 2;
        total_bytes += out.bytes;
        attach_optional_bias();
        return true;
    }

    /* 2c. GPTQ-Int4 (.qweight [K/8, N]) & AWQ-Int4 (.qweight [K, N/8]) -> Repack to row-major MAT_JANG_AFFINE! */
    if (ts.has(prefix + ".qweight") && ts.has(prefix + ".qzeros") && ts.has(prefix + ".scales")) {
        const TensorEntry* pqw = ts.get(prefix + ".qweight");
        const TensorEntry* pqz = ts.get(prefix + ".qzeros");
        const TensorEntry* psc = ts.get(prefix + ".scales");
        if (!pqw || !pqz || !psc || pqw->shape.size() != 2 || psc->shape.size() != 2) return false;
        std::vector<uint8_t> rqw, rqz, rsc;
        if (!ts.read_tensor_host(prefix + ".qweight", rqw) ||
            !ts.read_tensor_host(prefix + ".qzeros", rqz) ||
            !ts.read_tensor_host(prefix + ".scales", rsc)) return false;
        const uint32_t* qw = reinterpret_cast<const uint32_t*>(rqw.data());
        const uint32_t* qz = reinterpret_cast<const uint32_t*>(rqz.data());
        const uint32_t tot_N = static_cast<uint32_t>(psc->shape[1]);
        const uint32_t tot_G = static_cast<uint32_t>(psc->shape[0]);
        const uint32_t gs = full_K / tot_G;
        const bool is_awq = (pqw->shape[0] == full_K && pqw->shape[1] * 8ULL == tot_N);
        constexpr uint32_t kAwqShift[8] = { 0u, 16u, 4u, 20u, 8u, 24u, 12u, 28u };

        if (split_k && (k_loc % gs || k_loc % 8u)) return false;
        const uint32_t loc_words = k_loc / 8u;
        const uint32_t loc_g = k_loc / gs;
        const uint32_t g_off = c0 / gs;
        std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * loc_words, 0u);
        std::vector<uint16_t> hs(static_cast<size_t>(n_loc) * loc_g);
        std::vector<uint16_t> hb(static_cast<size_t>(n_loc) * loc_g);

        for (uint32_t r = 0; r < n_loc; ++r) {
            const uint32_t n = src_row_for(r);
            uint32_t* dst_row = hw.data() + static_cast<size_t>(r) * loc_words;
            if (is_awq) {
                const uint32_t nw = n >> 3u, nsh = kAwqShift[n & 7u];
                const uint32_t n_words = tot_N >> 3u;
                for (uint32_t c = 0; c < k_loc; ++c) {
                    uint32_t k = c0 + c;
                    uint32_t q4 = (qw[static_cast<size_t>(k) * n_words + nw] >> nsh) & 0xFu;
                    dst_row[c >> 3u] |= (q4 << ((c & 7u) * 4u));
                }
                for (uint32_t g = 0; g < loc_g; ++g) {
                    uint32_t fg = g_off + g;
                    float sc = host_elem_to_f32(rsc.data(), psc->dtype, static_cast<size_t>(fg) * tot_N + n);
                    uint32_t z = (qz[static_cast<size_t>(fg) * n_words + nw] >> nsh) & 0xFu;
                    hs[static_cast<size_t>(r) * loc_g + g] = host_f32_to_bf16(sc);
                    hb[static_cast<size_t>(r) * loc_g + g] = host_f32_to_bf16(-sc * static_cast<float>(z));
                }
            } else {
                const uint32_t nw = n >> 3u, nsh = (n & 7u) * 4u;
                const uint32_t n_words = tot_N >> 3u;
                for (uint32_t c = 0; c < k_loc; ++c) {
                    uint32_t k = c0 + c;
                    uint32_t q4 = (qw[static_cast<size_t>(k >> 3u) * tot_N + n] >> ((k & 7u) * 4u)) & 0xFu;
                    dst_row[c >> 3u] |= (q4 << ((c & 7u) * 4u));
                }
                for (uint32_t g = 0; g < loc_g; ++g) {
                    uint32_t fg = g_off + g;
                    float sc = host_elem_to_f32(rsc.data(), psc->dtype, static_cast<size_t>(fg) * tot_N + n);
                    uint32_t z = ((qz[static_cast<size_t>(fg) * n_words + nw] >> nsh) + 1u) & 0xFu;
                    hs[static_cast<size_t>(r) * loc_g + g] = host_f32_to_bf16(sc);
                    hb[static_cast<size_t>(r) * loc_g + g] = host_f32_to_bf16(-sc * static_cast<float>(z));
                }
            }
        }
        out.kind = MAT_JANG_AFFINE; out.N = n_loc; out.K = k_loc; out.bits = 4u; out.gs = gs; out.wpr = loc_words;
        cudaMalloc(&out.d_w, hw.size() * 4); cudaMemcpy(out.d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, hs.size() * 2); cudaMemcpy(out.d_s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_b, hb.size() * 2); cudaMemcpy(out.d_b, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);
        out.bytes = hw.size() * 4 + hs.size() * 2 + hb.size() * 2;
        total_bytes += out.bytes;
        attach_optional_bias();
        return true;
    }

    /* 3. Standard dense or GGUF weight (.weight or direct name) */
    std::string wname = ts.has(prefix + ".weight") ? (prefix + ".weight") : prefix;
    const TensorEntry* pw = ts.get(wname);
    if (!pw) return false;

    if (pw->dtype.rfind("GGUF_", 0) == 0) {
        size_t qblk = 32, bsz = 18;
        if (pw->dtype == "GGUF_Q4_0")      { qblk = 32;  bsz = 18;  out.kind = MAT_GGUF_Q4_0; }
        else if (pw->dtype == "GGUF_Q4_1") { qblk = 32;  bsz = 20;  out.kind = MAT_GGUF_Q4_1; }
        else if (pw->dtype == "GGUF_Q5_0") { qblk = 32;  bsz = 22;  out.kind = MAT_GGUF_Q5_0; }
        else if (pw->dtype == "GGUF_Q5_1") { qblk = 32;  bsz = 24;  out.kind = MAT_GGUF_Q5_1; }
        else if (pw->dtype == "GGUF_Q8_0") { qblk = 32;  bsz = 34;  out.kind = MAT_GGUF_Q8_0; }
        else if (pw->dtype == "GGUF_IQ4_NL"){qblk = 32;  bsz = 18;  out.kind = MAT_GGUF_IQ4_NL; }
        else if (pw->dtype == "GGUF_Q2_K") { qblk = 256; bsz = 84;  out.kind = MAT_GGUF_Q2_K; }
        else if (pw->dtype == "GGUF_Q3_K") { qblk = 256; bsz = 110; out.kind = MAT_GGUF_Q3_K; }
        else if (pw->dtype == "GGUF_Q4_K") { qblk = 256; bsz = 144; out.kind = MAT_GGUF_Q4_K; }
        else if (pw->dtype == "GGUF_Q5_K") { qblk = 256; bsz = 176; out.kind = MAT_GGUF_Q5_K; }
        else if (pw->dtype == "GGUF_Q6_K") { qblk = 256; bsz = 210; out.kind = MAT_GGUF_Q6_K; }
        else if (pw->dtype.rfind("GGUF_EXT:", 0) == 0) {
            uint32_t gtype = static_cast<uint32_t>(atoi(pw->dtype.c_str() + 9));
            uint32_t qk32 = 0, b32 = 0;
            if (!be_gguf_ext_geom(gtype, &qk32, &b32)) return false;
            qblk = qk32; bsz = b32; out.kind = MAT_GGUF_EXT;
            out.bits = gtype; out.gs = qk32; out.wpr = b32;
        }
        else return false;

        if (split_k && (k_loc % qblk)) return false;
        size_t row_bytes = (full_K / qblk) * bsz;
        std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * (k_loc / qblk) * bsz);
        if (!read_rows(pw, row_bytes, (c0 / qblk) * bsz, (k_loc / qblk) * bsz, hw.data())) return false;
        unpair_rows(hw);
        out.N = n_loc; out.K = k_loc;
        cudaMalloc(&out.d_w, hw.size()); cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        out.bytes = hw.size(); total_bytes += out.bytes;
        attach_optional_bias();
        return true;
    }

    /* Compressed-Tensors int-quantized W8A8 / W8A16 (.weight I8 [N, K] + .weight_scale) */
    if (pw->dtype == "I8" && ts.has(prefix + ".weight_scale")) {
        const TensorEntry* ps = ts.get(prefix + ".weight_scale");
        if (!ps) return false;
        if (split_k && (k_loc | c0) % 16u) return false;
        if (k_loc % 16u) throw TensorLoadError{prefix + ".weight"};
        std::vector<int8_t> ri8(static_cast<size_t>(n_loc) * k_loc);
        if (!read_rows(pw, full_K, c0, k_loc, ri8.data())) return false;
        const uint32_t loc_words = k_loc / 4u;
        uint32_t gs = 0;
        std::vector<uint32_t> hw(static_cast<size_t>(n_loc) * loc_words);
        uint8_t* du8 = reinterpret_cast<uint8_t*>(hw.data());
        for (size_t i = 0; i < ri8.size(); ++i) du8[i] = static_cast<uint8_t>(static_cast<int>(ri8[i]) + 128);
        std::vector<uint16_t> hs, hb;
        ct_scales(ps, static_cast<uint64_t>(pw->shape[0]), 8u, gs, hs, hb);
        out.kind = MAT_JANG_AFFINE; out.N = n_loc; out.K = k_loc; out.bits = 8u; out.gs = gs; out.wpr = loc_words;
        cudaMalloc(&out.d_w, hw.size() * 4); cudaMemcpy(out.d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, hs.size() * 2); cudaMemcpy(out.d_s, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_b, hb.size() * 2); cudaMemcpy(out.d_b, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);
        out.bytes = hw.size() * 4 + hs.size() * 2 + hb.size() * 2; total_bytes += out.bytes;
        attach_optional_bias();
        return true;
    }

    if (pw->dtype == "F8_E4M3" && (ts.has(prefix + ".weight_scale_inv") || ts.has(prefix + ".weight_scale"))) {
        const std::string sname = ts.has(prefix + ".weight_scale_inv") ? (prefix + ".weight_scale_inv") : (prefix + ".weight_scale");
        const TensorEntry* ps = ts.get(sname);
        if (!ps) return false;
        const uint32_t tot_N = static_cast<uint32_t>(pw->shape[0]);
        uint32_t s_rows = (ps->shape.size() >= 1) ? static_cast<uint32_t>(ps->shape[0]) : 1u;
        uint32_t s_cols = (ps->shape.size() >= 2) ? static_cast<uint32_t>(ps->shape[1]) : 1u;
        // Blocks are 128 wide unless the scale count says otherwise. The last one can be partial.
        auto block = [](uint32_t size, uint32_t scales) {
            return scales == (size + 127u) / 128u ? 128u : (size + scales - 1u) / scales;
        };
        const uint32_t blk_n = (s_rows >= tot_N) ? 1u : block(tot_N, s_rows);
        const uint32_t blk_k = (s_cols == 1u) ? full_K : block(full_K, s_cols);
        // A split can start inside a scale block. Use smaller blocks that do line up and repeat the scales.
        const uint32_t sub_n = s_rows > 1u ? std::gcd(blk_n, is_b16_cyclic ? 16u : base_r) : blk_n;
        const uint32_t sub_k = (split_k && s_cols > 1u) ? std::gcd(blk_k, k_loc) : blk_k;
        if (sub_k != blk_k && sub_k % 32u) return false;

        std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * k_loc);
        if (!read_rows(pw, full_K, c0, k_loc, hw.data())) return false;
        std::vector<uint8_t> sraw;
        if (!ts.read_tensor_host(sname, sraw)) return false;
        uint32_t sn_loc = (n_loc + sub_n - 1u) / sub_n, sk_loc = (k_loc + sub_k - 1u) / sub_k;
        std::vector<float> sf_loc(static_cast<size_t>(sn_loc) * sk_loc);
        for (uint32_t r = 0; r < sn_loc; ++r) {
            for (uint32_t c = 0; c < sk_loc; ++c) {
                uint32_t sr_i = std::min(src_row_for(r * sub_n) / blk_n, s_rows - 1u);
                uint32_t sc_i = std::min((c0 + c * sub_k) / blk_k, s_cols - 1u);
                sf_loc[static_cast<size_t>(r) * sk_loc + c] = host_elem_to_f32(sraw.data(), ps->dtype, static_cast<size_t>(sr_i) * s_cols + sc_i);
            }
        }
        out.kind = MAT_BLOCK_FP8; out.N = n_loc; out.K = k_loc; out.bits = sub_n; out.gs = sub_k;
        cudaMalloc(&out.d_w, hw.size()); cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&out.d_s, sf_loc.size() * 4); cudaMemcpy(out.d_s, sf_loc.data(), sf_loc.size() * 4, cudaMemcpyHostToDevice);
        out.bytes = hw.size() + sf_loc.size() * 4;
        total_bytes += out.bytes;
        attach_optional_bias();
        return true;
    }

    if (pw->dtype != "F32" && pw->dtype != "BF16" && pw->dtype != "F16") {
        fprintf(stderr, "Spark: unsupported dtype '%s' for matrix %s\n", pw->dtype.c_str(), wname.c_str());
        throw TensorLoadError{wname};
    }
    // GGUF stacks all experts of a layer in one tensor, and its tools drop an axis of size 1.
    const bool expert_stack = pw->shape.size() == 3 && prefix.size() > 5u &&
                              prefix.compare(prefix.size() - 5u, 5u, "_exps") == 0 &&
                              pw->shape[1] == full_N && pw->shape[2] == full_K;
    // Qwen4's original layout does the same: experts.gate_up_proj [E, 2*I, H] (gate rows, then up rows) and experts.down_proj [E, H, I].
    const auto named = [&](const char* tail) {
        const size_t n = strlen(tail);
        return prefix.size() > n && prefix.compare(prefix.size() - n, n, tail) == 0;
    };
    const bool qwen4_expert_stack = pw->shape.size() == 3 && pw->shape[2] == full_K &&
                                 ((named(".experts.gate_up_proj") && pw->shape[1] == 2ull * full_N) ||
                                  (named(".experts.down_proj") && pw->shape[1] == full_N)) &&
                                 static_cast<uint64_t>(sub_r0) + full_N <= pw->shape[0] * pw->shape[1];
    const bool single_row = pw->shape.size() == 1 && full_N == 1u && pw->shape[0] == full_K;
    if (pw->shape.size() != 2 && !expert_stack && !qwen4_expert_stack && !single_row) {
        fprintf(stderr, "Spark: matrix %s has %zu axes, expected 2\n", wname.c_str(), pw->shape.size());
        throw TensorLoadError{wname};
    }
    size_t elem_sz = (pw->dtype == "F32") ? 4 : 2;
    size_t row_bytes = static_cast<size_t>(full_K) * elem_sz;
    size_t loc_rb = static_cast<size_t>(k_loc) * elem_sz;
    std::vector<uint8_t> hw(static_cast<size_t>(n_loc) * loc_rb);
    if (!read_rows(pw, row_bytes, size_t(c0) * elem_sz, loc_rb, hw.data())) return false;
    unpair_rows(hw);
    out.N = n_loc; out.K = k_loc;
    if (pw->dtype == "BF16" && weight_mode == BE_WEIGHT_BF12 && (k_loc % 8u) == 0u && n_loc > 512u) {
        __nv_bfloat16* d_tmp = nullptr;
        cudaMalloc(&d_tmp, hw.size());
        cudaMemcpy(d_tmp, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        size_t w12_bytes = static_cast<size_t>(n_loc) * (k_loc / 8u) * 3u * 4u;
        cudaMalloc(&out.d_w, w12_bytes);
        size_t tot_g = static_cast<size_t>(n_loc) * (k_loc / 8u);
        k_spark_bf12_pack<<<static_cast<unsigned>((tot_g + 255) / 256), 256>>>(
            Bf12PackDesc{ d_tmp, reinterpret_cast<uint32_t*>(out.d_w), n_loc, k_loc });
        cudaDeviceSynchronize();
        cudaFree(d_tmp);
        out.kind = MAT_BF12; out.bytes = w12_bytes;
    } else {
        out.kind = (pw->dtype == "F32") ? MAT_F32 : ((pw->dtype == "BF16") ? MAT_BF16 : MAT_F16);
        cudaMalloc(&out.d_w, hw.size());
        cudaMemcpy(out.d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
        out.bytes = hw.size();
    }
    attach_optional_bias();
    total_bytes += out.bytes;
    return true;
}

static bool load_matrix(
    const TensorStore& ts, const std::string& prefix,
    uint32_t full_N, uint32_t full_K,
    uint32_t shard_mode, uint32_t tp_rank, uint32_t tp_ws,
    uint32_t weight_mode, BeMatrix& out, uint64_t& total_bytes, bool allow_bias = true,
    uint32_t sub_r0 = 0, GgufPairedRows pairs = {}, uint32_t sub_c0 = 0, uint32_t sub_k_loc = 0)
{
    if (!read_matrix(ts, prefix, full_N, full_K, shard_mode, tp_rank, tp_ws, weight_mode, out, total_bytes,
                     allow_bias, sub_r0, pairs, sub_c0, sub_k_loc)) return false;
    const bool need_s = (out.kind == MAT_JANGH2 || out.kind == MAT_JANGT || out.kind == MAT_JANG_AFFINE ||
                         out.kind == MAT_FP4_MICRO || out.kind == MAT_MXFP8 || out.kind == MAT_NF4 ||
                         out.kind == MAT_BLOCK_FP8);
    const bool need_b = (out.kind == MAT_JANG_AFFINE || out.kind == MAT_NF4);
    const bool need_exl3 = (out.kind == MAT_EXL3);
    if (!out.d_w || (need_s && !out.d_s) || (need_b && !out.d_b) ||
        (need_exl3 && (!out.d_exl3_su || !out.d_exl3_sv))) {
        out.free_gpu();
        throw OutOfMemory{prefix};
    }
    return true;
}

/* ============================================================================
 * 4. Layer & Engine Structs
 * ============================================================================ */
enum LayerKind { LAYER_ATTN = 0, LAYER_GDN = 1, LAYER_SHORTCONV = 2, LAYER_MLA = 3 };

struct CausalLayer {
    LayerKind kind = LAYER_ATTN;
    bool is_sliding = false;
    bool rope_is_dynamic_ntk = false;
    float rope_theta = 10000.0f;
    float rope_scale = 1.0f;
    float rope_mscale = 1.0f;
    bool interleaved_rope = false; /* rotary pairs are adjacent channels, not half a head apart */
    float rope_dyn_factor = 1.0f;
    uint32_t rope_orig_max_pos = 0u;
    float* d_rope_inv_freq = nullptr;
    uint32_t window = 0;

    /* Norms */
    float *d_in_norm = nullptr;
    float *d_post_attn_norm = nullptr;
    float *d_pre_ff_norm = nullptr;
    float *d_post_ff_norm = nullptr;
    float *d_q_norm = nullptr;
    float *d_k_norm = nullptr;
    bool qk_norm_full_row = false; /* OLMoE applies RMSNorm across full [num_heads*head_dim], not per-head */

    /* Attention & DeepSeek MLA weights */
    BeMatrix q_proj, k_proj, v_proj, o_proj, agate_proj;
    BeMatrix q_a_proj, q_b_proj, kv_a_proj, kv_b_proj;
    float *d_q_a_norm = nullptr, *d_kv_a_norm = nullptr;
    bool fused_q_gate = false; /* Qwen3.5/4 full-attn: q_proj emits [num_heads, 2, head_dim] = (Q, gate) */

    /* ShortConv weights (LFM2/2.5) */
    BeMatrix sc_in_proj, sc_out_proj;
    float *d_sc_conv_w = nullptr;
    float *d_sc_state = nullptr;
    uint32_t sc_k = 3;
    uint32_t sc_state_slots = 0u;

    /* GDN weights (Qwen3.5) */
    BeMatrix gdn_qkv, gdn_z, gdn_a, gdn_b, gdn_out;
    float *d_gdn_conv_w = nullptr, *d_gdn_a_log = nullptr, *d_gdn_dt_bias = nullptr, *d_gdn_norm_w = nullptr;
    float *d_gdn_conv_st = nullptr, *d_gdn_ssm_st = nullptr;
    uint32_t gdn_hk = 0, gdn_hv = 0, gdn_dk = 0, gdn_dv = 0, gdn_conv_k = 4;
    uint32_t gdn_state_slots = 0u;

    /* TP>1 AllReduce gating (prevents multiplying unsharded ShortConv / GDN / switch_mlp by tp_ws!) */
    bool o_needs_allreduce = true;
    bool down_needs_allreduce = true;

    /* Dense MLP or MoE (+ Shared Experts for DeepSeek / Qwen2-MoE / Qwen3.5-MoE) */
    bool is_moe = false;
    bool moe_use_sigmoid = false;
    bool has_shared_expert = false;
    BeMatrix gate_proj, up_proj, down_proj;
    BeMatrix shared_gate, shared_up, shared_down, shared_expert_gate;
    BeMatrix moe_router;
    float* d_expert_bias = nullptr;
    std::vector<BeMatrix> exp_gate, exp_up, exp_down;
    void** d_exp_gate_w = nullptr;
    void** d_exp_up_w = nullptr;
    void** d_exp_down_w = nullptr;
    uint8_t* d_exp_gate_fmt = nullptr;
    uint8_t* d_exp_up_fmt = nullptr;
    uint8_t* d_exp_down_fmt = nullptr;
    bool gpu_moe_gguf = false;
#ifdef BE_HAS_BLACKWELL
    void* d_bw_moe_gu = nullptr;
    void* d_bw_moe_dn = nullptr;
    bool bw_moe_owns_packed = false;
#endif
    /* Contiguous 3D GPU buffers for 4/6/8-bit Quantized Sparse MoE (switch_mlp & packed experts) */
    uint32_t *d_moe_gate_q = nullptr, *d_moe_up_q = nullptr, *d_moe_down_q = nullptr;
    uint16_t *d_moe_gate_s = nullptr, *d_moe_up_s = nullptr, *d_moe_down_s = nullptr;
    uint16_t *d_moe_gate_b = nullptr, *d_moe_up_b = nullptr, *d_moe_down_b = nullptr;
    MatKind moe_exp_kind = MAT_NONE;
    uint32_t moe_inter_loc = 0, moe_bits = 0, moe_gs = 0, moe_gu_wpr = 0, moe_dn_wpr = 0;

    /* Live Strata 3-Tier NVMe Expert Pager (`BE_EXPERT_OFFLOAD=ssd`) per-slot slab offsets */
    bool strata_offloaded = false;
    uint32_t strata_gate_off = 0u, strata_up_off = 0u, strata_down_off = 0u;
    uint32_t strata_gate_s_off = 0u, strata_gate_b_off = 0u;
    uint32_t strata_up_s_off = 0u, strata_up_b_off = 0u;
    uint32_t strata_down_s_off = 0u, strata_down_b_off = 0u;

    /* KV Cache (per-layer, allocated according to kv_mode) */
    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    float* d_k_scale = nullptr;
    float* d_v_scale = nullptr;
    uint64_t kv_layer_bytes = 0;
};

struct BertLayer {
    BeMatrix q, k, v, o, inter, out_proj;
    float *d_attn_ln_w = nullptr, *d_attn_ln_b = nullptr;
    float *d_out_ln_w = nullptr, *d_out_ln_b = nullptr;
};

struct VisionLayer {
    BeMatrix q, k, v, proj, fc1, up, fc2;
    float *d_n1_w = nullptr, *d_n1_b = nullptr;
    float *d_n2_w = nullptr, *d_n2_b = nullptr;
    bool n1_is_rms = false;
    bool n2_is_rms = false;
    bool is_swiglu = false;
};

} // namespace

struct Qwen4Runtime;
struct Hy41Runtime;
struct Ling33Runtime;
struct Ds41Runtime;
struct Glm54Runtime;
struct Kimi31Runtime;
#if defined(__CUDACC__)
struct Mistral5Runtime;
struct Inkling2Runtime;
#else
struct Mistral5Runtime {
    bool loaded = false;
    template <class... A> bool load(A&&...) { return false; }
    template <class... A> bool forward_rows(A&&...) { return false; }
    template <class... A> void reset_state(A&&...) {}
    void free_gpu() {}
    bool has_native_spec() const { return false; }
    template <class... A> bool prepare_spec_rollback(A&&...) { return true; }
    template <class... A> bool generate_mtp_spec(A&&...) { return false; }
};
struct Inkling2Runtime {
    bool loaded = false;
    template <class... A> bool load(A&&...) { return false; }
    template <class... A> bool forward_rows(A&&...) { return false; }
    template <class... A> void reset_state(A&&...) {}
    void free_gpu() {}
    bool has_native_spec() const { return false; }
    template <class... A> bool prepare_spec_rollback(A&&...) { return true; }
    template <class... A> void mtp_commit_taps(A&&...) {}
    template <class... A> bool generate_mtp_spec(A&&...) { return false; }
};
#endif

/* ============================================================================
 * Dedicated Background Async Terminal-Wait SSD Prefix Flusher + Bounded
 * Reusable Pinned DMA Staging Buffer + Dedicated `d2h_stream` (`< 2 ms` Save!)
 * ============================================================================ */
struct BeAsyncSsdFlusher {
    /* Pinned DMA staging buffer (`cudaHostAlloc`), prefaulted ONCE on allocation and reused
     * across turns with 0 steady-state allocations so `cudaMemcpyAsync` D2H runs truly async! */
    struct StagingBuf {
        uint8_t* ptr = nullptr;
        size_t cap = 0u;
        size_t len = 0u;

        StagingBuf() noexcept = default;
        ~StagingBuf() { reset(); }
        StagingBuf(const StagingBuf&) = delete;
        StagingBuf& operator=(const StagingBuf&) = delete;
        StagingBuf(StagingBuf&& o) noexcept : ptr(o.ptr), cap(o.cap), len(o.len) {
            o.ptr = nullptr;
            o.cap = 0u;
            o.len = 0u;
        }
        StagingBuf& operator=(StagingBuf&& o) noexcept {
            if (this != &o) {
                reset();
                ptr = o.ptr;
                cap = o.cap;
                len = o.len;
                o.ptr = nullptr;
                o.cap = 0u;
                o.len = 0u;
            }
            return *this;
        }

        uint8_t* data() noexcept { return ptr; }
        const uint8_t* data() const noexcept { return ptr; }
        size_t size() const noexcept { return len; }
        size_t capacity() const noexcept { return cap; }
        void clear() noexcept { len = 0u; }
        void reset() noexcept {
            if (ptr) {
                cudaFreeHost(ptr);
                ptr = nullptr;
            }
            cap = 0u;
            len = 0u;
        }
        void swap(StagingBuf& o) noexcept {
            std::swap(ptr, o.ptr);
            std::swap(cap, o.cap);
            std::swap(len, o.len);
        }
        bool allocate_exact(size_t new_cap, size_t new_len) noexcept {
            reset();
            if (new_cap == 0u) return true;
            void* raw = nullptr;
            if (cudaHostAlloc(&raw, new_cap, cudaHostAllocDefault) != cudaSuccess || !raw) {
                return false;
            }
            uint8_t* nb = static_cast<uint8_t*>(raw);
            /* Prefault physical pages once at 4 KiB stride so async D2H DMA never hits soft page faults. */
            for (size_t off = 0u; off < new_cap; off += 4096u) {
                nb[off] = 0u;
            }
            nb[new_cap - 1u] = 0u;
            ptr = nb;
            cap = new_cap;
            len = new_len;
            return true;
        }
    };

    using PreWritePrepareFn = bool (*)(const void* eng, uint8_t* main_data, size_t main_len,
                                       uint32_t kv_rows, size_t kv_off, size_t kv_bytes,
                                       size_t st_off, size_t st_bytes, bool is_bekd);

    struct FlushJob {
        /* Main KV prefix entry */
        uint64_t pfx_key = 0;
        uint64_t save_parent = 0;
        uint32_t seq = 0;
        uint64_t model_tag = 0;
        uint64_t tok_lo = 0;
        uint64_t tok_hi = 0;
        size_t   main_bytes = 0;
        StagingBuf main_buf;

        /* Optional secondary explicit cache key alias written after D2H sync */
        bool     has_explicit_alias = false;
        uint64_t explicit_alias_key = 0;

        /* Async `d2h_stream` event sync + worker-thread NaN/Inf quarantine & BEKD state checksum */
        bool              needs_d2h_sync = false;
        bool              is_bekd = false;
        const void*       validate_eng = nullptr;
        PreWritePrepareFn prepare_fn = nullptr;
        uint32_t          kv_rows = 0;
        size_t            kv_off = 0;
        size_t            kv_bytes = 0;
        size_t            st_off = 0;
        size_t            st_bytes = 0;

        /* Optional 4K / 256-token aligned checkpoint sliced zero-copy via scatter-gather iov */
        bool     has_ckpt = false;
        uint32_t ckpt_n = 0;
        uint64_t ckpt_key = 0;
        uint64_t ckpt_parent = 0;
        uint64_t ckpt_lo = 0;
        uint64_t ckpt_hi = 0;
        size_t   ckpt_pay = 0;
        uint64_t ckpt_need_2x = 0;
        uint32_t slice_blocks = 0;
        size_t   slice_data_stride = 0;
        size_t   slice_scale_stride = 0;

        /* Optional companion DFlash2 circular-ring KV entry */
        bool     has_df2 = false;
        uint64_t df2_key = 0;
        uint64_t df2_parent = 0;
        uint64_t df2_model = 0;
        size_t   df2_bytes = 0;
        uint64_t df2_both_bytes = 0;
        StagingBuf df2_buf;
    };

    BeAsyncSsdFlusher() = default;
    ~BeAsyncSsdFlusher() { stop_and_drain(); }
    BeAsyncSsdFlusher(const BeAsyncSsdFlusher&) = delete;
    BeAsyncSsdFlusher& operator=(const BeAsyncSsdFlusher&) = delete;

    using TestIoHook = void (*)(void* ctx);

    void set_test_io_hook(TestIoHook fn, void* ctx) {
        drain();
        std::lock_guard<std::mutex> lk(mu_);
        test_io_hook_ = fn;
        test_io_ctx_  = ctx;
    }

    uint64_t jobs_submitted() const {
        std::lock_guard<std::mutex> lk(mu_);
        return jobs_submitted_;
    }

    uint64_t jobs_completed() const {
        std::lock_guard<std::mutex> lk(mu_);
        return jobs_completed_;
    }

    size_t staging_main_capacity() const { return fg_main_buf_.capacity(); }
    size_t staging_df2_capacity() const  { return fg_df2_buf_.capacity(); }

    static bool async_flush_enabled() {
        const char* v = std::getenv("BE_SSD_ASYNC_FLUSH");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "no") != 0;
    }

    static void drain_cb(void* ctx) {
        if (ctx) static_cast<BeAsyncSsdFlusher*>(ctx)->drain();
    }

    void attach(be_ssd_cache_t* cache) {
        stop_and_drain();
        if (!cache) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cache_ = cache;
            const uint64_t b = cache->budget_bytes;
            retain_main_cap_ = static_cast<size_t>(std::min<uint64_t>(1024ULL << 20, std::max<uint64_t>(64ULL << 20, b)));
            retain_df2_cap_  = static_cast<size_t>(std::min<uint64_t>(128ULL << 20, std::max<uint64_t>(16ULL << 20, b / 4ULL)));
            be_ssd_cache_get_stats_nodrain(cache_, &last_stats_);
            cache_->pre_read_drain = &BeAsyncSsdFlusher::drain_cb;
            cache_->pre_read_ctx   = this;
#if defined(__CUDACC__)
            init_d2h_async_locked();
#endif
        }
        if (async_flush_enabled()) {
            ensure_worker_started();
        }
    }

    void ensure_worker_started() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!started_ && cache_) {
            stop_ = false;
            worker_ = std::thread(&BeAsyncSsdFlusher::worker_loop, this);
            started_ = true;
        }
    }

    void drain() {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return !has_pending_ && !busy_; });
        }
#if defined(__CUDACC__)
        sync_d2h_done_event();
#endif
    }

#if defined(__CUDACC__)
    bool has_d2h_stream() const noexcept { return d2h_ready_; }
    cudaStream_t d2h_stream() const noexcept { return d2h_stream_; }

    bool begin_async_d2h(cudaStream_t compute_stream) noexcept {
        if (!d2h_ready_) return false;
        if (cudaEventRecord(compute_ready_ev_, compute_stream) != cudaSuccess) return false;
        if (cudaStreamWaitEvent(d2h_stream_, compute_ready_ev_, 0) != cudaSuccess) return false;
        return true;
    }

    bool fence_compute_after_state_d2h(cudaStream_t compute_stream) noexcept {
        if (!d2h_ready_) return false;
        if (cudaEventRecord(state_d2h_ev_, d2h_stream_) != cudaSuccess) return false;
        if (cudaStreamWaitEvent(compute_stream, state_d2h_ev_, 0) != cudaSuccess) return false;
        return true;
    }

    bool record_d2h_done() noexcept {
        if (!d2h_ready_) return false;
        if (cudaEventRecord(d2h_done_ev_, d2h_stream_) != cudaSuccess) return false;
        d2h_in_flight_.store(true, std::memory_order_release);
        return true;
    }

    bool sync_d2h_done_event() noexcept {
        if (!d2h_ready_) return true;
        if (d2h_in_flight_.exchange(false, std::memory_order_acq_rel)) {
            return cudaEventSynchronize(d2h_done_ev_) == cudaSuccess;
        }
        return true;
    }
#endif

    void stop_and_drain() {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (started_) {
                stop_ = true;
                cv_work_.notify_all();
                to_join = std::move(worker_);
                started_ = false;
            }
        }
        if (to_join.joinable()) {
            to_join.join();
        }
#if defined(__CUDACC__)
        (void)sync_d2h_done_event();
#endif
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (cache_ && cache_->pre_read_ctx == this) {
                cache_->pre_read_drain = nullptr;
                cache_->pre_read_ctx   = nullptr;
            }
            stop_ = false;
            has_pending_ = false;
            busy_ = false;
            job_.main_buf.reset();
            job_.df2_buf.reset();
            std::vector<be_ssd_iov_t>().swap(worker_iovs_);
            cache_ = nullptr;
        }
        fg_main_buf_.reset();
        fg_df2_buf_.reset();
#if defined(__CUDACC__)
        destroy_d2h_async();
#endif
    }

    uint8_t* acquire_main_staging(size_t need_bytes) {
        drain();
        return prepare_buf(fg_main_buf_, job_.main_buf, need_bytes, retain_main_cap_);
    }

    uint8_t* acquire_df2_staging(size_t need_bytes) {
        drain();
        return prepare_buf(fg_df2_buf_, job_.df2_buf, need_bytes, retain_df2_cap_);
    }

    void refresh_stats_after_fg_op() {
        std::lock_guard<std::mutex> lk(mu_);
        if (cache_ && !has_pending_ && !busy_) {
            be_ssd_cache_get_stats_nodrain(cache_, &last_stats_);
        }
    }

    void get_stats_snapshot(be_ssd_cache_stats_t* out) const {
        if (!out) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (cache_ && !has_pending_ && !busy_) {
            be_ssd_cache_get_stats_nodrain(cache_, out);
        } else {
            *out = last_stats_;
        }
    }

    void submit_async(FlushJob& meta) {
        drain();
        ensure_worker_started();
        meta.main_buf.swap(fg_main_buf_);
        if (meta.has_df2) {
            meta.df2_buf.swap(fg_df2_buf_);
        } else {
            meta.df2_buf.clear();
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!cache_ || !started_) {
                fg_main_buf_.swap(meta.main_buf);
                if (meta.has_df2) fg_df2_buf_.swap(meta.df2_buf);
                return;
            }
            be_ssd_cache_get_stats_nodrain(cache_, &last_stats_);
            job_ = std::move(meta);
            has_pending_ = true;
            ++jobs_submitted_;
        }
        cv_work_.notify_one();
    }

    void execute_sync(FlushJob& meta) {
        drain();
        if (!cache_) return;
        meta.main_buf.swap(fg_main_buf_);
        if (meta.has_df2) {
            meta.df2_buf.swap(fg_df2_buf_);
        } else {
            meta.df2_buf.clear();
        }
        execute_job(meta);
        if (meta.main_buf.capacity() <= retain_main_cap_) {
            fg_main_buf_.swap(meta.main_buf);
        }
        if (meta.has_df2 && meta.df2_buf.capacity() <= retain_df2_cap_) {
            fg_df2_buf_.swap(meta.df2_buf);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            be_ssd_cache_get_stats_nodrain(cache_, &last_stats_);
            ++jobs_submitted_;
            ++jobs_completed_;
        }
    }

private:
    static uint8_t* prepare_buf(StagingBuf& fg, StagingBuf& recycled,
                                size_t need_bytes, size_t retain_cap) {
        if (recycled.capacity() > fg.capacity()) {
            fg.swap(recycled);
        }
        if (recycled.capacity() > 0u) {
            recycled.reset();
        }
        if (need_bytes == 0u) {
            fg.clear();
            return nullptr;
        }
        if (need_bytes > fg.capacity()) {
            /* Free old smaller allocation first to prevent 2x peak RAM spike during growth */
            size_t alloc_cap = need_bytes;
            if (need_bytes >= (4ULL << 20) && need_bytes < retain_cap) {
                const size_t rounded = (need_bytes + (4ULL << 20) - 1u) & ~((4ULL << 20) - 1u);
                alloc_cap = std::min(rounded, retain_cap);
            }
            if (!fg.allocate_exact(alloc_cap, need_bytes)) return nullptr;
        } else if ((fg.capacity() > retain_cap && need_bytes * 2u <= fg.capacity()) ||
                   (fg.capacity() > (32ULL << 20) && need_bytes * 4u <= fg.capacity())) {
            /* Shrink cleanly after an unusually large turn so spike RAM is never pinned */
            if (!fg.allocate_exact(need_bytes, need_bytes)) return nullptr;
        } else {
            /* Fast path: 0 heap allocations and 0 CPU zero-fill bytes */
            fg.len = need_bytes;
        }
        return fg.data();
    }

    void execute_job(FlushJob& job) {
        if (!cache_ || job.main_bytes == 0u || job.main_buf.size() < job.main_bytes) return;
#if defined(__CUDACC__)
        if (job.needs_d2h_sync) {
            if (!sync_d2h_done_event()) return;
            job.needs_d2h_sync = false;
        }
#endif
        /* Run pre-save NaN/Inf quarantine + BEKD state-tail 128-bit digest on worker thread after D2H arrives! */
        if (job.prepare_fn) {
            if (!job.prepare_fn(job.validate_eng, job.main_buf.data(), job.main_bytes,
                                job.kv_rows, job.kv_off, job.kv_bytes,
                                job.st_off, job.st_bytes, job.is_bekd)) {
                return;
            }
        }
        if (test_io_hook_) test_io_hook_(test_io_ctx_);

        const bool saved = be_ssd_cache_put_tagged(
            cache_, job.pfx_key, job.save_parent, job.seq,
            job.model_tag, job.tok_lo, job.tok_hi,
            job.main_buf.data(), job.main_bytes, 0u) == 0;

        if (saved && job.has_explicit_alias && job.explicit_alias_key != job.pfx_key) {
            (void)be_ssd_cache_put_tagged(
                cache_, job.explicit_alias_key, job.save_parent, job.seq,
                job.model_tag, job.tok_lo, job.tok_hi,
                job.main_buf.data(), job.main_bytes, 0u);
        }

        if (job.has_ckpt && job.ckpt_n > 0u && job.ckpt_n < job.seq && job.ckpt_pay > 0u &&
            cache_->budget_bytes >= job.ckpt_need_2x &&
            be_ssd_find_by_key(cache_, job.ckpt_key) == BE_SSD_NONE) {
            worker_iovs_.clear();
            worker_iovs_.reserve(static_cast<size_t>(job.slice_blocks) * 4u);
            const uint8_t* src = job.main_buf.data();
            size_t src_off = 0u;
            size_t dst_tot = 0u;
            bool ok = (job.slice_blocks > 0u);
            for (uint32_t blk = 0u; ok && blk < job.slice_blocks; ++blk) {
                auto push_part = [&](size_t stride) {
                    if (!stride) return;
                    const size_t src_len = static_cast<size_t>(job.seq) * stride;
                    const size_t dst_len = static_cast<size_t>(job.ckpt_n) * stride;
                    if (src_off + src_len > job.main_bytes) { ok = false; return; }
                    be_ssd_iov_t iv{};
                    iv.ptr = const_cast<uint8_t*>(src + src_off);
                    iv.len = dst_len;
                    worker_iovs_.push_back(iv);
                    src_off += src_len;
                    dst_tot += dst_len;
                };
                push_part(job.slice_data_stride);
                push_part(job.slice_data_stride);
                push_part(job.slice_scale_stride);
                push_part(job.slice_scale_stride);
            }
            if (ok && dst_tot == job.ckpt_pay && !worker_iovs_.empty()) {
                (void)be_ssd_cache_put_iov(
                    cache_, job.ckpt_key, job.ckpt_parent, job.ckpt_n,
                    job.model_tag, job.ckpt_lo, job.ckpt_hi,
                    worker_iovs_.data(), worker_iovs_.size(), 0u);
            }
        }

        if (saved && job.has_df2 && job.df2_bytes > 0u &&
            job.df2_buf.size() >= job.df2_bytes &&
            job.df2_both_bytes <= cache_->low_watermark_bytes &&
            be_ssd_check_bf16_finite_bytes(job.df2_buf.data(), job.df2_bytes)) {
            (void)be_ssd_cache_put_tagged(
                cache_, job.df2_key, job.df2_parent, job.seq,
                job.df2_model, job.tok_lo, job.tok_hi,
                job.df2_buf.data(), job.df2_bytes, 0u);
        }
    }

    static bool be_ssd_check_bf16_finite_bytes(const uint8_t* ptr, size_t nbytes) noexcept {
        if (!ptr) return nbytes == 0u;
        const uint16_t* p = reinterpret_cast<const uint16_t*>(ptr);
        const size_t n16 = nbytes / sizeof(uint16_t);
        for (size_t i = 0u; i < n16; ++i) {
            if ((p[i] & 0x7F80u) == 0x7F80u) return false;
        }
        return true;
    }

    void worker_loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || has_pending_; });
                if (stop_ && !has_pending_) break;
                has_pending_ = false;
                busy_ = true;
            }

            execute_job(job_);

            if (job_.main_buf.capacity() > retain_main_cap_) {
                job_.main_buf.reset();
            }
            if (job_.df2_buf.capacity() > retain_df2_cap_) {
                job_.df2_buf.reset();
            }

            be_ssd_cache_stats_t snap{};
            if (cache_) be_ssd_cache_get_stats_nodrain(cache_, &snap);

            {
                std::lock_guard<std::mutex> lk(mu_);
                last_stats_ = snap;
                ++jobs_completed_;
                busy_ = false;
            }
            cv_done_.notify_all();
        }
    }

    be_ssd_cache_t* cache_ = nullptr;
    size_t retain_main_cap_ = 512ULL << 20;
    size_t retain_df2_cap_  = 64ULL << 20;
    StagingBuf fg_main_buf_;
    StagingBuf fg_df2_buf_;
    std::vector<be_ssd_iov_t> worker_iovs_;

    mutable std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::thread worker_;
    bool started_ = false;
    bool stop_ = false;
    bool has_pending_ = false;
    bool busy_ = false;
    FlushJob job_{};
    be_ssd_cache_stats_t last_stats_{};
    uint64_t jobs_submitted_ = 0;
    uint64_t jobs_completed_ = 0;
    TestIoHook test_io_hook_ = nullptr;
    void* test_io_ctx_ = nullptr;

#if defined(__CUDACC__)
    void init_d2h_async_locked() noexcept {
        if (d2h_ready_) return;
        if (cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking) != cudaSuccess) {
            d2h_stream_ = nullptr;
            return;
        }
        if (cudaEventCreateWithFlags(&compute_ready_ev_, cudaEventDisableTiming) != cudaSuccess) {
            cudaStreamDestroy(d2h_stream_);
            d2h_stream_ = nullptr;
            return;
        }
        if (cudaEventCreateWithFlags(&state_d2h_ev_, cudaEventDisableTiming) != cudaSuccess) {
            cudaEventDestroy(compute_ready_ev_);
            cudaStreamDestroy(d2h_stream_);
            compute_ready_ev_ = nullptr;
            d2h_stream_ = nullptr;
            return;
        }
        if (cudaEventCreateWithFlags(&d2h_done_ev_, cudaEventDisableTiming) != cudaSuccess) {
            cudaEventDestroy(state_d2h_ev_);
            cudaEventDestroy(compute_ready_ev_);
            cudaStreamDestroy(d2h_stream_);
            state_d2h_ev_ = nullptr;
            compute_ready_ev_ = nullptr;
            d2h_stream_ = nullptr;
            return;
        }
        d2h_in_flight_.store(false, std::memory_order_relaxed);
        d2h_ready_ = true;
    }

    void destroy_d2h_async() noexcept {
        if (!d2h_ready_) return;
        (void)sync_d2h_done_event();
        if (d2h_done_ev_)      { cudaEventDestroy(d2h_done_ev_);      d2h_done_ev_      = nullptr; }
        if (state_d2h_ev_)     { cudaEventDestroy(state_d2h_ev_);     state_d2h_ev_     = nullptr; }
        if (compute_ready_ev_) { cudaEventDestroy(compute_ready_ev_); compute_ready_ev_ = nullptr; }
        if (d2h_stream_)       { cudaStreamDestroy(d2h_stream_);      d2h_stream_       = nullptr; }
        d2h_ready_ = false;
    }

    cudaStream_t d2h_stream_ = nullptr;
    cudaEvent_t  compute_ready_ev_ = nullptr;
    cudaEvent_t  state_d2h_ev_ = nullptr;
    cudaEvent_t  d2h_done_ev_ = nullptr;
    std::atomic<bool> d2h_in_flight_{false};
    bool d2h_ready_ = false;
#endif
};

/* ============================================================================
 * Wave 26D: Zero-Spill Multi-CTA 8-Bit MSB Radix Exact GPU Sampler (`0-ULP`
 *           Host == Device, ~0.14 ms vs 55.5 ms = ~390x!) + Per-Slot Graph
 *           Decode + Fused QKVA FP8 Prefill
 * ============================================================================ */
static inline bool w26d_fast_samp_enabled() {
    static const bool en = []() {
        const char* v = std::getenv("BE_W26D_FAST_SAMP");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return en;
}

static inline bool w26d_samp_graph_enabled() {
    static const bool en = []() {
        const char* v = std::getenv("BE_W26D_SAMP_GRAPH");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return en;
}

static inline bool w26d_fused_qkva_pf_enabled() {
    static const bool en = []() {
        const char* v = std::getenv("BE_W26D_FUSED_QKVA_PF");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return en;
}

#if defined(__CUDACC__)
/* ============================================================================
 * Multi-CTA 8-Bit MSB Radix Exact GPU Sampler (~0.14 ms vs 55.5 ms = 390x!)
 * Zero float atomics, 0 spills, strict single-exit PDL, 0-ULP identical to
 * SparkGpuSampler & spark_sample_logits_host!
 * ============================================================================ */
struct W26dFastSampHdr {
    float    max_raw;
    double   log_z_raw;
    int32_t  best_id;
    int32_t  fallback_id;
    uint32_t done_greedy;
    double   min_w_floor;
    uint32_t has_k_cut;
    uint32_t k_prefix;
    uint32_t k_rem;
    uint32_t k_need_tie;
    uint32_t k_tie_prefix;
    uint32_t has_p_cut;
    uint32_t p_prefix;
    double   p_rem_mass;
    uint32_t p_need_tie;
    uint32_t p_tie_rem;
    uint32_t p_tie_prefix;
};

static __device__ __forceinline__ float w26d_ord_u32_to_float(uint32_t ord) noexcept {
    const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : (~ord);
    return bloodengine::spark::sampling::samp_u32_to_f32(u);
}

__global__ __launch_bounds__(256, 2) void k_w26d_samp_header(
    const float* __restrict__ d_work_logits,
    const float* __restrict__ d_unmasked_max_val,
    const int32_t* __restrict__ d_unmasked_max_id,
    uint32_t copy_ctas,
    const float* __restrict__ d_part_max,
    const double* __restrict__ d_part_sum,
    const float* __restrict__ d_part_top_val,
    const int32_t* __restrict__ d_part_top_id,
    uint32_t part_ctas,
    bloodengine::spark::sampling::SparkGpuSampleParams p,
    W26dFastSampHdr* __restrict__ hdr,
    bloodengine::spark::sampling::SparkGpuSampleResult* __restrict__ d_out)
{
    using namespace bloodengine::spark::sampling;
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cta_cursor[kSparkSampMaxPartCtas];
    const uint32_t tid = threadIdx.x;
    if (tid < kSparkSampMaxPartCtas) s_cta_cursor[tid] = 0u;
    __syncthreads();

    if (tid == 0u) {
        const float neg_inf = samp_neg_inf_f32();
        float   fb_v = neg_inf;
        int32_t fb_i = 0;
        for (uint32_t c = 0u; c < copy_ctas; ++c) {
            if (samp_better_pair(d_unmasked_max_val[c], d_unmasked_max_id[c], fb_v, (c == 0u) ? -1 : fb_i)) {
                fb_v = d_unmasked_max_val[c];
                fb_i = d_unmasked_max_id[c];
            }
        }
        if (fb_i < 0) fb_i = 0;

        float   gm = neg_inf;
        double  gd = 0.0;
        int32_t gi = -1;
        for (uint32_t c = 0u; c < part_ctas; ++c) {
            const float   cm = d_part_max[c];
            const double  cd = d_part_sum[c];
            const int32_t ci = d_part_top_id[c * kSparkSampMaxTopLogprobs + 0u];
            if (ci >= 0) {
                if (gi < 0) {
                    gm = cm; gd = cd; gi = ci;
                } else {
                    if (samp_better_pair(cm, ci, gm, gi)) gi = ci;
                    if (cm > gm) {
                        gd = gd * exp(static_cast<double>(gm) - static_cast<double>(cm)) + cd;
                        gm = cm;
                    } else {
                        gd += cd * exp(static_cast<double>(cm) - static_cast<double>(gm));
                    }
                }
            }
        }
        const double log_z = (gi >= 0 && gd > 0.0) ? log(gd) : 0.0;

        const uint32_t want_top = (p.want_logprobs != 0u || p.top_logprobs > 0u)
                                  ? ((p.top_logprobs <= kSparkSampMaxTopLogprobs) ? p.top_logprobs : kSparkSampMaxTopLogprobs)
                                  : 0u;
        uint32_t got_top = 0u;
        if (gi >= 0) {
            for (uint32_t r = 0u; r < want_top; ++r) {
                float   best_rv = neg_inf;
                int32_t best_ri = -1;
                uint32_t win_c  = 0u;
                for (uint32_t c = 0u; c < part_ctas; ++c) {
                    const uint32_t cur = s_cta_cursor[c];
                    if (cur < kSparkSampMaxTopLogprobs) {
                        const float   cv = d_part_top_val[c * kSparkSampMaxTopLogprobs + cur];
                        const int32_t ci = d_part_top_id[c * kSparkSampMaxTopLogprobs + cur];
                        if (ci >= 0 && samp_better_pair(cv, ci, best_rv, best_ri)) {
                            best_rv = cv; best_ri = ci; win_c = c;
                        }
                    }
                }
                if (best_ri >= 0) {
                    s_cta_cursor[win_c] += 1u;
                    const double lp = (static_cast<double>(best_rv) - static_cast<double>(gm)) - log_z;
                    d_out->top_logprobs[got_top].token_id = best_ri;
                    d_out->top_logprobs[got_top].logprob  = (lp > static_cast<double>(kSparkNonFiniteLogprob))
                                                            ? static_cast<float>(lp) : kSparkNonFiniteLogprob;
                    ++got_top;
                }
            }
        }
        d_out->top_count = got_top;
        for (uint32_t r = got_top; r < kSparkSampMaxTopLogprobs; ++r) {
            d_out->top_logprobs[r].token_id = -1;
            d_out->top_logprobs[r].logprob  = kSparkNonFiniteLogprob;
        }

        hdr->max_raw      = gm;
        hdr->log_z_raw    = log_z;
        hdr->best_id      = gi;
        hdr->fallback_id  = fb_i;
        hdr->has_k_cut    = 0u;
        hdr->k_prefix     = 0u;
        hdr->k_rem        = 0u;
        hdr->k_need_tie   = 0u;
        hdr->k_tie_prefix = p.vocab_size;
        hdr->has_p_cut    = 0u;
        hdr->p_prefix     = 0u;
        hdr->p_rem_mass   = 0.0;
        hdr->p_need_tie   = 0u;
        hdr->p_tie_rem    = 0u;
        hdr->p_tie_prefix = p.vocab_size;

        double w_floor = (p.min_p > 0.0f) ? static_cast<double>(p.min_p) : 0.0;
        if (w_floor > 1.0) w_floor = 1.0;
        hdr->min_w_floor = w_floor;

        const bool is_greedy = (gi < 0) || (p.temperature <= 0.0f) || (p.top_k == 1u) || (p.vocab_size <= 1u);
        hdr->done_greedy = is_greedy ? 1u : 0u;
        if (is_greedy) {
            const int32_t chosen = (gi >= 0) ? gi : fb_i;
            d_out->sampled_token_id     = chosen;
            d_out->surviving_candidates = (gi >= 0) ? 1u : 0u;
            if (gi >= 0 && static_cast<uint32_t>(chosen) < p.vocab_size) {
                const float xv = d_work_logits[chosen];
                if (samp_is_finite_f32(xv)) {
                    const double lp = (static_cast<double>(xv) - static_cast<double>(gm)) - log_z;
                    d_out->sampled_logprob = (lp > static_cast<double>(kSparkNonFiniteLogprob))
                                             ? static_cast<float>(lp) : kSparkNonFiniteLogprob;
                } else {
                    d_out->sampled_logprob = kSparkNonFiniteLogprob;
                }
            } else {
                d_out->sampled_logprob = kSparkNonFiniteLogprob;
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_w26d_samp_z_temp_part(
    const float* __restrict__ d_work_logits,
    const W26dFastSampHdr* __restrict__ hdr,
    double* __restrict__ d_part_z,
    uint32_t V, float temperature)
{
    using namespace bloodengine::spark::sampling;
    BE_PDL_ENTRY();
    __shared__ double s_wz[8];
    if (hdr->done_greedy == 0u) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t warp  = tid >> 5u;
        const uint32_t lane  = tid & 31u;
        const uint32_t gid   = blockIdx.x * 256u + tid;
        const uint32_t gstr  = gridDim.x * 256u;
        const double   max_d = static_cast<double>(hdr->max_raw);
        const double   t_d   = static_cast<double>(temperature);
        double z_loc = 0.0;
        for (uint32_t i = gid; i < V; i += gstr) {
            const float x = __ldg(&d_work_logits[i]);
            if (samp_is_finite_f32(x)) z_loc += exp((static_cast<double>(x) - max_d) / t_d);
        }
        z_loc = samp_warp_sum_f64(z_loc);
        if (lane == 0u) s_wz[warp] = z_loc;
        __syncthreads();
        if (tid == 0u) {
            double zt = 0.0;
            for (uint32_t w = 0u; w < 8u; ++w) zt += s_wz[w];
            d_part_z[blockIdx.x] = zt;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2) void k_w26d_samp_set_floor(
    const double* __restrict__ d_part_z,
    uint32_t num_ctas, float min_p, float top_a,
    W26dFastSampHdr* __restrict__ hdr)
{
    BE_PDL_ENTRY();
    if (threadIdx.x == 0u && hdr->done_greedy == 0u) {
        double z_tot = 0.0;
        for (uint32_t c = 0u; c < num_ctas; ++c) z_tot += d_part_z[c];
        double wf = (min_p > 0.0f) ? static_cast<double>(min_p) : 0.0;
        if (top_a > 0.0f && z_tot > 0.0) {
            double ta = static_cast<double>(top_a) / z_tot;
            if (ta > 1.0) ta = 1.0;
            if (ta > wf) wf = ta;
        }
        if (wf > 1.0) wf = 1.0;
        hdr->min_w_floor = wf;
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_w26d_samp_topk_pass(
    const float* __restrict__ d_work_logits,
    const W26dFastSampHdr* __restrict__ hdr,
    uint32_t* __restrict__ d_bin_cnt,
    uint32_t V, float temperature, uint32_t shift)
{
    using namespace bloodengine::spark::sampling;
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[256];
    const bool active = (hdr->done_greedy == 0u) && (shift == 24u || hdr->has_k_cut != 0u);
    if (active) {
        const uint32_t tid   = threadIdx.x;
        s_cnt[tid] = 0u;
        __syncthreads();

        const uint32_t gid      = blockIdx.x * 256u + tid;
        const uint32_t gstr     = gridDim.x * 256u;
        const double   max_d    = static_cast<double>(hdr->max_raw);
        const double   t_d      = static_cast<double>(temperature);
        const double   wf       = hdr->min_w_floor;
        const uint32_t k_pref   = hdr->k_prefix;
        const uint32_t hi_mask  = (shift == 24u) ? 0u : (~0u << (shift + 8u));

        for (uint32_t i = gid; i < V; i += gstr) {
            const float x = __ldg(&d_work_logits[i]);
            if (samp_is_finite_f32(x)) {
                const uint32_t kk = samp_float_to_ord_u32(x);
                if ((kk & hi_mask) == k_pref) {
                    const double w = exp((static_cast<double>(x) - max_d) / t_d);
                    if (w > 0.0 && w >= wf) {
                        atomicAdd(&s_cnt[(kk >> shift) & 0xFFu], 1u);
                    }
                }
            }
        }
        __syncthreads();
        d_bin_cnt[blockIdx.x * 256u + tid] = s_cnt[tid];
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2) void k_w26d_samp_topk_reduce(
    const uint32_t* __restrict__ d_bin_cnt,
    uint32_t num_ctas, uint32_t V, uint32_t top_k, uint32_t shift,
    W26dFastSampHdr* __restrict__ hdr)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_bin[256];
    const bool active = (hdr->done_greedy == 0u) && (shift == 24u || hdr->has_k_cut != 0u);
    if (active) {
        const uint32_t b = threadIdx.x;
        uint32_t tot = 0u;
        for (uint32_t c = 0u; c < num_ctas; ++c) tot += d_bin_cnt[c * 256u + b];
        s_bin[b] = tot;
        __syncthreads();
        if (b == 0u) {
            if (shift == 24u) {
                uint32_t vc = 0u;
                for (uint32_t i = 0u; i < 256u; ++i) vc += s_bin[i];
                if (top_k > 0u && top_k < vc) {
                    hdr->has_k_cut = 1u;
                    hdr->k_prefix  = 0u;
                    hdr->k_rem     = top_k;
                } else {
                    hdr->has_k_cut = 0u;
                }
            }
            if (hdr->has_k_cut != 0u) {
                const uint32_t need = hdr->k_rem;
                uint32_t acc = 0u;
                int chosen_b = -1;
                uint32_t chosen_acc = 0u;
                for (int i = 255; i >= 0; --i) {
                    const uint32_t c_i = s_bin[i];
                    if (c_i > 0u) {
                        chosen_b   = i;
                        chosen_acc = acc;
                        if (acc + c_i >= need) break;
                    }
                    acc += c_i;
                }
                if (chosen_b >= 0) {
                    hdr->k_prefix |= (static_cast<uint32_t>(chosen_b) << shift);
                    const uint32_t rem_in_bin = (need > chosen_acc) ? (need - chosen_acc) : 1u;
                    hdr->k_rem = rem_in_bin;
                    if (shift == 0u) {
                        if (s_bin[chosen_b] > rem_in_bin) {
                            hdr->k_need_tie   = 1u;
                            hdr->k_tie_prefix = 0u;
                        } else {
                            hdr->k_need_tie   = 0u;
                            hdr->k_tie_prefix = V;
                        }
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_w26d_samp_tie_pass(
    const float* __restrict__ d_work_logits,
    const W26dFastSampHdr* __restrict__ hdr,
    uint32_t* __restrict__ d_bin_cnt,
    uint32_t V, float temperature, uint32_t shift, uint32_t is_p_tie)
{
    using namespace bloodengine::spark::sampling;
    BE_PDL_ENTRY();
    __shared__ uint32_t s_cnt[256];
    const bool active = (hdr->done_greedy == 0u) && ((is_p_tie != 0u) ? (hdr->p_need_tie != 0u) : (hdr->k_need_tie != 0u));
    if (active) {
        const uint32_t tid = threadIdx.x;
        s_cnt[tid] = 0u;
        __syncthreads();

        const uint32_t gid      = blockIdx.x * 256u + tid;
        const uint32_t gstr     = gridDim.x * 256u;
        const double   max_d    = static_cast<double>(hdr->max_raw);
        const double   t_d      = static_cast<double>(temperature);
        const double   wf       = hdr->min_w_floor;
        const uint32_t target_k = (is_p_tie != 0u) ? hdr->p_prefix     : hdr->k_prefix;
        const uint32_t id_pref  = (is_p_tie != 0u) ? hdr->p_tie_prefix : hdr->k_tie_prefix;
        const uint32_t hi_mask  = (shift == 16u) ? (~0u << 24u) : (~0u << (shift + 8u));
        const bool     k_act    = (is_p_tie != 0u) && (hdr->has_k_cut != 0u);
        const uint32_t k_key    = hdr->k_prefix;
        const uint32_t k_tie    = hdr->k_tie_prefix;

        for (uint32_t i = gid; i < V; i += gstr) {
            if ((i & hi_mask) == id_pref) {
                const float x = __ldg(&d_work_logits[i]);
                if (samp_is_finite_f32(x)) {
                    const uint32_t kk = samp_float_to_ord_u32(x);
                    if (kk == target_k && (!k_act || kk > k_key || (kk == k_key && i <= k_tie))) {
                        const double w = exp((static_cast<double>(x) - max_d) / t_d);
                        if (w > 0.0 && w >= wf) {
                            atomicAdd(&s_cnt[(i >> shift) & 0xFFu], 1u);
                        }
                    }
                }
            }
        }
        __syncthreads();
        d_bin_cnt[blockIdx.x * 256u + tid] = s_cnt[tid];
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2) void k_w26d_samp_tie_reduce(
    const uint32_t* __restrict__ d_bin_cnt,
    uint32_t num_ctas, uint32_t shift, uint32_t is_p_tie,
    W26dFastSampHdr* __restrict__ hdr)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_bin[256];
    const bool active = (hdr->done_greedy == 0u) && ((is_p_tie != 0u) ? (hdr->p_need_tie != 0u) : (hdr->k_need_tie != 0u));
    if (active) {
        const uint32_t b = threadIdx.x;
        uint32_t tot = 0u;
        for (uint32_t c = 0u; c < num_ctas; ++c) tot += d_bin_cnt[c * 256u + b];
        s_bin[b] = tot;
        __syncthreads();
        if (b == 0u) {
            const uint32_t need = (is_p_tie != 0u) ? hdr->p_tie_rem : hdr->k_rem;
            uint32_t acc = 0u;
            int chosen_b = -1;
            uint32_t chosen_acc = 0u;
            for (int i = 0; i < 256; ++i) {
                const uint32_t c_i = s_bin[i];
                if (c_i > 0u) {
                    chosen_b   = i;
                    chosen_acc = acc;
                    if (acc + c_i >= need) break;
                }
                acc += c_i;
            }
            if (chosen_b >= 0) {
                const uint32_t rem_in_bin = (need > chosen_acc) ? (need - chosen_acc) : 1u;
                if (is_p_tie != 0u) {
                    hdr->p_tie_prefix |= (static_cast<uint32_t>(chosen_b) << shift);
                    hdr->p_tie_rem     = rem_in_bin;
                } else {
                    hdr->k_tie_prefix |= (static_cast<uint32_t>(chosen_b) << shift);
                    hdr->k_rem         = rem_in_bin;
                }
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_w26d_samp_topp_pass(
    const float* __restrict__ d_work_logits,
    const W26dFastSampHdr* __restrict__ hdr,
    uint32_t* __restrict__ d_bin_cnt,
    double*   __restrict__ d_bin_mass,
    uint32_t V, float temperature, uint32_t shift)
{
    using namespace bloodengine::spark::sampling;
    BE_PDL_ENTRY();
    __shared__ double   s_wmass[8][256];
    __shared__ uint32_t s_cnt[256];
    const bool active = (hdr->done_greedy == 0u) && (shift == 24u || hdr->has_p_cut != 0u);
    if (active) {
        const uint32_t tid  = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) s_wmass[w][tid] = 0.0;
        s_cnt[tid] = 0u;
        __syncthreads();

        const double   max_d   = static_cast<double>(hdr->max_raw);
        const double   t_d     = static_cast<double>(temperature);
        const double   wf      = hdr->min_w_floor;
        const bool     k_act   = (hdr->has_k_cut != 0u);
        const uint32_t k_key   = hdr->k_prefix;
        const uint32_t k_tie   = hdr->k_tie_prefix;
        const uint32_t p_pref  = hdr->p_prefix;
        const uint32_t hi_mask = (shift == 24u) ? 0u : (~0u << (shift + 8u));
        const uint32_t gstr    = gridDim.x * 256u;

        for (uint32_t base = blockIdx.x * 256u; base < V; base += gstr) {
            const uint32_t i = base + tid;
            bool     ok  = false;
            uint32_t bin = 0u;
            double   wv  = 0.0;
            if (i < V) {
                const float x = __ldg(&d_work_logits[i]);
                if (samp_is_finite_f32(x)) {
                    const uint32_t kk = samp_float_to_ord_u32(x);
                    if (((kk & hi_mask) == p_pref) && (!k_act || kk > k_key || (kk == k_key && i <= k_tie))) {
                        const double w = exp((static_cast<double>(x) - max_d) / t_d);
                        if (w > 0.0 && w >= wf) {
                            ok  = true;
                            wv  = w;
                            bin = (kk >> shift) & 0xFFu;
                            atomicAdd(&s_cnt[bin], 1u);
                        }
                    }
                }
            }
            uint32_t rem = __ballot_sync(0xFFFFFFFFu, ok);
            while (rem != 0u) {
                const int leader     = __ffs(static_cast<int>(rem)) - 1;
                const uint32_t b_cur = __shfl_sync(0xFFFFFFFFu, bin, leader);
                const bool mine      = ok && (bin == b_cur);
                const double contrib = samp_warp_sum_f64(mine ? wv : 0.0);
                if (lane == 0u) s_wmass[warp][b_cur] += contrib;
                rem &= ~__ballot_sync(0xFFFFFFFFu, mine);
            }
        }
        __syncthreads();

        double bm = 0.0;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) bm += s_wmass[w][tid];
        d_bin_mass[blockIdx.x * 256u + tid] = bm;
        d_bin_cnt[blockIdx.x * 256u + tid]  = s_cnt[tid];
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2) void k_w26d_samp_topp_reduce(
    const uint32_t* __restrict__ d_bin_cnt,
    const double*   __restrict__ d_bin_mass,
    uint32_t num_ctas, uint32_t V, float temperature, float top_p, uint32_t shift,
    W26dFastSampHdr* __restrict__ hdr)
{
    BE_PDL_ENTRY();
    __shared__ uint32_t s_bc[256];
    __shared__ double   s_bm[256];
    const bool active = (hdr->done_greedy == 0u) && (shift == 24u || hdr->has_p_cut != 0u);
    if (active) {
        const uint32_t b = threadIdx.x;
        uint32_t tc = 0u;
        double   tm = 0.0;
        for (uint32_t c = 0u; c < num_ctas; ++c) {
            tc += d_bin_cnt[c * 256u + b];
            tm += d_bin_mass[c * 256u + b];
        }
        s_bc[b] = tc;
        s_bm[b] = tm;
        __syncthreads();
        if (b == 0u) {
            if (shift == 24u) {
                uint32_t tot_c = 0u;
                double   tot_m = 0.0;
                for (uint32_t i = 0u; i < 256u; ++i) {
                    tot_c += s_bc[i];
                    tot_m += s_bm[i];
                }
                if (top_p < 1.0f && tot_m > 0.0 && tot_c > 1u) {
                    hdr->has_p_cut  = 1u;
                    hdr->p_prefix   = 0u;
                    hdr->p_rem_mass = static_cast<double>(top_p) * tot_m;
                } else {
                    hdr->has_p_cut = 0u;
                }
            }
            if (hdr->has_p_cut != 0u) {
                const double need = hdr->p_rem_mass;
                double acc = 0.0;
                int chosen_b = -1;
                double chosen_acc = 0.0;
                for (int i = 255; i >= 0; --i) {
                    if (s_bc[i] > 0u) {
                        chosen_b   = i;
                        chosen_acc = acc;
                        if (acc + s_bm[i] >= need) break;
                    }
                    acc += s_bm[i];
                }
                if (chosen_b >= 0) {
                    hdr->p_prefix |= (static_cast<uint32_t>(chosen_b) << shift);
                    const double rem_m = (need > chosen_acc) ? (need - chosen_acc) : 0.0;
                    hdr->p_rem_mass = rem_m;
                    if (shift == 0u) {
                        const uint32_t bc = s_bc[chosen_b];
                        if (bc > 1u && rem_m > 0.0 && s_bm[chosen_b] > rem_m) {
                            const float  xk = w26d_ord_u32_to_float(hdr->p_prefix);
                            const double wt = exp((static_cast<double>(xk) - static_cast<double>(hdr->max_raw)) /
                                                  static_cast<double>(temperature));
                            uint32_t need_c = 1u;
                            if (wt > 0.0) {
                                double est = ceil(rem_m / wt);
                                if (est < 1.0) est = 1.0;
                                if (est > static_cast<double>(bc)) est = static_cast<double>(bc);
                                need_c = static_cast<uint32_t>(est);
                                while (need_c > 1u && static_cast<double>(need_c - 1u) * wt >= rem_m) --need_c;
                                while (need_c < bc && static_cast<double>(need_c) * wt < rem_m) ++need_c;
                            }
                            if (need_c < bc) {
                                hdr->p_need_tie   = 1u;
                                hdr->p_tie_rem    = need_c;
                                hdr->p_tie_prefix = 0u;
                            } else {
                                hdr->p_need_tie   = 0u;
                                hdr->p_tie_prefix = V;
                            }
                        } else {
                            hdr->p_need_tie   = 0u;
                            hdr->p_tie_prefix = V;
                        }
                    }
                }
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) void k_w26d_samp_gumbel_part(
    const float* __restrict__ d_work_logits,
    const W26dFastSampHdr* __restrict__ hdr,
    bloodengine::spark::sampling::SparkGpuSampleParams p,
    double*   __restrict__ d_part_g,
    int32_t*  __restrict__ d_part_id,
    uint32_t* __restrict__ d_part_surv)
{
    using namespace bloodengine::spark::sampling;
    BE_PDL_ENTRY();
    __shared__ double   s_wg[8];
    __shared__ int32_t  s_wi[8];
    __shared__ uint32_t s_wc[8];
    if (hdr->done_greedy == 0u) {
        const uint32_t tid   = threadIdx.x;
        const uint32_t warp  = tid >> 5u;
        const uint32_t lane  = tid & 31u;
        const uint32_t gid   = blockIdx.x * 256u + tid;
        const uint32_t gstr  = gridDim.x * 256u;
        const uint32_t V     = p.vocab_size;
        const double   max_d = static_cast<double>(hdr->max_raw);
        const double   t_d   = static_cast<double>(p.temperature);
        const double   wf    = hdr->min_w_floor;
        const bool     k_act = (hdr->has_k_cut != 0u);
        const uint32_t k_key = hdr->k_prefix;
        const uint32_t k_tie = hdr->k_tie_prefix;
        const bool     p_act = (hdr->has_p_cut != 0u);
        const uint32_t p_key = hdr->p_prefix;
        const uint32_t p_tie = hdr->p_tie_prefix;

        double   best_g   = -1.0e300;
        int32_t  best_gi  = -1;
        uint32_t surv_loc = 0u;
        for (uint32_t i = gid; i < V; i += gstr) {
            const float x = __ldg(&d_work_logits[i]);
            if (samp_is_finite_f32(x)) {
                const uint32_t kk = samp_float_to_ord_u32(x);
                const bool ok_k = !k_act || kk > k_key || (kk == k_key && i <= k_tie);
                const bool ok_p = !p_act || kk > p_key || (kk == p_key && i <= p_tie);
                if (ok_k && ok_p) {
                    const double scaled = (static_cast<double>(x) - max_d) / t_d;
                    const double w = exp(scaled);
                    if (w > 0.0 && w >= wf) {
                        surv_loc += 1u;
                        const double  g  = scaled + samp_gumbel_noise(p.rng_seed, p.step_pos, i);
                        const int32_t ii = static_cast<int32_t>(i);
                        if (samp_better_gumbel(g, ii, best_g, best_gi)) {
                            best_g  = g;
                            best_gi = ii;
                        }
                    }
                }
            }
        }

        surv_loc = samp_warp_sum_u32(surv_loc);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int     hi_g = __shfl_xor_sync(0xffffffffu, __double2hiint(best_g), off);
            const int     lo_g = __shfl_xor_sync(0xffffffffu, __double2loint(best_g), off);
            const double  og   = __hiloint2double(hi_g, lo_g);
            const int32_t oi   = __shfl_xor_sync(0xffffffffu, best_gi, off);
            if (samp_better_gumbel(og, oi, best_g, best_gi)) {
                best_g  = og;
                best_gi = oi;
            }
        }
        if (lane == 0u) {
            s_wg[warp] = best_g;
            s_wi[warp] = best_gi;
            s_wc[warp] = surv_loc;
        }
        __syncthreads();
        if (tid == 0u) {
            double   gg = -1.0e300;
            int32_t  gi = -1;
            uint32_t sc = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                sc += s_wc[w];
                if (samp_better_gumbel(s_wg[w], s_wi[w], gg, gi)) {
                    gg = s_wg[w];
                    gi = s_wi[w];
                }
            }
            d_part_g[blockIdx.x]    = gg;
            d_part_id[blockIdx.x]   = gi;
            d_part_surv[blockIdx.x] = sc;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 2) void k_w26d_samp_gumbel_final(
    const float* __restrict__ d_work_logits,
    const W26dFastSampHdr* __restrict__ hdr,
    const double*   __restrict__ d_part_g,
    const int32_t*  __restrict__ d_part_id,
    const uint32_t* __restrict__ d_part_surv,
    uint32_t num_ctas, uint32_t V,
    bloodengine::spark::sampling::SparkGpuSampleResult* __restrict__ d_out)
{
    using namespace bloodengine::spark::sampling;
    BE_PDL_ENTRY();
    if (threadIdx.x == 0u && hdr->done_greedy == 0u) {
        double   gg = -1.0e300;
        int32_t  gi = -1;
        uint32_t sc = 0u;
        for (uint32_t c = 0u; c < num_ctas; ++c) {
            sc += d_part_surv[c];
            if (samp_better_gumbel(d_part_g[c], d_part_id[c], gg, gi)) {
                gg = d_part_g[c];
                gi = d_part_id[c];
            }
        }
        const int32_t chosen = (gi >= 0) ? gi : hdr->best_id;
        d_out->sampled_token_id     = chosen;
        d_out->surviving_candidates = (sc > 0u) ? sc : 1u;
        if (chosen >= 0 && static_cast<uint32_t>(chosen) < V) {
            const float xv = d_work_logits[chosen];
            if (samp_is_finite_f32(xv)) {
                const double lp = (static_cast<double>(xv) - static_cast<double>(hdr->max_raw)) - hdr->log_z_raw;
                d_out->sampled_logprob = (lp > static_cast<double>(kSparkNonFiniteLogprob))
                                         ? static_cast<float>(lp) : kSparkNonFiniteLogprob;
            } else {
                d_out->sampled_logprob = kSparkNonFiniteLogprob;
            }
        } else {
            d_out->sampled_logprob = kSparkNonFiniteLogprob;
        }
    }
    BE_PDL_TAIL();
}

struct SparkFastExactSamplerWorkspace {
    static constexpr uint32_t kMaxCtas = 64u;
    W26dFastSampHdr* d_hdr       = nullptr;
    double*          d_part_z    = nullptr;
    uint32_t*        d_bin_cnt   = nullptr;
    double*          d_bin_mass  = nullptr;
    double*          d_part_g    = nullptr;
    int32_t*         d_part_id   = nullptr;
    uint32_t*        d_part_surv = nullptr;

    SparkFastExactSamplerWorkspace() = default;
    SparkFastExactSamplerWorkspace(const SparkFastExactSamplerWorkspace&) = delete;
    SparkFastExactSamplerWorkspace& operator=(const SparkFastExactSamplerWorkspace&) = delete;
    ~SparkFastExactSamplerWorkspace() { destroy(); }

    void destroy() noexcept {
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_hdr); cf(d_part_z); cf(d_bin_cnt); cf(d_bin_mass);
        cf(d_part_g); cf(d_part_id); cf(d_part_surv);
    }

    bool ensure() noexcept {
        if (d_hdr) return true;
        if (cudaMalloc(&d_hdr,       sizeof(W26dFastSampHdr))      != cudaSuccess ||
            cudaMalloc(&d_part_z,    kMaxCtas * sizeof(double))    != cudaSuccess ||
            cudaMalloc(&d_bin_cnt,   kMaxCtas * 256u * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_bin_mass,  kMaxCtas * 256u * sizeof(double))   != cudaSuccess ||
            cudaMalloc(&d_part_g,    kMaxCtas * sizeof(double))    != cudaSuccess ||
            cudaMalloc(&d_part_id,   kMaxCtas * sizeof(int32_t))   != cudaSuccess ||
            cudaMalloc(&d_part_surv, kMaxCtas * sizeof(uint32_t))  != cudaSuccess) {
            destroy();
            return false;
        }
        return true;
    }

    cudaError_t enqueue_sample(
        bloodengine::spark::sampling::SparkGpuSamplerWorkspace& ws,
        const float*                 d_raw_logits,
        uint32_t                     vocab_size,
        const be_sampling_desc_v2_t* desc,
        const int32_t*               fallback_gen_hist,
        uint32_t                     fallback_gen_len,
        uint64_t                     step_pos,
        cudaStream_t                 stream,
        bloodengine::spark::sampling::SparkGpuSampleResult* out_res,
        bool                         sync_stream = true,
        bool                         enable_pdl  = true)
    {
        using namespace bloodengine::spark::sampling;
        if (!w26d_fast_samp_enabled()) {
            return ws.enqueue_sample(d_raw_logits, vocab_size, desc, fallback_gen_hist, fallback_gen_len,
                                     step_pos, stream, out_res, sync_stream, enable_pdl);
        }
        if (!d_raw_logits || vocab_size == 0u || (sync_stream && !out_res)) return cudaErrorInvalidValue;

        SparkGpuSampleParams p = make_sample_params(vocab_size, desc, step_pos);

        const uint32_t* h_fsm = (desc && desc->fsm_bitmask_ptr != 0ULL && desc->fsm_bitmask_words > 0u)
            ? reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(desc->fsm_bitmask_ptr))
            : nullptr;
        const uint32_t fsm_words = h_fsm ? std::min<uint32_t>(desc->fsm_bitmask_words, (vocab_size + 31u) >> 5u) : 0u;
        p.fsm_bitmask_words = h_fsm ? desc->fsm_bitmask_words : 0u;

        const int32_t* h_hist = (desc && desc->gen_history_ptr != 0ULL && desc->gen_history_len > 0u)
            ? reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(desc->gen_history_ptr))
            : fallback_gen_hist;
        const uint32_t hist_len = (desc && desc->gen_history_ptr != 0ULL && desc->gen_history_len > 0u)
            ? desc->gen_history_len
            : fallback_gen_len;
        const bool need_hist = (h_hist != nullptr && hist_len > 0u) &&
                               ((p.repetition_penalty != 1.0f && p.repetition_penalty > 0.0f) ||
                                p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f);
        p.gen_history_len = need_hist ? hist_len : 0u;

        const be_logit_bias_entry_v2_t* raw_biases =
            (desc && desc->logit_bias_ptr != 0ULL && desc->logit_bias_len > 0u)
            ? reinterpret_cast<const be_logit_bias_entry_v2_t*>(static_cast<uintptr_t>(desc->logit_bias_ptr))
            : nullptr;
        canonicalize_logit_biases(raw_biases, raw_biases ? desc->logit_bias_len : 0u, vocab_size, ws.host_bias_scratch);
        p.logit_bias_len = static_cast<uint32_t>(ws.host_bias_scratch.size());

        if (!ws.ensure(vocab_size, fsm_words, p.gen_history_len, p.logit_bias_len, stream) || !ensure()) {
            return cudaErrorMemoryAllocation;
        }

        if (h_fsm && fsm_words > 0u) {
            cudaError_t e = cudaMemcpyAsync(ws.d_fsm_bitmask, h_fsm, static_cast<size_t>(fsm_words) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return e;
        }
        if (need_hist) {
            cudaError_t e = cudaMemcpyAsync(ws.d_gen_history, h_hist, static_cast<size_t>(p.gen_history_len) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return e;
        }
        if (p.logit_bias_len > 0u) {
            cudaError_t e = cudaMemcpyAsync(ws.d_biases, ws.host_bias_scratch.data(), static_cast<size_t>(p.logit_bias_len) * sizeof(be_logit_bias_entry_v2_t), cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) return e;
        }

        const uint32_t copy_ctas = std::min<uint32_t>(128u, std::max<uint32_t>(1u, (vocab_size + 1023u) >> 10u));
        cudaError_t err = samp_launch_pdl(
            stream, dim3(copy_ctas), dim3(256u), enable_pdl, k_spark_samp_copy_mask,
            d_raw_logits, h_fsm ? ws.d_fsm_bitmask : static_cast<const uint32_t*>(nullptr),
            ws.d_work_logits, ws.d_unmasked_max_val, ws.d_unmasked_max_id, vocab_size, fsm_words);
        if (err != cudaSuccess) return err;

        if (need_hist || p.logit_bias_len > 0u) {
            err = samp_launch_pdl(
                stream, dim3(1u), dim3(256u), enable_pdl, k_spark_samp_penalties_bias,
                ws.d_work_logits, ws.d_gen_counts,
                need_hist ? ws.d_gen_history : static_cast<const int32_t*>(nullptr), p.gen_history_len,
                p.repetition_penalty, p.frequency_penalty, p.presence_penalty,
                (p.logit_bias_len > 0u) ? ws.d_biases : static_cast<const be_logit_bias_entry_v2_t*>(nullptr), p.logit_bias_len,
                h_fsm ? ws.d_fsm_bitmask : static_cast<const uint32_t*>(nullptr), fsm_words, vocab_size);
            if (err != cudaSuccess) return err;
        }

        const uint32_t part_ctas = std::min<uint32_t>(kSparkSampMaxPartCtas, std::max<uint32_t>(1u, (vocab_size + 511u) >> 9u));
        const uint32_t extract_k = std::max<uint32_t>(1u, (p.want_logprobs != 0u || p.top_logprobs > 0u) ? p.top_logprobs : 1u);
        err = samp_launch_pdl(
            stream, dim3(part_ctas), dim3(256u), enable_pdl, k_spark_samp_online_part,
            ws.d_work_logits, ws.d_part_max, ws.d_part_sum, ws.d_part_top_val, ws.d_part_top_id, vocab_size, extract_k);
        if (err != cudaSuccess) return err;

        err = samp_launch_pdl(
            stream, dim3(1u), dim3(256u), enable_pdl, k_w26d_samp_header,
            ws.d_work_logits, ws.d_unmasked_max_val, ws.d_unmasked_max_id, copy_ctas,
            ws.d_part_max, ws.d_part_sum, ws.d_part_top_val, ws.d_part_top_id, part_ctas,
            p, d_hdr, ws.d_result);
        if (err != cudaSuccess) return err;

        const bool stoch_possible = (p.temperature > 0.0f) && (p.top_k != 1u) && (vocab_size > 1u);
        if (stoch_possible) {
            const uint32_t rad_ctas = std::min<uint32_t>(kMaxCtas, std::max<uint32_t>(1u, (vocab_size + 255u) >> 8u));
            if (p.top_a > 0.0f) {
                err = samp_launch_pdl(stream, dim3(rad_ctas), dim3(256u), enable_pdl, k_w26d_samp_z_temp_part,
                                      ws.d_work_logits, d_hdr, d_part_z, vocab_size, p.temperature);
                if (err != cudaSuccess) return err;
                err = samp_launch_pdl(stream, dim3(1u), dim3(256u), enable_pdl, k_w26d_samp_set_floor,
                                      d_part_z, rad_ctas, p.min_p, p.top_a, d_hdr);
                if (err != cudaSuccess) return err;
            }
            if (p.top_k > 0u) {
                static constexpr uint32_t kShifts[4] = { 24u, 16u, 8u, 0u };
                for (uint32_t s : kShifts) {
                    err = samp_launch_pdl(stream, dim3(rad_ctas), dim3(256u), enable_pdl, k_w26d_samp_topk_pass,
                                          ws.d_work_logits, d_hdr, d_bin_cnt, vocab_size, p.temperature, s);
                    if (err != cudaSuccess) return err;
                    err = samp_launch_pdl(stream, dim3(1u), dim3(256u), enable_pdl, k_w26d_samp_topk_reduce,
                                          d_bin_cnt, rad_ctas, vocab_size, p.top_k, s, d_hdr);
                    if (err != cudaSuccess) return err;
                }
                static constexpr uint32_t kTieShifts[3] = { 16u, 8u, 0u };
                for (uint32_t s : kTieShifts) {
                    err = samp_launch_pdl(stream, dim3(rad_ctas), dim3(256u), enable_pdl, k_w26d_samp_tie_pass,
                                          ws.d_work_logits, d_hdr, d_bin_cnt, vocab_size, p.temperature, s, 0u);
                    if (err != cudaSuccess) return err;
                    err = samp_launch_pdl(stream, dim3(1u), dim3(256u), enable_pdl, k_w26d_samp_tie_reduce,
                                          d_bin_cnt, rad_ctas, s, 0u, d_hdr);
                    if (err != cudaSuccess) return err;
                }
            }
            if (p.top_p < 1.0f) {
                static constexpr uint32_t kShifts[4] = { 24u, 16u, 8u, 0u };
                for (uint32_t s : kShifts) {
                    err = samp_launch_pdl(stream, dim3(rad_ctas), dim3(256u), enable_pdl, k_w26d_samp_topp_pass,
                                          ws.d_work_logits, d_hdr, d_bin_cnt, d_bin_mass, vocab_size, p.temperature, s);
                    if (err != cudaSuccess) return err;
                    err = samp_launch_pdl(stream, dim3(1u), dim3(256u), enable_pdl, k_w26d_samp_topp_reduce,
                                          d_bin_cnt, d_bin_mass, rad_ctas, vocab_size, p.temperature, p.top_p, s, d_hdr);
                    if (err != cudaSuccess) return err;
                }
                static constexpr uint32_t kTieShifts[3] = { 16u, 8u, 0u };
                for (uint32_t s : kTieShifts) {
                    err = samp_launch_pdl(stream, dim3(rad_ctas), dim3(256u), enable_pdl, k_w26d_samp_tie_pass,
                                          ws.d_work_logits, d_hdr, d_bin_cnt, vocab_size, p.temperature, s, 1u);
                    if (err != cudaSuccess) return err;
                    err = samp_launch_pdl(stream, dim3(1u), dim3(256u), enable_pdl, k_w26d_samp_tie_reduce,
                                          d_bin_cnt, rad_ctas, s, 1u, d_hdr);
                    if (err != cudaSuccess) return err;
                }
            }
            err = samp_launch_pdl(stream, dim3(rad_ctas), dim3(256u), enable_pdl, k_w26d_samp_gumbel_part,
                                  ws.d_work_logits, d_hdr, p, d_part_g, d_part_id, d_part_surv);
            if (err != cudaSuccess) return err;
            err = samp_launch_pdl(stream, dim3(1u), dim3(256u), enable_pdl, k_w26d_samp_gumbel_final,
                                  ws.d_work_logits, d_hdr, d_part_g, d_part_id, d_part_surv, rad_ctas, vocab_size, ws.d_result);
            if (err != cudaSuccess) return err;
        }

        if (sync_stream) {
            err = cudaMemcpyAsync(ws.h_result_pin, ws.d_result, sizeof(SparkGpuSampleResult), cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
            err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) return err;
            *out_res = *ws.h_result_pin;
        } else if (out_res != nullptr) {
            err = cudaMemcpyAsync(out_res, ws.d_result, sizeof(SparkGpuSampleResult), cudaMemcpyDeviceToHost, stream);
            if (err != cudaSuccess) return err;
        }
        return cudaSuccess;
    }
};
#endif

struct be_engine {
    be_engine_opts_t opts{};
    be_engine_info_t info{};
    cudaStream_t stream{};
    be_roce_comm_t* roce = nullptr;
#ifdef BE_HAS_CUBLASLT
    struct LtAlgoKey {
        uint32_t M_pad, nc, N, K;
        bool operator==(const LtAlgoKey& o) const {
            return M_pad == o.M_pad && nc == o.nc && N == o.N && K == o.K;
        }
    };
    struct LtAlgoKeyHash {
        size_t operator()(const LtAlgoKey& k) const {
            size_t h = std::hash<uint32_t>{}(k.M_pad);
            h ^= std::hash<uint32_t>{}(k.nc) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<uint32_t>{}(k.N)  + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<uint32_t>{}(k.K)  + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    cublasLtHandle_t lt_handle{};
    void* d_lt_ws = nullptr;
    std::unordered_map<LtAlgoKey, cublasLtMatmulAlgo_t, LtAlgoKeyHash> lt_algo_cache;
    std::unordered_map<LtAlgoKey, bool, LtAlgoKeyHash> lt_algo_ok;
    bloodengine::spark::prefill::SparkFp8PrefillEngine fp8_pf;
#endif
#ifdef BE_HAS_BLACKWELL
    be_bw_ctx_t* bw_ctx = nullptr;
    be_bw_device_caps_t bw_caps{};
#endif

    std::vector<int32_t> eos_ids;
    bool is_eos(int32_t token, int32_t eos_id) const {
        if (eos_id != BE_EOS_FROM_CONFIG) return eos_id >= 0 && token == eos_id;
        return std::find(eos_ids.begin(), eos_ids.end(), token) != eos_ids.end();
    }

    /* Architectural flags */
    bool is_bert = false;
    bool embed_rmsnorm = false;
    bool rmsnorm_unit_offset = false;
    bool has_sandwich_norm = false;
    bool post_norm_only = false;
    bool has_attn_gate = false;
    bool has_qk_norm = false;
    bool moe_norm_topk = true;
    MoeGroups moe_groups;
    float embed_scale = 1.0f;
    float rms_eps = 1e-5f;
    float post_norm_eps = 1e-5f;
    float attn_scale_mult = 1.0f;
    float direct_attn_scale = 0.0f;
    float residual_mult = 1.0f;
    float attn_softcap = 0.0f;
    float final_softcap = 0.0f;
    float output_mult = 1.0f;
    bool can_graph_decode = true;
    uint32_t mlp_act = 0; /* 0=SwiGLU, 1=GeGLU, 2=ClampedSwiGLU */
    uint32_t rope_dim = 0;
    uint32_t q_heads_loc = 0, kv_heads_loc = 0, inter_loc = 0;
    uint32_t mla_q_lora = 0, mla_kv_lora = 0, mla_nope_dim = 0, mla_pe_dim = 0, mla_v_dim = 0;
    float routed_scaling_factor = 1.0f;
    uint32_t num_loops = 1;
    bool skip_loop_final_norm = false;
    BeIqGrids* d_iq_grids = nullptr;

    /* Embeddings & head */
    BeMatrix embed_tokens, lm_head;
    bool tie_embeddings = false;
    bool lm_head_sharded_b16 = false;
    float* d_final_norm = nullptr;

    /* Causal layers */
    std::vector<CausalLayer> layers;

    /* BERT encoder */
    uint32_t bert_max_pos = 0; /* rows in the position table */
    float *d_bert_word = nullptr, *d_bert_pos = nullptr, *d_bert_type = nullptr;
    float *d_bert_emb_ln_w = nullptr, *d_bert_emb_ln_b = nullptr;
    std::vector<BertLayer> bert_layers;

    /* Vision tower */
    uint32_t vis_hidden = 0, vis_inter = 0, vis_heads = 0, vis_hd = 0;
    float vis_norm_eps = 1e-6f;
    std::vector<VisionLayer> vis_layers;

    /* Scratch buffers (Zero-Copy M_PAD=16 aligned; chunk 4096 TP=1..2 / 8192 TP=3..4!) */
    uint32_t max_m = 4096;
    uint32_t alloc_m_rows = 4096;
    int32_t* d_tok_in = nullptr;
    int32_t* d_pos_dev = nullptr;
    int32_t* d_argmax = nullptr;
    uint64_t* d_argmax_pairs = nullptr;
    float *d_x = nullptr, *d_norm = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    __nv_bfloat16 *d_x_bf16 = nullptr;
    bool roce_fault = false;
    std::string model_path_id;
    float *d_agate = nullptr, *d_attn = nullptr, *d_o = nullptr;
    float *d_gate = nullptr, *d_up = nullptr, *d_act = nullptr, *d_down = nullptr;
    float *d_xhad = nullptr;
    float *d_exl3_yh = nullptr;
    size_t exl3_yh_cap = 0;
    float *d_unit_norm = nullptr; /* [256] neutral weight vector for weightless QK-norm in mega prefill */
    /* Unified 0-ULP M=1..16 DP4A Q8-g64 activation scratch (< 1 MiB total, allocated under BeFastPageGuard!) */
    int8_t *d_xq8 = nullptr;
    float  *d_xsc = nullptr, *d_xsum = nullptr;
    int8_t *d_act_q8 = nullptr;
    float  *d_act_sc = nullptr, *d_act_sum = nullptr;
    uint32_t xq8_max_k = 0;
    uint32_t act_q8_max_k = 0;
    float *d_logits = nullptr, *d_moe_logits = nullptr, *d_moe_w = nullptr;
    int32_t *d_moe_ids = nullptr;
    /* Persistent Expert-Grouped Prefill scratch for generic/GGUF MoE (zero per-call cudaMalloc!) */
    float *d_moe_grp_x = nullptr, *d_moe_grp_logits = nullptr, *d_moe_grp_wts = nullptr, *d_moe_grp_ewts = nullptr;
    int32_t *d_moe_grp_ids = nullptr, *d_moe_grp_toks = nullptr;
    size_t moe_grp_x_cap = 0, moe_grp_logits_cap = 0, moe_grp_mk_cap = 0;
    float *d_moe_act_tmp = nullptr;
    size_t moe_act_tmp_cap = 0;
    __nv_bfloat16 *d_bf16_x = nullptr, *d_bf16_w = nullptr, *d_bf16_y = nullptr;
    size_t bf16_x_cap = 0;
    size_t bf16_w_cap = 0;
    const float* bf16_x_last_ptr = nullptr;
    uint32_t bf16_x_last_m = 0u;
    uint32_t bf16_x_last_k = 0u;

    /* Native 5-Layer DFlash2 Block-Diffusion Speculative Drafter */
    bloodengine::spark::dflash2::SparkDFlash2Drafter df2;

    /* Frontier Modular Runtimes (1=Qwen4-35B, 2=Hy4.1-Flash, 3=Ling-3.3-Flash, 4=DeepSeek-V4.1-1214, 5=GLM-5.4, 6=Kimi-K3.1, 7=Mistral-5, 8=Inkling-2) */
    uint32_t         frontier_kind = 0u;
    Qwen4Runtime*    qwen4_rt      = nullptr;
    Hy41Runtime*     hy41_rt       = nullptr;
    Ling33Runtime*   ling33_rt     = nullptr;
    Ds41Runtime*     ds41_rt       = nullptr;
    Glm54Runtime*    glm54_rt      = nullptr;
    Kimi31Runtime*   kimi31_rt     = nullptr;
    Mistral5Runtime* mistral5_rt   = nullptr;
    Inkling2Runtime* inkling2_rt   = nullptr;

    /* 0-ULP 8-Band Cauchy-Schwarz Certified Shortlist LM Head (TP=1 & TP=2/3/4 Block-16!) */
    bloodengine::spark::fast::SparkCertifiedLmHead cert_head;
    bool cert_head_ready = false;
    /* Set while a caller reads d_logits: a runtime with its own short-list head must then fill them all. */
    bool need_all_logits = false;
    /* Total prefill prompt end position (enables exact 0-ULP DS4.1 Causal Decoder Pyramid when > 0). */
    uint32_t prefill_total_len = 0u;

    /* Pinned host staging for zero-overhead Graph H2D/D2H transfers (Guardrail G2!) */
    int32_t* h_tok_pin = nullptr;
    int32_t* h_pos_pin = nullptr;
    int32_t* h_out_pin = nullptr;

    /* CUDA Graph for M=1 decode, W=2..16 SpecDec verify, & Per-Slot Dynamic-Pos Sampled Decode (slots 0..15) */
    static constexpr uint32_t kMaxSlotGraphs = 16u;
    bool graph_ready = false;
    cudaGraph_t decode_graph{};
    cudaGraphExec_t decode_exec{};
    bool verify_graph_ready[17]{};
    cudaGraph_t verify_graphs[17]{};
    cudaGraphExec_t verify_execs[17]{};
    uint64_t verify_graph_launches[17]{};
    bool            slot_logits_graph_ready[kMaxSlotGraphs]{};
    cudaGraph_t     slot_logits_graphs[kMaxSlotGraphs]{};
    cudaGraphExec_t slot_logits_execs[kMaxSlotGraphs]{};
    bool            slot_greedy_graph_ready[kMaxSlotGraphs]{};
    cudaGraph_t     slot_greedy_graphs[kMaxSlotGraphs]{};
    cudaGraphExec_t slot_greedy_execs[kMaxSlotGraphs]{};

    /* Persistent single-step SpecDec state (be_engine_prefill_greedy / be_engine_decode_step_greedy) */
    uint8_t* d_step_rec_snap = nullptr;
    size_t   step_rec_snap_bytes = 0u;
    bool     step_rec_snap_failed = false;
    bool     step_frontier_checked = false; /* rollback memory of Qwen4, Ling 3.3 and Kimi K3.1: once per prompt */
    bool     step_frontier_ok = false;
    std::vector<int32_t> step_history;

    /* Bounded O(1) Oldest-Cache Evicting SSD Prefix Cache (O_DIRECT + slab recycling + async flush) */
    uint64_t prefix_model = 0;
    bool has_ssd_cache = false;
    be_ssd_cache_t ssd_cache{};
    BeAsyncSsdFlusher ssd_flusher;

    /* Multi-slot (`B = 1..128`) recurrent offset verification, warm DFlash2 anchor, & cancel hook */
    static constexpr uint32_t kMaxSparkBatchSlots = 128u;
    uint32_t slot_recurrent_pos[kMaxSparkBatchSlots]{};
    uint32_t df2_restored_pos = 0u;
    be_cancel_cb_t cancel_cb = nullptr;
    void* cancel_ctx = nullptr;
    bool exact_prefill_parity = false;

    /* Zero-Spill PDL GPU Sampler & Multi-Slot Async Token Staging */
#if defined(__CUDACC__)
    bloodengine::spark::sampling::SparkGpuSamplerWorkspace gpu_sampler;
    SparkFastExactSamplerWorkspace fast_sampler;
    bloodengine::spark::certified_sampler::SparkCertifiedSamplerWorkspace cert_sampler;
    bloodengine::spark::certified_sampler::SparkLeviathanMtpWorkspace leviathan_mtp;
    bloodengine::spark::hybrids::SparkGdnWy64Scratch gdn_wy64_sc;
#endif
    bool logged_tpos_spec_bypass = false;
    std::vector<int32_t> leviathan_bonus_hist_scratch;
    float* d_logits_full_tp = nullptr;
    uint32_t logits_full_tp_cap = 0u;
    int32_t* h_batch_tok_pin = nullptr;
    size_t   batch_tok_pin_cap = 0u;
    int32_t* h_batch_out_pin = nullptr;
    int32_t* d_batch_tok_in = nullptr;
    size_t   d_batch_tok_cap = 0u;

    /* Live Strata 3-Tier NVMe Expert Offload (`SparkStrataGpuPool`, `ram_tier_bytes == 0` on UMA) */
    std::unique_ptr<bloodengine::spark::strata_gpu::SparkStrataGpuPool> strata_pool;
    bool strata_offload_active = false;
    std::string strata_swap_path;
    bool strata_swap_temp = false;
    std::vector<uint32_t> strata_prefill_hist;
    uint64_t strata_prefill_routed = 0ULL;
    uint64_t strata_prefill_warmed_total = 0ULL;
    bool strata_prefill_dirty = false;
    uint32_t* h_strata_ids_pin = nullptr;
    size_t   strata_ids_pin_cap = 0u;

    /* Per-Component GPU Event Profiler (--profile-ms) & Exact Kernel Launch Counter */
    enum ProfBucket : uint8_t {
        PB_NONE = 0,
        PB_EMBED,
        PB_NORM_HC,
        PB_QKV,
        PB_ATTN_KV,
        PB_SSM_GDN,
        PB_MOE_MLP,
        PB_ENGRAM_PLE,
        PB_LM_HEAD,
        PB_DRAFT,
        PB_VERIFY,
        PB_COUNT
    };
    static constexpr uint32_t kProfMaxMarks = 8192u;
    double graph_record_ms = 0.0; /* time this step spent recording graphs; must not steer the draft length */
    bool prof_enabled = false;
    bool prof_in_verify = false;
    /* Up to 16 rows and 16 heads per K/V head, four rows share one read of the K/V cache on the
     * tensor cores (k_tc_sdpa_tiles_part_d128). BE_ATTN_TILES=0 turns it off. */
    bool attn_tiles = true;
    std::vector<cudaEvent_t> prof_evs;
    uint8_t prof_mark_bkt[kProfMaxMarks]{};
    uint32_t prof_num_marks = 0;
    double prof_ms[PB_COUNT]{};
    uint64_t cur_launches = 0;
    uint64_t graph_node_launches = 0;

    inline void prof_init(bool en) {
        prof_enabled = en;
        prof_num_marks = 0;
        memset(prof_ms, 0, sizeof(prof_ms));
        cur_launches = 0;
        if (en && prof_evs.empty()) {
            prof_evs.resize(kProfMaxMarks);
            for (uint32_t i = 0; i < kProfMaxMarks; ++i) {
                cudaEventCreate(&prof_evs[i]);
            }
        }
    }
    inline void prof_destroy() {
        for (auto ev : prof_evs) if (ev) cudaEventDestroy(ev);
        prof_evs.clear();
    }
    inline void prof_reset_phase() {
        prof_num_marks = 0;
        memset(prof_ms, 0, sizeof(prof_ms));
        cur_launches = 0;
    }
    inline void prof_mark(ProfBucket b) {
        if (!__builtin_expect(prof_enabled, false)) return;
        if (prof_in_verify && b != PB_NONE && b != PB_DRAFT) b = PB_VERIFY;
        if (prof_num_marks + 1u >= kProfMaxMarks) {
            cudaStreamSynchronize(stream);
            prof_flush_synced();
        }
        prof_mark_bkt[prof_num_marks] = static_cast<uint8_t>(b);
        cudaEventRecord(prof_evs[prof_num_marks], stream);
        ++prof_num_marks;
    }
    inline void prof_flush_synced() {
        if (!prof_enabled || prof_num_marks < 2u) { prof_num_marks = 0; return; }
        for (uint32_t i = 0; i + 1u < prof_num_marks; ++i) {
            uint8_t b = prof_mark_bkt[i];
            if (b != PB_NONE && b < PB_COUNT) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, prof_evs[i], prof_evs[i + 1u]) == cudaSuccess) {
                    prof_ms[b] += static_cast<double>(ms);
                }
            }
        }
        prof_num_marks = 0;
    }
    inline void prof_print(const char* phase, double wall_total_ms, uint32_t toks) const {
        if (!prof_enabled) return;
        double sum_ev = 0.0;
        for (uint32_t b = 1; b < PB_COUNT; ++b) sum_ev += prof_ms[b];
        double tot = (wall_total_ms > 0.0) ? wall_total_ms : sum_ev;
        printf("PROFILE_MS phase=%s total_ms=%.3f embed_ms=%.3f norm_hc_ms=%.3f qkv_ms=%.3f attn_kv_ms=%.3f ssm_gdn_ms=%.3f moe_mlp_ms=%.3f engram_ple_ms=%.3f lm_head_ms=%.3f draft_ms=%.3f verify_ms=%.3f launches=%llu launches_per_step=%.1f\n",
               phase, tot,
               prof_ms[PB_EMBED], prof_ms[PB_NORM_HC], prof_ms[PB_QKV], prof_ms[PB_ATTN_KV],
               prof_ms[PB_SSM_GDN], prof_ms[PB_MOE_MLP], prof_ms[PB_ENGRAM_PLE], prof_ms[PB_LM_HEAD],
               prof_ms[PB_DRAFT], prof_ms[PB_VERIFY],
               static_cast<unsigned long long>(cur_launches),
               toks > 0 ? (static_cast<double>(cur_launches) / static_cast<double>(toks)) : 0.0);
    }
};

static inline bool check_roce_rc(be_engine* e, int32_t rc, const char* op) {
    if (__builtin_expect(rc != BE_OK, 0)) {
        if (e) {
            e->roce_fault = true;
            cudaStreamSynchronize(e->stream);
        }
        fprintf(stderr, "[spark_engine] RoCE collective fault in %s (rc=%d)\n", op ? op : "roce", rc);
        return false;
    }
    return true;
}

/* Re-check GPU/proxy RoCE fault state after stream sync (essential for CUDA Graph replay & async kernels!). */
static inline bool check_roce_synced(be_engine* e, const char* op) {
    if (!e) return true;
    if (e->roce_fault) return false;
    if (e->roce && e->opts.tp_world_size > 1u) {
        return check_roce_rc(e, be_roce_check_fault(e->roce), op);
    }
    return true;
}

/* Dynamic / Dynamic-NTK RoPE effective theta (`theta_eff = theta * ((factor*L/L0) - (factor-1))^(d/(d-2))` for L > L0). */
static inline float spark_layer_eff_rope_theta(const CausalLayer& L, uint32_t rdim, uint32_t seq_len) {
    if (!L.rope_is_dynamic_ntk || L.rope_theta <= 0.0f || L.rope_dyn_factor <= 1.0f ||
        L.rope_orig_max_pos == 0u || seq_len <= L.rope_orig_max_pos || rdim <= 2u) {
        return L.rope_theta;
    }
    const double ratio = (static_cast<double>(L.rope_dyn_factor) * static_cast<double>(seq_len) /
                          static_cast<double>(L.rope_orig_max_pos)) -
                         (static_cast<double>(L.rope_dyn_factor) - 1.0);
    if (ratio <= 1.0) return L.rope_theta;
    const double exp_d = static_cast<double>(rdim) / static_cast<double>(rdim - 2u);
    return static_cast<float>(static_cast<double>(L.rope_theta) * std::pow(ratio, exp_d));
}

/* Long-context SDPA Split-K partition planner (graph-constant & M-invariant for 0-ULP SpecDec verify, capped <= 256). */
static constexpr uint32_t kSparkMaxSdpaSplits = 256u;
static inline uint32_t spark_plan_sdpa_splits(uint32_t head_dim, uint32_t max_seq, uint32_t window) {
    const uint32_t eff_ctx = (window > 0u && window < max_seq) ? window : max_seq;
    const uint32_t base_s  = (head_dim == 128u) ? 32u : 8u;
    const uint32_t ctx_s   = (eff_ctx > 8192u) ? ((eff_ctx + 255u) >> 8u) : base_s;
    return std::min<uint32_t>(kSparkMaxSdpaSplits, std::max<uint32_t>(base_s, ctx_s));
}

/* Cooperative prefill cancellation check (TP-lockstep safe when e->roce is active). */
static inline bool spark_is_cancelled(be_engine* e, be_cancel_cb_t override_cb = nullptr, void* override_ctx = nullptr) {
    if (!e) return false;
    be_cancel_cb_t cb  = override_cb ? override_cb : e->cancel_cb;
    void*          ctx = override_cb ? override_ctx : e->cancel_ctx;
    bool local_cancel = cb ? cb(ctx) : false;
    if (e->roce && e->opts.tp_world_size > 1u) {
        if (!cb && !local_cancel) return false;
        uint64_t vote[8] = { local_cancel ? 0ULL : 1ULL };
        int agree = 1;
        if (be_roce_agree_ctrl_64b(e->roce, vote, &agree) != BE_OK) {
            e->roce_fault = true;
            return true;
        }
        return !agree || local_cancel;
    }
    return local_cancel;
}

static inline bool dp4a_affine_ok(const BeMatrix& m) {
    return (m.kind == MAT_JANG_AFFINE) && !m.d_signs &&
           (m.bits == 2u || m.bits == 3u || m.bits == 4u || m.bits == 5u || m.bits == 6u || m.bits == 8u) &&
           (m.gs == 32u || m.gs == 64u || m.gs == 128u);
}

static inline bool dp4a_jangh2_ok(const BeMatrix& m) {
    return (m.kind == MAT_JANGH2) && (m.bits == 2u) && (m.had_block == 32u) && !m.d_signs && ((m.K & 31u) == 0u);
}

static inline bool dp4a_gu_pair_ok(const BeMatrix& g, const BeMatrix& u) {
    if (g.gs != 64u && g.gs != 128u) return false; // The joined kernel has no groups of 32.
    return ((g.bits == u.bits) && (g.bits == 2u || g.bits == 3u || g.bits == 4u || g.bits == 6u || g.bits == 8u)) ||
           (g.bits == 3u && u.bits == 2u) ||
           (g.bits == 2u && u.bits == 3u);
}

static inline bool dp4a_qkva_ok(const CausalLayer& L, bool has_sep_agate) {
    if (L.fused_q_gate || L.q_proj.d_bias || L.k_proj.d_bias || L.v_proj.d_bias) return false;
    if (has_sep_agate && L.agate_proj.d_bias) return false;
    auto b_ok = [](uint32_t b) { return b == 2u || b == 3u || b == 4u || b == 6u || b == 8u; };
    if (!dp4a_affine_ok(L.q_proj) || !dp4a_affine_ok(L.k_proj) || !dp4a_affine_ok(L.v_proj)) return false;
    if (!b_ok(L.q_proj.bits) || !b_ok(L.k_proj.bits) || !b_ok(L.v_proj.bits)) return false;
    const uint32_t gs = L.q_proj.gs;
    if ((gs != 64u && gs != 128u) || L.k_proj.gs != gs || L.v_proj.gs != gs) return false;
    if (has_sep_agate) {
        if (!dp4a_affine_ok(L.agate_proj) || !b_ok(L.agate_proj.bits) || L.agate_proj.gs != gs) return false;
    }
    return true;
}

static inline bool dp4a_attn_block_mode(const CausalLayer& L, bool has_sep_agate, bool& out_h32) {
    if (L.kind != LAYER_ATTN) return false;
    const bool q_aff = dp4a_affine_ok(L.q_proj), k_aff = dp4a_affine_ok(L.k_proj), v_aff = dp4a_affine_ok(L.v_proj);
    const bool a_aff = !has_sep_agate || dp4a_affine_ok(L.agate_proj);
    if (q_aff && k_aff && v_aff && a_aff) { out_h32 = false; return true; }
    const bool q_h2 = dp4a_jangh2_ok(L.q_proj), k_h2 = dp4a_jangh2_ok(L.k_proj), v_h2 = dp4a_jangh2_ok(L.v_proj);
    const bool a_h2 = !has_sep_agate || dp4a_jangh2_ok(L.agate_proj);
    if (q_h2 && k_h2 && v_h2 && a_h2) { out_h32 = true; return true; }
    return false;
}

static inline bool dp4a_mlp_block_mode(const CausalLayer& L, bool& out_h32) {
    if (L.is_moe || L.gate_proj.d_bias || L.up_proj.d_bias || L.gate_proj.N != L.up_proj.N) return false;
    if (dp4a_jangh2_ok(L.gate_proj) && dp4a_jangh2_ok(L.up_proj)) { out_h32 = true; return true; }
    if (dp4a_affine_ok(L.gate_proj) && dp4a_affine_ok(L.up_proj) &&
        L.gate_proj.gs == L.up_proj.gs && dp4a_gu_pair_ok(L.gate_proj, L.up_proj)) {
        out_h32 = false;
        return true;
    }
    return false;
}

static inline bool gguf_dp4a_ok(const BeMatrix& m) {
    if (m.d_signs != nullptr) return false;
    if (m.kind == MAT_GGUF_Q2_K || m.kind == MAT_GGUF_Q3_K ||
        m.kind == MAT_GGUF_Q4_K || m.kind == MAT_GGUF_Q5_K || m.kind == MAT_GGUF_Q6_K) {
        return (m.K & 255u) == 0u;
    }
    if (m.kind == MAT_GGUF_Q4_0 || m.kind == MAT_GGUF_Q4_1 ||
        m.kind == MAT_GGUF_Q5_0 || m.kind == MAT_GGUF_Q5_1 ||
        m.kind == MAT_GGUF_Q8_0 || m.kind == MAT_GGUF_IQ4_NL) {
        return (m.K & 31u) == 0u;
    }
#if defined(__CUDACC__)
    if (m.kind == MAT_GGUF_EXT && (m.bits == 21u || m.bits == 23u ||
                                   m.bits == 29u || m.bits == 34u || m.bits == 35u)) {
        return (m.K & 255u) == 0u;
    }
    if (m.kind == MAT_GGUF_EXT && m.bits == 41u) {
        return (m.K & 127u) == 0u;
    }
    if (m.kind == MAT_GGUF_EXT && (m.bits == 9u || m.bits == 39u)) {
        return (m.K & 31u) == 0u;
    }
#endif
    return false;
}

static uint8_t moe_mat_kind_to_gpu_fmt(MatKind k, uint32_t K) {
    switch (k) {
        case MAT_GGUF_Q4_0:   return ((K & 31u) == 0u) ? 1u : 0u;
        case MAT_GGUF_Q8_0:   return ((K & 31u) == 0u) ? 2u : 0u;
        case MAT_GGUF_Q4_K:   return ((K & 255u) == 0u) ? 3u : 0u;
        case MAT_GGUF_Q5_K:   return ((K & 255u) == 0u) ? 4u : 0u;
        case MAT_GGUF_Q6_K:   return ((K & 255u) == 0u) ? 5u : 0u;
        case MAT_GGUF_IQ4_NL: return ((K & 31u) == 0u) ? 6u : 0u;
        case MAT_GGUF_Q2_K:   return ((K & 255u) == 0u) ? 7u : 0u;
        case MAT_GGUF_Q3_K:   return ((K & 255u) == 0u) ? 8u : 0u;
        case MAT_F16:         return 9u;
        case MAT_F32:         return 10u;
        case MAT_BF16:        return 11u;
        default:              return 0u;
    }
}

static void build_gpu_moe_tables(CausalLayer& L, uint32_t E) {
    if (E == 0u || L.exp_gate.size() != E || L.exp_up.size() != E || L.exp_down.size() != E) return;
    const uint32_t ei = L.exp_gate[0].N;
    const uint32_t H  = L.exp_down[0].N;
    if (ei == 0u || H == 0u) return;
    std::vector<void*>   hg(E), hu(E), hd(E);
    std::vector<uint8_t> fg(E), fu(E), fd(E);
    for (uint32_t ex = 0u; ex < E; ++ex) {
        const BeMatrix& mg = L.exp_gate[ex];
        const BeMatrix& mu = L.exp_up[ex];
        const BeMatrix& md = L.exp_down[ex];
        if (!mg.d_w || !mu.d_w || !md.d_w || mg.d_bias || mu.d_bias || md.d_bias ||
            mg.d_signs || mu.d_signs || md.d_signs || mg.N != ei || mu.N != ei || md.N != H || md.K != ei) {
            return;
        }
        fg[ex] = moe_mat_kind_to_gpu_fmt(mg.kind, mg.K);
        fu[ex] = moe_mat_kind_to_gpu_fmt(mu.kind, mu.K);
        fd[ex] = moe_mat_kind_to_gpu_fmt(md.kind, md.K);
        if (fg[ex] == 0u || fu[ex] == 0u || fd[ex] == 0u) return;
        hg[ex] = mg.d_w;
        hu[ex] = mu.d_w;
        hd[ex] = md.d_w;
    }
    L.moe_inter_loc = ei;
    if (!L.d_exp_gate_w) cudaMalloc(&L.d_exp_gate_w, E * sizeof(void*));
    if (!L.d_exp_up_w)   cudaMalloc(&L.d_exp_up_w,   E * sizeof(void*));
    if (!L.d_exp_down_w) cudaMalloc(&L.d_exp_down_w, E * sizeof(void*));
    if (!L.d_exp_gate_fmt) cudaMalloc(&L.d_exp_gate_fmt, E);
    if (!L.d_exp_up_fmt)   cudaMalloc(&L.d_exp_up_fmt,   E);
    if (!L.d_exp_down_fmt) cudaMalloc(&L.d_exp_down_fmt, E);
    if (!L.d_exp_gate_w || !L.d_exp_up_w || !L.d_exp_down_w ||
        !L.d_exp_gate_fmt || !L.d_exp_up_fmt || !L.d_exp_down_fmt) return;
    cudaMemcpy(L.d_exp_gate_w, hg.data(), E * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(L.d_exp_up_w,   hu.data(), E * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(L.d_exp_down_w, hd.data(), E * sizeof(void*), cudaMemcpyHostToDevice);
    cudaMemcpy(L.d_exp_gate_fmt, fg.data(), E, cudaMemcpyHostToDevice);
    cudaMemcpy(L.d_exp_up_fmt,   fu.data(), E, cudaMemcpyHostToDevice);
    cudaMemcpy(L.d_exp_down_fmt, fd.data(), E, cudaMemcpyHostToDevice);
    L.gpu_moe_gguf = true;
}

/* Persistent scratch allocators hoisted out of hot forward/layer/decode paths (zero per-step stalls!) */
static inline bool spark_ensure_moe_grp_scratch(
    be_engine* e, size_t need_x, size_t need_lg, size_t need_mk)
{
    if (!e) return false;
    if (need_x > e->moe_grp_x_cap) {
        if (e->d_moe_grp_x) cudaFree(e->d_moe_grp_x);
        if (cudaMalloc(&e->d_moe_grp_x, need_x * sizeof(float)) != cudaSuccess) {
            e->d_moe_grp_x = nullptr; e->moe_grp_x_cap = 0u; return false;
        }
        e->moe_grp_x_cap = need_x;
    }
    if (need_lg > e->moe_grp_logits_cap) {
        if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
        if (cudaMalloc(&e->d_moe_grp_logits, need_lg * sizeof(float)) != cudaSuccess) {
            e->d_moe_grp_logits = nullptr; e->moe_grp_logits_cap = 0u; return false;
        }
        e->moe_grp_logits_cap = need_lg;
    }
    if (need_mk > 0u && (need_mk > e->moe_grp_mk_cap || !e->d_moe_grp_ids || !e->d_moe_grp_wts ||
                         !e->d_moe_grp_toks || !e->d_moe_grp_ewts)) {
        if (e->d_moe_grp_ids)  cudaFree(e->d_moe_grp_ids);
        if (e->d_moe_grp_wts)  cudaFree(e->d_moe_grp_wts);
        if (e->d_moe_grp_toks) cudaFree(e->d_moe_grp_toks);
        if (e->d_moe_grp_ewts) cudaFree(e->d_moe_grp_ewts);
        if (cudaMalloc(&e->d_moe_grp_ids,  need_mk * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&e->d_moe_grp_wts,  need_mk * sizeof(float))   != cudaSuccess ||
            cudaMalloc(&e->d_moe_grp_toks, need_mk * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&e->d_moe_grp_ewts, need_mk * sizeof(float))   != cudaSuccess) {
            if (e->d_moe_grp_ids)  { cudaFree(e->d_moe_grp_ids);  e->d_moe_grp_ids  = nullptr; }
            if (e->d_moe_grp_wts)  { cudaFree(e->d_moe_grp_wts);  e->d_moe_grp_wts  = nullptr; }
            if (e->d_moe_grp_toks) { cudaFree(e->d_moe_grp_toks); e->d_moe_grp_toks = nullptr; }
            if (e->d_moe_grp_ewts) { cudaFree(e->d_moe_grp_ewts); e->d_moe_grp_ewts = nullptr; }
            e->moe_grp_mk_cap = 0u;
            return false;
        }
        e->moe_grp_mk_cap = need_mk;
    }
    return true;
}

static inline bool spark_ensure_moe_act_tmp_scratch(be_engine* e, size_t need_floats) {
    if (!e || need_floats == 0u) return true;
    if (need_floats > e->moe_act_tmp_cap || !e->d_moe_act_tmp) {
        if (e->d_moe_act_tmp) cudaFree(e->d_moe_act_tmp);
        if (cudaMalloc(&e->d_moe_act_tmp, need_floats * sizeof(float)) != cudaSuccess) {
            e->d_moe_act_tmp = nullptr; e->moe_act_tmp_cap = 0u; return false;
        }
        e->moe_act_tmp_cap = need_floats;
    }
    return true;
}

static inline bool spark_ensure_exl3_yh_scratch(be_engine* e, size_t need_yh) {
    if (!e || need_yh == 0u) return true;
    if (need_yh > e->exl3_yh_cap || !e->d_exl3_yh) {
        if (e->d_exl3_yh) cudaFree(e->d_exl3_yh);
        if (cudaMalloc(&e->d_exl3_yh, need_yh * sizeof(float)) != cudaSuccess) {
            e->d_exl3_yh = nullptr; e->exl3_yh_cap = 0u; return false;
        }
        e->exl3_yh_cap = need_yh;
    }
    return true;
}

static inline bool spark_ensure_logits_full_tp_scratch(be_engine* e) {
    if (!e || e->info.vocab_size == 0u) return false;
    if (!e->d_logits_full_tp || e->logits_full_tp_cap < e->info.vocab_size) {
        if (e->d_logits_full_tp) cudaFree(e->d_logits_full_tp);
        if (cudaMalloc(&e->d_logits_full_tp,
                       static_cast<size_t>(e->info.vocab_size) * sizeof(float)) != cudaSuccess) {
            e->d_logits_full_tp = nullptr;
            e->logits_full_tp_cap = 0u;
            return false;
        }
        e->logits_full_tp_cap = e->info.vocab_size;
    }
    return true;
}

static inline bool spark_ensure_strata_ids_pin_scratch(be_engine* e, size_t need_mk) {
    if (!e || need_mk == 0u) return true;
    if (need_mk > e->strata_ids_pin_cap || !e->h_strata_ids_pin) {
        if (e->h_strata_ids_pin) cudaFreeHost(e->h_strata_ids_pin);
        const size_t cap = std::max<size_t>(need_mk, 4096ULL);
        if (cudaHostAlloc(&e->h_strata_ids_pin, cap * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
            e->h_strata_ids_pin = nullptr;
            e->strata_ids_pin_cap = 0u;
            return false;
        }
        e->strata_ids_pin_cap = cap;
    }
    return true;
}

/* Load-time Lossless BF12 (`M <= 8`, <= 1e-6, 310-322.5 GB/s eff. BF16) dense decode shadow helper.
 * Opt-out via `BE_NO_BF12=1`; advisory memory only (never refuses load on OOM). */
static inline bool spark_bf12_shadow_enabled() {
    const char* env = std::getenv("BE_NO_BF12");
    return !(env && env[0] == '1');
}

static inline void spark_attach_bf12_shadow(BeMatrix& w, cudaStream_t stream, uint64_t& tot_bytes) {
#if defined(__CUDACC__)
    if (!spark_bf12_shadow_enabled() || w.kind != MAT_BF16 || !w.d_w || w.d_bf12_shadow ||
        w.d_signs != nullptr || w.N < 64u || w.K < 64u || (w.K & 7u) != 0u) {
        return;
    }
    const size_t w12_bytes = static_cast<size_t>(w.N) * (w.K >> 3u) * 3ULL * sizeof(uint32_t);
    const size_t eb_bytes  = static_cast<size_t>(w.N) * sizeof(uint8_t);
    uint32_t* d_w12 = nullptr;
    uint8_t*  d_eb  = nullptr;
    if (cudaMalloc(&d_w12, w12_bytes) != cudaSuccess || cudaMalloc(&d_eb, eb_bytes) != cudaSuccess) {
        if (d_w12) cudaFree(d_w12);
        if (d_eb)  cudaFree(d_eb);
        return;
    }
    k_eng_pack_lossless_bf12<<<(w.N + 3u) >> 2u, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w.d_w), d_w12, d_eb, w.N, w.K);
    w.d_bf12_shadow = d_w12;
    w.d_bf12_ebase  = d_eb;
    w.bytes   += w12_bytes + eb_bytes;
    tot_bytes += w12_bytes + eb_bytes;
#else
    (void)w; (void)stream; (void)tot_bytes;
#endif
}

/* ============================================================================
 * 5. Unified Linear Dispatch (cuBLASLt BF16 TC for M >= 8, Zero-Spill GEMV for M < 8)
 * ============================================================================ */
static void run_linear(
    be_engine* e, const BeMatrix& w, const float* d_x, float* d_y, uint32_t M,
    bool add_bias = true, const BeMatrix* next_prefetch_w = nullptr, bool x_is_pre_fwht32 = false)
{
    if (w.kind == MAT_NONE || M == 0) return;

    /* Exact mode: the GGUF DP4A kernels take at most 16 rows, and the F32 kernels round differently. Read more rows
     * (a batched decode of 17+ chats) in pieces of 16, so a row's output doesn't depend on how many others ride along. */
    if (e->exact_prefill_parity && M > 16u && gguf_dp4a_ok(w) && e->d_xq8 && w.K <= e->xq8_max_k) {
        for (uint32_t r = 0u; r < M; r += 16u) {
            run_linear(e, w, d_x + static_cast<size_t>(r) * w.K, d_y + static_cast<size_t>(r) * w.N,
                       std::min<uint32_t>(16u, M - r), add_bias, next_prefetch_w, x_is_pre_fwht32);
        }
        return;
    }

    if (w.d_signs != nullptr && w.kind != MAT_JANGT && w.had_block >= 64u && (w.K % w.had_block) == 0u) {
        k_eng_prism_fwht_rows<<<dim3(w.K / w.had_block, M), 256, 0, e->stream>>>(
            d_x, w.d_signs, e->d_xhad, M, w.K, w.had_block, 0u);
        e->cur_launches++;
        d_x = e->d_xhad;
    }

#if defined(__CUDACC__)
    /* Lossless BF12 (`M <= 8`, <= 1e-6, 310-322.5 GB/s eff. BF16) dense decode shadow fast path.
     * Strictly gated to M <= 8, bypassed under `exact_prefill_parity`, opt-out via `BE_NO_BF12=1`. */
    if (!e->exact_prefill_parity && M <= 8u && w.kind == MAT_BF16 &&
        w.d_bf12_shadow && w.d_bf12_ebase && (w.K & 7u) == 0u) {
        if (M == 1u) {
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3((w.N + 3u) >> 2u, 1u), dim3(128u), 0u, true,
                k_eng_gemv_lossless_bf12, w.d_bf12_shadow, w.d_bf12_ebase, d_x, d_y, M, w.N, w.K);
        } else {
            bloodengine::cuda_math::be_launch_pdl(
                e->stream, dim3((w.N + 3u) >> 2u, (M + 7u) >> 3u), dim3(128u), 0u, true,
                k_eng_gemm_lossless_bf12_bm8, w.d_bf12_shadow, w.d_bf12_ebase, d_x, d_y, M, w.N, w.K);
        }
        e->cur_launches++;
        if (add_bias && w.d_bias) {
            size_t tot = static_cast<size_t>(M) * w.N;
            k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(d_y, w.d_bias, M, w.N);
            e->cur_launches++;
        }
        return;
    }

    /* Native Blackwell IMMA (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`) Dense GGUF MMQ2 Prefill:
     * Covers ALL 12 core GGUF codecs (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/IQ4_NL/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS)
     * directly in SMEM with ZERO DRAM dequant round-trip for M >= 17 (bypassed under exact_prefill_parity).
     * It reads the F32 rows at d_x. The fused residual + norm steps may write only the FP8 copy of them and leave
     * d_x as it was, so input that the FP8 path already holds goes to linear_f32 below. */
    bool x_held_as_fp8 = false;
#ifdef BE_HAS_CUBLASLT
    x_held_as_fp8 = e->fp8_pf.last_x_tag == d_x && e->fp8_pf.last_x_M == M && e->fp8_pf.last_x_K == w.K;
#endif
    if (!e->exact_prefill_parity && M >= 17u && !x_held_as_fp8) {
        static const bool no_mmq2 = []() {
            const char* env = std::getenv("BE_NO_GGUF_MMQ2");
            return env && env[0] == '1';
        }();
        if (!no_mmq2) {
            cudaError_t mmq_rc = cudaErrorInvalidValue;
            if ((w.K & 31u) == 0u) {
                if      (w.kind == MAT_GGUF_Q4_0)   mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_q4_0(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
                else if (w.kind == MAT_GGUF_Q4_1)   mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_q4_1(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
                else if (w.kind == MAT_GGUF_Q5_0)   mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_q5_0(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
                else if (w.kind == MAT_GGUF_Q5_1)   mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_q5_1(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
                else if (w.kind == MAT_GGUF_Q8_0)   mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_q8_0(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
                else if (w.kind == MAT_GGUF_IQ4_NL) mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_iq4_nl(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
            }
            if (mmq_rc != cudaSuccess && (w.K & 255u) == 0u) {
                if      (w.kind == MAT_GGUF_Q2_K)   mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_q2_k(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
                else if (w.kind == MAT_GGUF_Q3_K)   mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_q3_k(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
                else if (w.kind == MAT_GGUF_Q4_K)   mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_q4_k(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
                else if (w.kind == MAT_GGUF_Q5_K)   mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_q5_k(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
                else if (w.kind == MAT_GGUF_Q6_K)   mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_q6_k(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
                else if (w.kind == MAT_GGUF_EXT && w.bits == 23u) mmq_rc = bloodengine::spark::gguf_mmq2::launch_gguf_mmq2_iq4_xs(w.d_w, d_x, d_y, M, w.N, w.K, e->stream, true);
            }
            if (mmq_rc == cudaSuccess) {
                e->cur_launches++;
                if (add_bias && w.d_bias) {
                    size_t tot = static_cast<size_t>(M) * w.N;
                    k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(d_y, w.d_bias, M, w.N);
                    e->cur_launches++;
                }
                return;
            }
        }
    }
#endif

#ifdef BE_HAS_CUBLASLT
    /* Tier 1 (M >= 17 Cold Prefill): Full-Matrix Double-Buffered Async Side-Stream Row-Scaled FP8 E4M3 cuBLASLt
     * (203 TFLOPS, covers ALL codecs including 31 GGUF types, JANG Affine 2..8b, JANGH2, BF16/BF12, FP8/MXFP8/NVFP4/NF4)!
     * Strictly gated to M >= 17 (and disabled when exact_prefill_parity is requested) so M = 1..16 remains 0-ULP identical! */
    if (!e->exact_prefill_parity && M >= 17u &&
        e->fp8_pf.linear_f32(w, e->d_iq_grids, d_x, d_y, M, add_bias, 1.0f, 0.0f, next_prefetch_w, e->stream, e->cur_launches, 17u)) {
        return;
    }

    /* Tier 2 Fallback (M >= 17 when FP8 shape ineligible): L2-Cache-Resident Chunked cuBLASLt BF16 Tensor Cores.
     *   - M = 1..16 (Decode & SpecDec Verify): zero-spill Zero-Bank-Conflict Shared-X (0-ULP M=1 == M=2..16!). */
    const uint32_t M_pad = (M + 15u) & ~15u;
    const size_t y_cap_rows = (d_y == e->d_logits) ? 32u : e->alloc_m_rows;
    const bool lt_eligible = (!e->exact_prefill_parity) && (M >= 17u) && (M_pad <= y_cap_rows) &&
        (static_cast<size_t>(M_pad) * w.K <= e->bf16_x_cap) &&
        ((w.K & 7u) == 0u) && ((w.N & 7u) == 0u) &&
        (w.kind == MAT_BF16 || w.kind == MAT_BF12 || w.kind == MAT_JANG_AFFINE ||
         w.kind == MAT_JANGH2 || w.kind == MAT_MXFP8 ||
         w.kind == MAT_BLOCK_FP8 || w.kind == MAT_FP4_MICRO || w.kind == MAT_NF4) &&
        (w.kind == MAT_BF16 || (static_cast<size_t>(w.K) * 16u <= e->bf16_w_cap));
    if (lt_eligible && e->lt_handle) {
        const float* x_for_lt = d_x;
        if (w.kind == MAT_JANGH2 && w.had_block == 32u && !x_is_pre_fwht32) {
            k_eng_fwht32_rows<<<dim3(w.K >> 5u, M), 32, 0, e->stream>>>(d_x, e->d_xhad, M, w.K);
            e->cur_launches++;
            x_for_lt = e->d_xhad;
        }
        e->bf16_x_last_ptr = nullptr;
        k_eng_f32_to_bf16_pad<<<M_pad, 256, 0, e->stream>>>(x_for_lt, e->d_bf16_x, M, M_pad, w.K);
        e->cur_launches++;

        auto run_lt_tile = [&](const __nv_bfloat16* w_tile_ptr, uint32_t n0, uint32_t nc) -> bool {
            cublasLtMatmulDesc_t opDesc = nullptr;
            cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
            cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
            cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
            cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
            cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, w.K, nc,    w.K);
            cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, w.K, M_pad, w.K);
            cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_32F,  nc,  M_pad, w.N);

            const be_engine::LtAlgoKey lkey{ M_pad, nc, w.N, w.K };
            auto ok_it = e->lt_algo_ok.find(lkey);
            bool has_algo = false;
            cublasLtMatmulAlgo_t algo{};
            if (ok_it == e->lt_algo_ok.end()) {
                cublasLtMatmulPreference_t pref = nullptr;
                cublasLtMatmulPreferenceCreate(&pref);
                size_t ws_cap = 4ULL << 20;
                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap, sizeof(ws_cap));
                cublasLtMatmulHeuristicResult_t hr{};
                int ret_cnt = 0;
                if (cublasLtMatmulAlgoGetHeuristic(e->lt_handle, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &hr, &ret_cnt) == CUBLAS_STATUS_SUCCESS && ret_cnt > 0) {
                    has_algo = true;
                    algo = hr.algo;
                    e->lt_algo_cache[lkey] = algo;
                }
                cublasLtMatmulPreferenceDestroy(pref);
                e->lt_algo_ok[lkey] = has_algo;
            } else if (ok_it->second) {
                has_algo = true;
                algo = e->lt_algo_cache[lkey];
            }

            float alpha = 1.0f, beta = 0.0f;
            cublasStatus_t st = has_algo ? cublasLtMatmul(
                e->lt_handle, opDesc, &alpha, w_tile_ptr, aDesc, e->d_bf16_x, bDesc,
                &beta, d_y + n0, cDesc, d_y + n0, cDesc, &algo, e->d_lt_ws, 4ULL << 20, e->stream) : CUBLAS_STATUS_NOT_SUPPORTED;
            if (st == CUBLAS_STATUS_SUCCESS) e->cur_launches++;
            cublasLtMatrixLayoutDestroy(aDesc);
            cublasLtMatrixLayoutDestroy(bDesc);
            cublasLtMatrixLayoutDestroy(cDesc);
            cublasLtMatmulDescDestroy(opDesc);
            return (st == CUBLAS_STATUS_SUCCESS);
        };

        bool all_ok = true;
        if (w.kind == MAT_BF16) {
            all_ok = run_lt_tile(reinterpret_cast<const __nv_bfloat16*>(w.d_w), 0u, w.N);
        } else {
            /* Choose L2-cache-friendly tile (<= 1536 rows -> ~19.5 MiB <= 24 MiB GB10 L2 Cache!) */
            uint32_t max_rows_cap = static_cast<uint32_t>(e->bf16_w_cap / w.K) & ~15u;
            uint32_t n_tile = std::min<uint32_t>(1536u, max_rows_cap);
            if (n_tile < 16u) n_tile = max_rows_cap;
            for (uint32_t n0 = 0u; n0 < w.N; n0 += n_tile) {
                const uint32_t nc = std::min<uint32_t>(n_tile, w.N - n0);
                if (w.kind == MAT_BF12) {
                    size_t tot_g = static_cast<size_t>(nc) * (w.K >> 3u);
                    const uint32_t* wp = reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * (w.K >> 3u) * 3u;
                    k_eng_dequant_bf12_to_bf16<<<static_cast<unsigned>((tot_g + 255) / 256), 256, 0, e->stream>>>(
                        wp, e->d_bf16_w, nc, w.K);
                } else if (w.kind == MAT_JANGH2) {
                    size_t tot = (w.bits == 2u && (w.K & 7u) == 0u) ? (static_cast<size_t>(nc) * (w.K >> 3u)) : (static_cast<size_t>(nc) * w.K);
                    k_eng_dequant_jangh_to_bf16<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(
                        reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * w.wpr,
                        reinterpret_cast<const __half*>(w.d_s) + n0,
                        e->d_bf16_w, nc, w.K, w.bits, w.wpr);
                } else if (w.kind == MAT_MXFP8) {
                    size_t tot = static_cast<size_t>(nc) * w.K;
                    k_eng_dequant_mxfp8_to_bf16<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(
                        reinterpret_cast<const uint8_t*>(w.d_w) + static_cast<size_t>(n0) * w.K,
                        reinterpret_cast<const uint8_t*>(w.d_s) + static_cast<size_t>(n0) * (w.K >> 5u),
                        e->d_bf16_w, nc, w.K);
                } else if (w.kind == MAT_BLOCK_FP8) {
                    size_t tot = static_cast<size_t>(nc) * w.K;
                    k_eng_dequant_block_fp8_to_bf16<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(
                        reinterpret_cast<const uint8_t*>(w.d_w) + static_cast<size_t>(n0) * w.K,
                        reinterpret_cast<const float*>(w.d_s),
                        e->d_bf16_w, nc, w.K, w.bits, w.gs, n0);
                } else if (w.kind == MAT_FP4_MICRO) {
                    size_t tot = static_cast<size_t>(nc) * w.K;
                    uint32_t gsh = w.bits ? 4u : 5u;
                    k_eng_dequant_fp4_micro_to_bf16<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(
                        reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * (w.K >> 3u),
                        reinterpret_cast<const uint8_t*>(w.d_s) + static_cast<size_t>(n0) * (w.K >> gsh),
                        e->d_bf16_w, nc, w.K, w.bits, w.global_mult);
                } else if (w.kind == MAT_NF4) {
                    size_t tot = static_cast<size_t>(nc) * w.K;
                    k_eng_dequant_nf4_to_bf16<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(
                        reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * (w.K >> 3u),
                        reinterpret_cast<const __nv_bfloat16*>(w.d_s) + static_cast<size_t>(n0) * (w.K / w.gs),
                        reinterpret_cast<const float*>(w.d_b), e->d_bf16_w, nc, w.K, w.gs);
                } else {
                    const uint32_t gpr = w.K / w.gs;
                    const bool vec8 = (w.bits == 4u || w.bits == 2u || w.bits == 8u) && ((w.K & 7u) == 0u) && ((w.gs & 7u) == 0u);
                    size_t tot = vec8 ? (static_cast<size_t>(nc) * (w.K >> 3u)) : (static_cast<size_t>(nc) * w.K);
                    k_eng_dequant_affine_to_bf16<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(
                        reinterpret_cast<const uint32_t*>(w.d_w) + static_cast<size_t>(n0) * w.wpr,
                        reinterpret_cast<const __nv_bfloat16*>(w.d_s) + static_cast<size_t>(n0) * gpr,
                        reinterpret_cast<const __nv_bfloat16*>(w.d_b) + static_cast<size_t>(n0) * gpr,
                        e->d_bf16_w, nc, w.K, w.bits, w.gs, w.wpr);
                }
                e->cur_launches++;
                if (!run_lt_tile(e->d_bf16_w, n0, nc)) { all_ok = false; break; }
            }
        }
        if (all_ok) {
            if (add_bias && w.d_bias) {
                size_t tot = static_cast<size_t>(M) * w.N;
                k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(d_y, w.d_bias, M, w.N);
                e->cur_launches++;
            }
            return;
        }
    }
#endif

#ifdef BE_HAS_BLACKWELL
    if (e->bw_ctx && e->bw_caps.is_blackwell && M <= 16u && !w.d_signs) {
        int32_t bw_rc = BE_ERR_UNAVAILABLE;
        if (w.kind == MAT_BF16) {
            bw_rc = be_bw_bf16_gemv_f32io(e->bw_ctx, e->stream, d_x, w.d_w, d_y, M, w.N, w.K);
        } else if (w.kind == MAT_JANG_AFFINE &&
                   (w.bits == 4u || w.bits == 6u || w.bits == 8u) &&
                   w.gs >= 32u && (w.gs & (w.gs - 1u)) == 0u && (w.K & 31u) == 0u) {
            bw_rc = be_bw_affine_gemv_f32io(
                e->bw_ctx, e->stream, reinterpret_cast<const uint32_t*>(w.d_w),
                w.d_s, w.d_b, d_x, d_y, M, w.N, w.K, w.bits, w.gs);
        }
        if (bw_rc == BE_OK) {
            e->cur_launches++;
            if (add_bias && w.d_bias) {
                size_t tot = static_cast<size_t>(M) * w.N;
                k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(d_y, w.d_bias, M, w.N);
                e->cur_launches++;
            }
            return;
        }
    }
#endif

    dim3 grid((w.N + 3u) / 4u, M);
    dim3 grid_bm8((w.N + 3u) / 4u, (M + 7u) / 8u);
    dim3 grid_sx16_bm1((w.N + 15u) / 16u, M);
    dim3 grid_sx16_bm8((w.N + 15u) / 16u, (M + 7u) / 8u);
    dim3 grid_sx8_bm16((w.N + 7u) / 8u, (M + 15u) / 16u);
    switch (w.kind) {
        case MAT_F32:
            k_eng_gemv_f32<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const float*>(w.d_w), d_x, d_y, M, w.N, w.K);
            break;
        case MAT_BF16:
            if (M >= 2u) k_eng_gemm_bf16_bm8<<<grid_bm8, 128, 0, e->stream>>>(reinterpret_cast<const __nv_bfloat16*>(w.d_w), d_x, d_y, M, w.N, w.K);
            else k_eng_gemv_bf16<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const __nv_bfloat16*>(w.d_w), d_x, d_y, M, w.N, w.K);
            break;
        case MAT_BF12:
            if (M >= 2u) k_eng_gemm_bf12_bm8<<<grid_bm8, 128, 0, e->stream>>>(reinterpret_cast<const uint32_t*>(w.d_w), d_x, d_y, M, w.N, w.K);
            else k_eng_gemv_bf12<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const uint32_t*>(w.d_w), d_x, d_y, M, w.N, w.K);
            break;
        case MAT_F16:
            k_eng_gemv_f16<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const __half*>(w.d_w), d_x, d_y, M, w.N, w.K);
            break;
        case MAT_JANG_AFFINE:
#if defined(__CUDACC__)
            if (!e->exact_prefill_parity && M >= 17u && w.bits == 4u && w.gs > 0u && (w.K & 7u) == 0u) {
                bloodengine::spark::gguf_mmq2::launch_int4_awq_gptq_tc_prefill(
                    reinterpret_cast<const uint32_t*>(w.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(w.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(w.d_b),
                    d_x, d_y, M, w.N, w.K, w.gs, w.wpr, e->stream, true);
                break;
            }
#endif
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && dp4a_affine_ok(w)) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    d_x, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, 1e-6f, 0u, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                    reinterpret_cast<const uint32_t*>(w.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(w.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(w.d_b),
                    e->d_xq8, e->d_xsc, e->d_xsum, d_y, M, w.N, w.K, w.bits, w.gs, w.wpr, e->stream, true);
                e->cur_launches++;
            } else if (M == 1u) {
                k_eng_qmm_affine_bm<1, 2><<<grid_sx16_bm1, 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(w.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(w.d_b),
                    d_x, d_y, M, w.N, w.K, w.bits, w.gs, w.wpr);
            } else if (M <= 8u) {
                k_eng_qmm_affine_bm<8, 2><<<grid_sx16_bm8, 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(w.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(w.d_b),
                    d_x, d_y, M, w.N, w.K, w.bits, w.gs, w.wpr);
            } else {
                k_eng_qmm_affine_bm<16, 1><<<grid_sx8_bm16, 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(w.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(w.d_b),
                    d_x, d_y, M, w.N, w.K, w.bits, w.gs, w.wpr);
            }
            break;
        case MAT_JANGH2: {
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && dp4a_jangh2_ok(w)) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    d_x, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, 1e-6f, 0u, 0u,
                    x_is_pre_fwht32 ? 0u : 1u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_jangh2_linear_g64(
                    reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __half*>(w.d_s),
                    e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, w.wpr, e->stream, true);
                if (x_is_pre_fwht32) e->cur_launches++;
                break;
            }
            const float* xin = d_x;
            if (w.had_block == 32u && !x_is_pre_fwht32) {
                k_eng_fwht32_rows<<<dim3(w.K >> 5u, M), 32, 0, e->stream>>>(d_x, e->d_xhad, M, w.K);
                xin = e->d_xhad;
            }
            if (w.bits == 2u && (w.K & 15u) == 0u && M <= 16u) {
                bloodengine::spark::fast::launch_fast_jangh2_linear_hmma(
                    reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __half*>(w.d_s),
                    xin, d_y, M, w.N, w.K, w.wpr, e->stream, true);
            } else if (w.bits == 2u && (w.K & 15u) == 0u) {
                k_eng_qmm_jangh2_bm<16, 1><<<grid_sx8_bm16, 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __half*>(w.d_s),
                    xin, d_y, M, w.N, w.K, w.wpr);
            } else {
                if (M >= 2u) {
                    k_eng_qmm_jangh_any_bm8<<<grid_bm8, 128, 0, e->stream>>>(
                        reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __half*>(w.d_s),
                        xin, d_y, M, w.N, w.K, w.bits, w.wpr);
                } else {
                    k_eng_gemv_jangh_any<<<grid, 128, 0, e->stream>>>(
                        reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __half*>(w.d_s),
                        xin, d_y, M, w.N, w.K, w.bits, w.wpr);
                }
            }
            break;
        }
        case MAT_JANGT:
            k_eng_jangt_rot128<<<dim3(w.K >> 7u, M), 32, 0, e->stream>>>(
                d_x, w.d_signs, w.d_jt_cs, w.d_jt_ocol, e->d_xhad, M, w.K, w.gs);
            if (M >= 2u) {
                k_eng_qmm_jangt_bm8<<<grid_bm8, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const float*>(w.d_s),
                    w.d_jt_ocol, reinterpret_cast<const __half*>(w.d_b),
                    d_x, e->d_xhad, d_y, M, w.N, w.K, w.wpr, w.gs, w.jangt_p);
            } else {
                k_eng_gemv_jangt<<<grid, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const float*>(w.d_s),
                    w.d_jt_ocol, reinterpret_cast<const __half*>(w.d_b),
                    d_x, e->d_xhad, d_y, M, w.N, w.K, w.wpr, w.gs, w.jangt_p);
            }
            break;
        case MAT_MXFP8:
            if (M >= 2u) {
                k_eng_qmm_mxfp8_bm8<<<grid_bm8, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint8_t*>(w.d_w), reinterpret_cast<const uint8_t*>(w.d_s),
                    d_x, d_y, M, w.N, w.K);
            } else {
                k_eng_gemv_mxfp8<<<grid, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint8_t*>(w.d_w), reinterpret_cast<const uint8_t*>(w.d_s),
                    d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_GGUF_EXT:
#if defined(__CUDACC__)
            if (w.bits == 9u && M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 31u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q8_1(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else if (w.bits == 21u && M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 255u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_iq3_s(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else if (w.bits == 23u && M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 255u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_iq4_xs(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else if (w.bits == 29u && M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 255u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_iq1_mx(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else if (w.bits == 34u && M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 255u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_tq1_0(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else if (w.bits == 35u && M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 255u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_tq2_0(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else if (w.bits == 39u && M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 31u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_mxfp4(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else if (w.bits == 41u && M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 127u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q1_0(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else
#endif
            {
                k_eng_gemv_gguf_ext<<<grid, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint8_t*>(w.d_w), e->d_iq_grids,
                    d_x, d_y, M, w.N, w.K, w.bits, w.gs, w.wpr);
            }
            break;
        case MAT_GGUF_Q4_0:
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 31u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q4_0(w.d_w, e->d_xq8, e->d_xsc, e->d_xsum, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else {
                k_eng_gemv_gguf_q4_0<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const EngGgufQ40*>(w.d_w), d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_GGUF_Q4_1:
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 31u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q4_1(w.d_w, e->d_xq8, e->d_xsc, e->d_xsum, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else {
                k_eng_gemv_gguf_q4_1<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const EngGgufQ41*>(w.d_w), d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_GGUF_Q5_0:
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 31u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q5_0(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else {
                k_eng_gemv_gguf_q5_0<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const EngGgufQ50*>(w.d_w), d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_GGUF_Q5_1:
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 31u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q5_1(w.d_w, e->d_xq8, e->d_xsc, e->d_xsum, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else {
                k_eng_gemv_gguf_q5_1<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const EngGgufQ51*>(w.d_w), d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_GGUF_Q8_0:
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 31u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q8_0(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else {
                k_eng_gemv_gguf_q8_0<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const EngGgufQ80*>(w.d_w), d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_GGUF_IQ4_NL:
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 31u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_iq4_nl(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else {
                k_eng_gemv_gguf_iq4_nl<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const EngGgufIQ4NL*>(w.d_w), d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_GGUF_Q2_K:
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 255u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q2_k(w.d_w, e->d_xq8, e->d_xsc, e->d_xsum, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else {
                k_eng_gemv_gguf_q2_k<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const EngGgufQ2K*>(w.d_w), d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_GGUF_Q3_K:
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 255u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q3_k(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else {
                k_eng_gemv_gguf_q3_k<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const EngGgufQ3K*>(w.d_w), d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_GGUF_Q4_K:
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 255u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q4_k(w.d_w, e->d_xq8, e->d_xsc, e->d_xsum, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else {
                k_eng_gemv_gguf_q4_k<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const EngGgufQ4K*>(w.d_w), d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_GGUF_Q5_K:
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 255u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q5_k(w.d_w, e->d_xq8, e->d_xsc, e->d_xsum, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else {
                k_eng_gemv_gguf_q5_k<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const EngGgufQ5K*>(w.d_w), d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_GGUF_Q6_K:
            if (M <= 16u && e->d_xq8 && w.K <= e->xq8_max_k && (w.K & 255u) == 0u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(d_x, e->d_xq8, e->d_xsc, e->d_xsum, M, w.K, e->stream, true);
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q6_k(w.d_w, e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, e->stream, true);
                e->cur_launches++;
            } else {
                k_eng_gemv_gguf_q6_k<<<grid, 128, 0, e->stream>>>(reinterpret_cast<const EngGgufQ6K*>(w.d_w), d_x, d_y, M, w.N, w.K);
            }
            break;
        case MAT_EXL3: {
            const size_t need_yh = static_cast<size_t>(M) * w.exl3_n_pad;
            if (!spark_ensure_exl3_yh_scratch(e, need_yh)) break;
            bloodengine::spark::exl3::launch_exl3_fwht128_scale(
                d_x, w.d_exl3_su, e->d_xhad, M, w.K, 1.0f, true, e->stream, true, w.K, w.K);
            bloodengine::spark::exl3::launch_exl3_trellis_gemv(
                reinterpret_cast<const uint16_t*>(w.d_w), e->d_xhad, e->d_exl3_yh,
                M, w.exl3_n_pad, w.K, w.bits, w.exl3_variant, e->stream, true, w.exl3_n_pad);
            bloodengine::spark::exl3::launch_exl3_fwht128_scale(
                e->d_exl3_yh, w.d_exl3_sv, d_y, M, w.exl3_n_pad, 1.0f / 128.0f, false, e->stream, true, w.N, w.exl3_n_pad);
            e->cur_launches += 2u;
            break;
        }
        case MAT_BLOCK_FP8:
            if (M >= 2u) {
                k_eng_qmm_block_fp8_bm8<<<grid_bm8, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint8_t*>(w.d_w), reinterpret_cast<const float*>(w.d_s),
                    d_x, d_y, M, w.N, w.K, w.bits, w.gs);
            } else {
                k_eng_gemv_block_fp8<<<grid, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint8_t*>(w.d_w), reinterpret_cast<const float*>(w.d_s),
                    d_x, d_y, M, w.N, w.K, w.bits, w.gs);
            }
            break;
        case MAT_FP4_MICRO:
            if (M >= 2u) {
                k_eng_qmm_fp4_micro_bm8<<<grid_bm8, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const uint8_t*>(w.d_s),
                    d_x, d_y, M, w.N, w.K, w.bits, w.global_mult);
            } else {
                k_eng_gemv_fp4_micro<<<grid, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const uint8_t*>(w.d_s),
                    d_x, d_y, M, w.N, w.K, w.bits, w.global_mult);
            }
            break;
        case MAT_NF4:
#if defined(__CUDACC__)
            if (!e->exact_prefill_parity && M >= 17u && w.gs > 0u && (w.K & 7u) == 0u) {
                bloodengine::spark::gguf_mmq2::launch_int4_nf4_tc_prefill(
                    reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __nv_bfloat16*>(w.d_s),
                    reinterpret_cast<const float*>(w.d_b), d_x, d_y, M, w.N, w.K, w.gs, e->stream, true);
            } else if (M >= 2u && w.gs > 0u && (w.K & 7u) == 0u) {
                bloodengine::spark::gguf_mmq2::launch_nf4_decode_bm8(
                    reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __nv_bfloat16*>(w.d_s),
                    reinterpret_cast<const float*>(w.d_b), d_x, d_y, M, w.N, w.K, w.gs, e->stream, true);
            } else
#endif
            {
                k_eng_gemv_nf4<<<grid, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __nv_bfloat16*>(w.d_s),
                    reinterpret_cast<const float*>(w.d_b), d_x, d_y, M, w.N, w.K, w.gs);
            }
            break;
        default: break;
    }
    e->cur_launches += (w.kind == MAT_JANGT || (w.kind == MAT_JANGH2 && w.had_block == 32u && !x_is_pre_fwht32)) ? 2u : 1u;
    if (add_bias && w.d_bias) {
        size_t tot = static_cast<size_t>(M) * w.N;
        k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(d_y, w.d_bias, M, w.N);
        e->cur_launches++;
    }
}

/* RoCEv2 hidden-state AllReduce: BF16 wire collective on prefill (M >= 17, 2x less wire traffic,
 * deterministic rank-ordered FP32 sum) and exact FP32 on M <= 16 decode/verify for 0-ULP parity. */
static bool roce_allreduce_hidden(be_engine* e, float* d_buf, uint32_t M, uint32_t H) {
    if (e->opts.tp_world_size <= 1u || M == 0u || H == 0u) return true;
    const size_t elems = static_cast<size_t>(M) * H;
    if (e->roce && M >= 17u && e->d_bf16_x && elems <= e->bf16_x_cap) {
        e->bf16_x_last_ptr = nullptr;
        const unsigned blocks = static_cast<unsigned>((elems + 255ULL) / 256ULL);
        k_eng_f32_to_bf16<<<blocks, 256, 0, e->stream>>>(d_buf, e->d_bf16_x, elems);
        if (be_roce_allreduce_bf16(e->roce, e->d_bf16_x, elems, e->stream) == BE_OK) {
            k_eng_bf16_to_f32<<<blocks, 256, 0, e->stream>>>(e->d_bf16_x, d_buf, elems);
            e->cur_launches += 3u;
            return true;
        }
    } else if (e->roce && be_roce_allreduce_f32(e->roce, d_buf, elems, e->stream) == BE_OK) {
        e->cur_launches++;
        return true;
    }
    // Drain outstanding copies before callers release prompt or verification buffers.
    cudaStreamSynchronize(e->stream);
    fprintf(stderr, "Spark TP%u rank %u failed to sum %zu projection values\n",
            e->opts.tp_world_size, e->opts.tp_rank, elems);
    return false;
}

/* ============================================================================
 * 5b. Native 5-Layer DFlash2 Drafter Loader, Tap Commit, & Masked Proposal
 * ============================================================================ */
static bool df2_load(be_engine* e, const std::string& mpath, bool is_gguf, uint64_t& tot_bytes) {
#ifndef BE_HAS_CUBLASLT
    (void)e; (void)mpath; (void)is_gguf; (void)tot_bytes;
    return false;
#else
    if (!e || e->is_bert || e->info.head_dim != 128u) return false;
    const uint32_t ws = std::max(1u, e->opts.tp_world_size);
    const uint32_t rk = e->opts.tp_rank;
    auto file_exists = [](const std::string& p) -> bool {
        struct stat st{};
        return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
    };
    std::string ddir;
    if (e->opts.draft_path && e->opts.draft_path[0]) {
        ddir = e->opts.draft_path;
    } else if (!is_gguf) {
        if (file_exists(mpath + "/dflash2/config.json")) ddir = mpath + "/dflash2";
        else if (file_exists(mpath + "/dflash/config.json")) ddir = mpath + "/dflash";
    }
    if (ddir.empty() || !file_exists(ddir + "/config.json")) return false;

    std::string cfg_txt;
    JVal cj;
    if (!read_file_text(ddir + "/config.json", cfg_txt) || !parse_json(cfg_txt, cj) || cj.kind != JVal::JObj) {
        return false;
    }

    auto& df2 = e->df2;
    df2.destroy();
    const int64_t df_layers = cj.get_i64("num_hidden_layers", 5);
    const int64_t df_hidden = cj.get_i64("hidden_size", e->info.hidden_size);
    const int64_t df_inter  = cj.get_i64("intermediate_size", e->info.intermediate_size);
    const int64_t df_qh     = cj.get_i64("num_attention_heads", 32);
    const int64_t df_kvh    = cj.get_i64("num_key_value_heads", 8);
    const int64_t df_hd     = cj.get_i64("head_dim", 128);
    const int64_t df_vocab  = cj.get_i64("vocab_size", e->info.vocab_size);
    const int64_t df_win    = cj.get_i64("sliding_window", 2048);
    auto bad_df2 = [&](const char* field, int64_t val) {
        fprintf(stderr, "Spark: skipping optional draft, invalid %s (%lld) in %s/config.json\n",
                field, static_cast<long long>(val), ddir.c_str());
        return false;
    };
    if (df_layers <= 0) return bad_df2("num_hidden_layers", df_layers);
    if (df_hidden <= 0) return bad_df2("hidden_size", df_hidden);
    if (df_inter  <= 0) return bad_df2("intermediate_size", df_inter);
    if (df_qh     <= 0) return bad_df2("num_attention_heads", df_qh);
    if (df_kvh    <= 0) return bad_df2("num_key_value_heads", df_kvh);
    if (df_hd     <= 0) return bad_df2("head_dim", df_hd);
    if (df_vocab  <= 0) return bad_df2("vocab_size", df_vocab);
    if (df_win    <= 0) return bad_df2("sliding_window", df_win);

    df2.num_layers     = static_cast<uint32_t>(df_layers);
    df2.hidden_size    = static_cast<uint32_t>(df_hidden);
    df2.inter_size     = static_cast<uint32_t>(df_inter);
    df2.q_heads        = static_cast<uint32_t>(df_qh);
    df2.kv_heads       = static_cast<uint32_t>(df_kvh);
    df2.head_dim       = static_cast<uint32_t>(df_hd);
    df2.vocab_size     = static_cast<uint32_t>(df_vocab);
    df2.sliding_window = static_cast<uint32_t>(df_win);
    df2.rms_eps        = static_cast<float>(cj.get_f64("rms_norm_eps", 1e-5));
    df2.rope_theta     = static_cast<float>(cj.get_f64("rope_theta", 500000.0));
    if (const JVal* rp = cj.get("rope_parameters")) {
        if (rp->has("rope_theta")) df2.rope_theta = static_cast<float>(rp->get_f64("rope_theta", df2.rope_theta));
    }

    df2.block_size        = 16u;
    df2.mask_token_id     = 201818;
    df2.conv_kernel_size  = 0u;
    df2.conv_group_size   = 16u;
    df2.selector_rank     = 0u;
    df2.selector_top_k    = 16u;
    df2.output_mult       = 1.0f;
    df2.final_softcap     = 0.0f;
    df2.softcap_after_corr= false;
    df2.target_layer_ids  = { 1u, 13u, 25u, 37u, 49u };
    if (const JVal* dc = cj.get("dflash_config"); dc && dc->kind == JVal::JObj) {
        const int64_t bs  = dc->get_i64("block_size", 16);
        const int64_t cks = dc->get_i64("conv_kernel_size", 0);
        const int64_t cgs = dc->get_i64("conv_group_size", 16);
        const int64_t sr  = dc->get_i64("selector_rank", 0);
        if (bs < 2) return bad_df2("block_size", bs);
        if (cks < 0) return bad_df2("conv_kernel_size", cks);
        if (cks > 0 && (cgs <= 0 || (df_hidden % cgs) != 0)) return bad_df2("conv_group_size", cgs);
        if (sr < 0) return bad_df2("selector_rank", sr);
        df2.block_size         = static_cast<uint32_t>(bs);
        df2.mask_token_id      = static_cast<int32_t>(dc->get_i64("mask_token_id", 201818));
        df2.conv_kernel_size   = static_cast<uint32_t>(cks);
        df2.conv_group_size    = static_cast<uint32_t>(cgs > 0 ? cgs : 16);
        df2.selector_rank      = static_cast<uint32_t>(sr);
        // The proposal keeps 16 candidates per position, so the selector cannot look at more.
        df2.selector_top_k     = static_cast<uint32_t>(std::clamp<int64_t>(dc->get_i64("selector_top_k", 16), 1, 16));
        df2.output_mult        = static_cast<float>(dc->get_f64("output_multiplier", 1.0));
        df2.final_softcap      = static_cast<float>(dc->get_f64("final_logit_softcapping", 0.0));
        df2.softcap_after_corr = (dc->get_str("selector_softcap_mode", "") == "after_correction");
        if (const JVal* tl = dc->get("target_layer_ids"); tl && tl->kind == JVal::JArr && !tl->arr.empty()) {
            df2.target_layer_ids.clear();
            for (const auto& v : tl->arr) {
                if (v.kind != JVal::JNum || !std::isfinite(v.num) || v.num < 0.0) return bad_df2("target_layer_ids", -1);
                df2.target_layer_ids.push_back(static_cast<uint32_t>(llround(v.num)));
            }
        }
    }

    if (df2.num_layers == 0u || df2.head_dim != 128u ||
        df2.hidden_size != e->info.hidden_size || df2.vocab_size != e->info.vocab_size ||
        df2.q_heads == 0u || df2.kv_heads == 0u || (df2.q_heads % df2.kv_heads) != 0u ||
        (df2.q_heads % ws) != 0u || (df2.inter_size % ws) != 0u ||
        df2.target_layer_ids.empty() || df2.selector_rank > 256u) {
        return false;
    }
    const uint32_t df2_kv_ws   = std::min(ws, df2.kv_heads);
    const uint32_t df2_kv_rank = (rk * df2_kv_ws) / ws;
    if ((df2.kv_heads % df2_kv_ws) != 0u) return false;
    const uint32_t n_taps = static_cast<uint32_t>(df2.target_layer_ids.size());
    if (((n_taps * df2.hidden_size) % ws) != 0u) return false;
    for (uint32_t tid : df2.target_layer_ids) {
        if (tid >= e->info.num_layers) return false;
    }
    // Every open position of a proposal starts from this token's embedding.
    if (df2.mask_token_id < 0 || static_cast<uint32_t>(df2.mask_token_id) >= e->info.vocab_size) {
        fprintf(stderr, "Spark: skipping optional draft, mask_token_id %d is outside the vocabulary of %u\n",
                df2.mask_token_id, e->info.vocab_size);
        return false;
    }
    if (df2.conv_kernel_size > 0u && (df2.conv_group_size == 0u || (df2.hidden_size % df2.conv_group_size) != 0u)) {
        return false;
    }

    TensorStore dts;
    dts.use_dio = (e->opts.use_direct_io != 0);
    if (!dts.index_safetensors_dir(ddir)) return false;

    uint64_t df_bytes = 0;
    const uint32_t H = df2.hidden_size;
    const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
    df2.tp_rank      = rk;
    df2.tp_ws        = ws;
    df2.q_heads_loc  = df2.q_heads / ws;
    df2.kv_heads_loc = df2.kv_heads / df2_kv_ws;
    df2.inter_loc    = df2.inter_size / ws;
    df2.fc_k_loc     = (n_taps * H) / ws;
    df2.vocab_loc    = head.N;

    if (!load_matrix(dts, "fc", H, n_taps * H, (ws > 1u) ? 2 : 0, rk, ws, 0, df2.fc, df_bytes, false) ||
        !load_vec_f32(dts, "hidden_norm.weight", &df2.d_hidden_norm, nullptr, &df_bytes) ||
        !load_vec_f32(dts, "norm.weight", &df2.d_final_norm, nullptr, &df_bytes)) {
        df2.destroy();
        return false;
    }

    df2.has_selector = false;
    if (df2.selector_rank > 0u && dts.has("candidate_selector.predecessor_codebook") &&
        dts.has("candidate_selector.successor_codebook") &&
        has_any_matrix(dts, "candidate_selector.hidden_projection")) {
        if (!load_matrix(dts, "candidate_selector.hidden_projection", df2.selector_rank, H, 0, 0, 1, 0, df2.sel_hidden_proj, df_bytes, false) ||
            !load_vec_bf16(dts, "candidate_selector.predecessor_codebook", &df2.d_pred_cb, &df_bytes) ||
            !load_vec_bf16(dts, "candidate_selector.successor_codebook",   &df2.d_succ_cb, &df_bytes)) {
            df2.destroy();
            return false;
        }
        df2.has_selector = true;
    }

    const uint32_t q_dim  = df2.q_heads * df2.head_dim;
    const uint32_t kv_dim = df2.kv_heads * df2.head_dim;
    const uint32_t conv_out = (df2.conv_kernel_size > 0u)
        ? (2u * df2.conv_kernel_size * (H / df2.conv_group_size)) : 0u;
    const int sh_col = (ws > 1u) ? 1 : 0;
    const int sh_row = (ws > 1u) ? 2 : 0;

    df2.layers.resize(df2.num_layers);
    for (uint32_t li = 0u; li < df2.num_layers; ++li) {
        auto& L = df2.layers[li];
        const std::string p = "layers." + std::to_string(li);
        bool ok = load_vec_f32(dts, p + ".input_layernorm.weight",          &L.d_in_norm,        nullptr, &df_bytes)
               && load_vec_f32(dts, p + ".post_attention_layernorm.weight", &L.d_post_attn_norm, nullptr, &df_bytes)
               && load_vec_f32(dts, p + ".self_attn.q_norm.weight",         &L.d_q_norm,         nullptr, &df_bytes)
               && load_vec_f32(dts, p + ".self_attn.k_norm.weight",         &L.d_k_norm,         nullptr, &df_bytes);
        if (ok && conv_out > 0u && dts.has(p + ".attention_conv.base_kernel")) {
            ok = ok
              && load_vec_bf16(dts, p + ".attention_conv.base_kernel", &L.d_attn_conv_base, &df_bytes)
              && load_matrix(dts, p + ".attention_conv.kernel_projection", conv_out, H, 0, 0, 1, 0, L.attn_conv_proj, df_bytes, false);
        }
        if (ok && conv_out > 0u && dts.has(p + ".mlp_conv.base_kernel")) {
            ok = ok
              && load_vec_bf16(dts, p + ".mlp_conv.base_kernel", &L.d_mlp_conv_base, &df_bytes)
              && load_matrix(dts, p + ".mlp_conv.kernel_projection", conv_out, H, 0, 0, 1, 0, L.mlp_conv_proj, df_bytes, false);
        }
        ok = ok
          && load_matrix(dts, p + ".self_attn.q_proj", q_dim,  H, sh_col, rk, ws, 0, L.q_proj, df_bytes, false)
          && load_matrix(dts, p + ".self_attn.k_proj", kv_dim, H, (df2_kv_ws > 1u) ? 1 : 0, df2_kv_rank, df2_kv_ws, 0, L.k_proj, df_bytes, false)
          && load_matrix(dts, p + ".self_attn.v_proj", kv_dim, H, (df2_kv_ws > 1u) ? 1 : 0, df2_kv_rank, df2_kv_ws, 0, L.v_proj, df_bytes, false)
          && load_matrix(dts, p + ".self_attn.o_proj", H, q_dim,  sh_row, rk, ws, 0, L.o_proj, df_bytes, false)
          && load_matrix(dts, p + ".mlp.gate_proj", df2.inter_size, H, sh_col, rk, ws, 0, L.gate_proj, df_bytes, false)
          && load_matrix(dts, p + ".mlp.up_proj",   df2.inter_size, H, sh_col, rk, ws, 0, L.up_proj,   df_bytes, false)
          && load_matrix(dts, p + ".mlp.down_proj", H, df2.inter_size, sh_row, rk, ws, 0, L.down_proj, df_bytes, false);
        if (!ok) {
            df2.destroy();
            return false;
        }
    }

    if (!df2.alloc_runtime()) {
        df2.destroy();
        return false;
    }
    df2.active_base_vocab = std::min(32768u, df2.vocab_size);
    if (const char* bv = std::getenv("BE_DF2_BASE_VOCAB")) {
        int v = std::atoi(bv);
        if (v > 0) df2.active_base_vocab = std::min(static_cast<uint32_t>(v), df2.vocab_size);
    }
    df2.reset_active_vocab();
    df2.weight_bytes = df_bytes;
    // Ties a saved window to this drafter's config and files. Zero means the files can't be told apart.
    df2.checkpoint = dts.dio.fds.empty() ? 0u : be_ssd_fnv1a_64(cfg_txt.data(), cfg_txt.size());
    for (const auto& entry : dts.dio.fds) {
        struct stat st{};
        if (!entry.second.version || fstat(entry.second.fd, &st) ||
            entry.second.version != DioSliceCache::file_version(st)) { df2.checkpoint = 0u; break; }
        const uint64_t part[] = { be_ssd_fnv1a_64(entry.first.data(), entry.first.size()), entry.second.version };
        df2.checkpoint ^= be_ssd_fnv1a_64(part, sizeof(part));
    }
    dts.dio.drop_page_cache_and_close();
    tot_bytes += df_bytes;
    fprintf(stderr, "[spark_dflash2] loaded %uL tp=%u/%u block=%u taps=%u sel=%u (%u-bit) active_v=%u %.2f GiB from %s\n",
            df2.num_layers, rk, ws, df2.block_size, n_taps, df2.has_selector ? df2.selector_rank : 0u,
            df2.fc.bits, static_cast<uint32_t>(df2.h_active_rows.size()),
            static_cast<double>(df_bytes) / (1024.0 * 1024.0 * 1024.0), ddir.c_str());
    return true;
#endif
}

static void df2_commit_taps(be_engine* e, uint32_t M_taps) {
    if (!e || !e->df2.loaded || M_taps == 0u || !e->df2.d_taps) return;
    auto& df2 = e->df2;
    const uint32_t H = df2.hidden_size;
    const uint32_t tap_w = df2.fc_k_loc;
    const float* src_base = df2.d_taps;

    if (M_taps > df2.sliding_window) {
        const uint32_t drop = M_taps - df2.sliding_window;
        src_base += static_cast<size_t>(drop) * tap_w;
        df2.kv_len += drop;
        M_taps = df2.sliding_window;
    }

    const uint32_t cchunk = e->exact_prefill_parity ? std::min<uint32_t>(df2.commit_chunk, 16u) : df2.commit_chunk;
    for (uint32_t off = 0u; off < M_taps; off += cchunk) {
        const uint32_t n = std::min(cchunk, M_taps - off);
        const float* src = src_base + static_cast<size_t>(off) * tap_w;
#ifdef BE_HAS_CUBLASLT
        e->fp8_pf.invalidate_x_cache();
#endif
        run_linear(e, df2.fc, src, df2.d_h, n, false);
        if (e->roce && df2.tp_ws > 1u) {
            if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
                e->roce, df2.d_h, nullptr, nullptr, nullptr, df2.d_h, nullptr, nullptr,
                n, n, H, 1.0f, df2.rms_eps, df2.rms_eps, 0u, 0u, e->stream), "df2_fc_ar")) return;
            e->cur_launches++;
        }
        k_eng_rmsnorm_rows<<<n, 256, 0, e->stream>>>(df2.d_h, df2.d_hidden_norm, df2.d_x, n, H, df2.rms_eps, 0u);
        e->cur_launches++;
#ifdef BE_HAS_CUBLASLT
        e->fp8_pf.invalidate_x_cache();
#endif
        for (uint32_t li = 0u; li < df2.num_layers; ++li) {
            auto& L = df2.layers[li];
            run_linear(e, L.k_proj, df2.d_x, df2.d_k, n, false);
            run_linear(e, L.v_proj, df2.d_x, df2.d_v, n, false);
            bloodengine::spark::dflash2::k_df2_qknorm_rope_kv_ring<<<dim3(df2.kv_heads_loc, n), 32, 0, e->stream>>>(
                nullptr, df2.d_k, df2.d_v, nullptr, L.d_k_norm, df2.d_inv_freq,
                L.d_k_cache, L.d_v_cache, n, 0u, df2.kv_heads_loc, df2.kv_cap, df2.kv_len, df2.rms_eps);
            e->cur_launches++;
        }
        df2.kv_len += n;
    }
#ifdef BE_HAS_CUBLASLT
    e->fp8_pf.invalidate_x_cache();
#endif
}

static void df2_propose(be_engine* e, int32_t anchor_tok, uint32_t K, std::vector<int32_t>& out_draft) {
    out_draft.clear();
#ifndef BE_HAS_CUBLASLT
    (void)e; (void)anchor_tok; (void)K;
    return;
#else
    if (!e || !e->df2.loaded || K == 0u) return;
    auto& df2 = e->df2;
    const uint32_t max_k = std::min(15u, (df2.block_size > 1u) ? (df2.block_size - 1u) : 15u);
    K = std::min(K, max_k);
    const uint32_t rows = K + 1u;
    const uint32_t H = df2.hidden_size;
    const float attn_scale = 1.0f / sqrtf(static_cast<float>(df2.head_dim));

    df2.note_token(anchor_tok);

    const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
    const bool head_dp4a_aff = (head.kind == MAT_JANG_AFFINE) && !head.d_signs &&
        (head.bits == 4u || head.bits == 6u || head.bits == 8u) &&
        (head.gs == 64u || head.gs == 128u);
    const bool head_dp4a_h2 = dp4a_jangh2_ok(head);
    const bool head_supports_indexed =
        (head.kind == MAT_JANG_AFFINE) ||
        (head.kind == MAT_BF16 && (head.K & 7u) == 0u) ||
        head_dp4a_h2;
    const bool use_indexed = head_supports_indexed && (df2.active_base_vocab < df2.vocab_size);
    uint32_t active_cap = df2.vocab_loc;
    if (use_indexed) {
        const uint32_t cnt = static_cast<uint32_t>(df2.h_active_rows.size());
        /* Round active vocab count up to a deterministic 512-row bucket (max across ranks via shared base + margin) */
        const uint32_t base_bucket = std::min(df2.vocab_loc, ((cnt + 511u) & ~511u));
        active_cap = std::max(base_bucket, 512u);
        if (active_cap > df2.vocab_loc) active_cap = df2.vocab_loc;
        if (e->roce && df2.tp_ws > 1u) {
            /* Synchronize active_cap across all TP ranks (uses max active_cap so graph capture/recapture stays in lockstep!) */
            uint32_t g_cap = std::min(df2.vocab_loc, ((df2.active_base_vocab / df2.tp_ws + 1024u) & ~511u));
            if (cnt > g_cap) g_cap = std::min(df2.vocab_loc, ((cnt + 1023u) & ~511u));
            active_cap = std::max(active_cap, g_cap);
            if (active_cap > df2.vocab_loc) active_cap = df2.vocab_loc;
        }
        if (df2.active_dirty || df2.d_active_count != cnt) {
            df2.d_active_count = cnt;
            if (cnt > 0u) {
                cudaMemcpyAsync(df2.d_active_rows, df2.h_active_rows.data(),
                                static_cast<size_t>(cnt) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, e->stream);
            }
            if (active_cap > cnt) {
                cudaMemsetAsync(df2.d_active_rows + cnt, 0,
                                static_cast<size_t>(active_cap - cnt) * sizeof(int32_t), e->stream);
            }
            df2.active_dirty = false;
        }
    }

    const uint32_t sb = (df2.kv_len < 512u) ? 0u : 1u;
    const uint32_t num_splits = sb ? 8u : 2u;
    const uint32_t b16_ws   = (e->lm_head_sharded_b16 && df2.tp_ws > 1u) ? df2.tp_ws   : 1u;
    const uint32_t b16_rank = (e->lm_head_sharded_b16 && df2.tp_ws > 1u) ? df2.tp_rank : 0u;
    const float pre_cap = df2.softcap_after_corr ? 0.0f : df2.final_softcap;

    df2.h_ids_pin[0] = anchor_tok;
    for (uint32_t r = 1u; r < rows; ++r) df2.h_ids_pin[r] = df2.mask_token_id;
    df2.h_meta_pin[0] = df2.kv_len;
    df2.h_meta_pin[1] = static_cast<uint32_t>(anchor_tok);
    df2.h_meta_pin[2] = df2.d_active_count;

    auto emit_df2_body = [&](bool for_graph) {
        const uint32_t* d_kv_ptr  = for_graph ? df2.d_kv_len_dev       : nullptr;
        const int32_t*  d_anc_ptr = for_graph ? df2.d_anchor_dev       : nullptr;
        const uint32_t* d_cnt_ptr = for_graph ? df2.d_active_count_dev : nullptr;
        const uint32_t  eff_cap   = use_indexed ? (for_graph ? active_cap : df2.d_active_count) : df2.vocab_loc;

        /* Shared target embedding + optional Prism Hadamard + optional weightless embed RMSNorm */
        if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
            k_eng_embed_affine<<<dim3((H + 255u) / 256u, rows), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
                reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
                df2.d_ids, df2.d_h, rows, H, e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
            k_eng_embed_fp4_micro<<<dim3((H + 255u) / 256u, rows), 256, 0, e->stream>>>(
                reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
                reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
                df2.d_ids, df2.d_h, rows, H, e->embed_tokens.bits, e->embed_tokens.global_mult, e->embed_scale);
        } else if (e->embed_tokens.kind == MAT_GGUF_Q4_0 || e->embed_tokens.kind == MAT_GGUF_Q8_0) {
            k_eng_embed_dense<<<dim3((H + 255u) / 256u, rows), 256, 0, e->stream>>>(
                e->embed_tokens.d_w, df2.d_ids, df2.d_h, rows, H, 0u, e->embed_scale);
        } else {
            uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
            k_eng_embed_dense<<<dim3((H + 255u) / 256u, rows), 256, 0, e->stream>>>(
                e->embed_tokens.d_w, df2.d_ids, df2.d_h, rows, H, dt, e->embed_scale);
        }
        e->cur_launches++;
        if (e->embed_tokens.d_signs != nullptr && e->embed_tokens.had_block >= 64u && (H % e->embed_tokens.had_block) == 0u) {
            k_eng_prism_fwht_rows<<<dim3(H / e->embed_tokens.had_block, rows), 256, 0, e->stream>>>(
                df2.d_h, e->embed_tokens.d_signs, df2.d_h, rows, H, e->embed_tokens.had_block, 1u);
            e->cur_launches++;
        }
        if (e->embed_rmsnorm) {
            k_eng_rmsnorm_rows<<<rows, 256, 0, e->stream>>>(df2.d_h, nullptr, df2.d_h, rows, H, e->rms_eps, 0u);
            e->cur_launches++;
        }

        k_eng_rmsnorm_rows<<<rows, 256, 0, e->stream>>>(df2.d_h, df2.layers[0].d_in_norm, df2.d_x, rows, H, df2.rms_eps, 0u);
        e->cur_launches++;

        for (uint32_t li = 0u; li < df2.num_layers; ++li) {
            auto& L = df2.layers[li];

            const float* attn_in = df2.d_x;
            if (L.d_attn_conv_base && L.attn_conv_proj.kind != MAT_NONE && df2.conv_kernel_size > 0u) {
                run_linear(e, L.attn_conv_proj, df2.d_x, df2.d_delta, rows, false);
                bloodengine::spark::dflash2::k_df2_grouped_conv0_f32<<<dim3((H + 255u) / 256u, rows), 256, 0, e->stream>>>(
                    df2.d_x, df2.d_delta, L.d_attn_conv_base, df2.d_prep,
                    rows, H, df2.conv_kernel_size, df2.conv_group_size);
                e->cur_launches++;
                attn_in = df2.d_prep;
            }

            const bool df2_qkv_fused = (rows <= 16u) && e->d_xq8 && (H <= e->xq8_max_k) &&
                dp4a_affine_ok(L.q_proj) && dp4a_affine_ok(L.k_proj) && dp4a_affine_ok(L.v_proj) &&
                (L.q_proj.gs == 64u || L.q_proj.gs == 128u) && L.k_proj.gs == L.q_proj.gs && L.v_proj.gs == L.q_proj.gs &&
                (L.q_proj.bits == 4u || L.q_proj.bits == 6u || L.q_proj.bits == 8u) &&
                (L.k_proj.bits == 4u || L.k_proj.bits == 6u || L.k_proj.bits == 8u) &&
                (L.v_proj.bits == 4u || L.v_proj.bits == 6u || L.v_proj.bits == 8u) &&
                !L.q_proj.d_bias && !L.k_proj.d_bias && !L.v_proj.d_bias;
            if (df2_qkv_fused) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    attn_in, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, rows, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                    reinterpret_cast<const uint32_t*>(L.q_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.q_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.q_proj.d_b), df2.d_q, L.q_proj.N, L.q_proj.bits, L.q_proj.wpr,
                    reinterpret_cast<const uint32_t*>(L.k_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.k_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.k_proj.d_b), df2.d_k, L.k_proj.N, L.k_proj.bits, L.k_proj.wpr,
                    reinterpret_cast<const uint32_t*>(L.v_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.v_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.v_proj.d_b), df2.d_v, L.v_proj.N, L.v_proj.bits, L.v_proj.wpr,
                    nullptr, nullptr, nullptr, nullptr, 0u, 4u, 0u,
                    e->d_xq8, e->d_xsc, e->d_xsum, rows, H, L.q_proj.gs, e->stream, true);
                e->cur_launches += 2u;
            } else {
                run_linear(e, L.q_proj, attn_in, df2.d_q, rows, false);
                run_linear(e, L.k_proj, attn_in, df2.d_k, rows, false);
                run_linear(e, L.v_proj, attn_in, df2.d_v, rows, false);
            }

            bloodengine::spark::dflash2::k_df2_qknorm_rope_kv_ring<<<dim3(df2.q_heads_loc + df2.kv_heads_loc, rows), 32, 0, e->stream>>>(
                df2.d_q, df2.d_k, df2.d_v, L.d_q_norm, L.d_k_norm, df2.d_inv_freq,
                L.d_k_cache, L.d_v_cache, rows, df2.q_heads_loc, df2.kv_heads_loc, df2.kv_cap, df2.kv_len, df2.rms_eps, d_kv_ptr);
            e->cur_launches++;

            bloodengine::spark::dflash2::k_df2_noncausal_splitkv_part_d128<<<dim3(num_splits, df2.kv_heads_loc, (rows + 1u) >> 1u), 256, 0, e->stream>>>(
                df2.d_q, L.d_k_cache, L.d_v_cache, df2.d_split_buf,
                rows, df2.q_heads_loc, df2.kv_heads_loc, df2.kv_cap,
                df2.kv_len, df2.sliding_window, attn_scale, num_splits, d_kv_ptr);
            bloodengine::spark::prefill::k_mega_sdpa_splitkv_merge<<<(rows * df2.q_heads_loc + 7u) >> 3u, 256, 0, e->stream>>>(
                df2.d_split_buf, nullptr, df2.d_attn, rows, df2.q_heads_loc, df2.head_dim, num_splits);
            e->cur_launches += 2u;

            run_linear(e, L.o_proj, df2.d_attn, df2.d_y, rows, false);
            if (e->roce && df2.tp_ws > 1u) {
                if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
                    e->roce, df2.d_y, nullptr, nullptr, nullptr, df2.d_y, nullptr, nullptr,
                    rows, rows, H, 1.0f, df2.rms_eps, df2.rms_eps, 0u, 0u, e->stream), "df2_o_ar")) return;
                e->cur_launches++;
            }
            bloodengine::spark::dflash2::k_df2_grouped_conv1_add_rmsnorm_f32<<<rows, 256, 0, e->stream>>>(
                df2.d_h, df2.d_y,
                L.d_attn_conv_base ? df2.d_delta : nullptr,
                L.d_attn_conv_base,
                L.d_post_attn_norm, df2.d_x,
                rows, H, df2.conv_kernel_size, df2.conv_group_size, df2.rms_eps, 0u);
            e->cur_launches++;

            const float* mlp_in = df2.d_x;
            if (L.d_mlp_conv_base && L.mlp_conv_proj.kind != MAT_NONE && df2.conv_kernel_size > 0u) {
                run_linear(e, L.mlp_conv_proj, df2.d_x, df2.d_delta, rows, false);
                bloodengine::spark::dflash2::k_df2_grouped_conv0_f32<<<dim3((H + 255u) / 256u, rows), 256, 0, e->stream>>>(
                    df2.d_x, df2.d_delta, L.d_mlp_conv_base, df2.d_prep,
                    rows, H, df2.conv_kernel_size, df2.conv_group_size);
                e->cur_launches++;
                mlp_in = df2.d_prep;
            }

            if (rows <= 16u && e->d_xq8 && e->d_act_q8 && H <= e->xq8_max_k && L.gate_proj.N <= e->act_q8_max_k &&
                dp4a_affine_ok(L.gate_proj) && dp4a_affine_ok(L.up_proj) &&
                L.gate_proj.gs == L.up_proj.gs && L.gate_proj.N == L.up_proj.N &&
                dp4a_gu_pair_ok(L.gate_proj, L.up_proj) && !L.gate_proj.d_bias && !L.up_proj.d_bias) {
                const bool dn_dp4a = dp4a_affine_ok(L.down_proj) && !L.down_proj.d_bias;
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    mlp_in, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, rows, H, 1e-6f, 0u, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_affine_fused_gu_swiglu_g64(
                    reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_b),
                    reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_b),
                    e->d_xq8, e->d_xsc, e->d_xsum,
                    dn_dp4a ? nullptr : df2.d_act,
                    dn_dp4a ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                    rows, L.gate_proj.N, L.gate_proj.K, L.gate_proj.bits, L.up_proj.bits,
                    L.gate_proj.gs, L.gate_proj.wpr, L.up_proj.wpr, 0u, 10.0f, e->stream, true);
                e->cur_launches += 2u;
                if (dn_dp4a) {
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.down_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_b),
                        e->d_act_q8, e->d_act_sc, e->d_act_sum, df2.d_y,
                        rows, L.down_proj.N, L.down_proj.K, L.down_proj.bits, L.down_proj.gs, L.down_proj.wpr, e->stream, true);
                    e->cur_launches++;
                } else {
                    run_linear(e, L.down_proj, df2.d_act, df2.d_y, rows, false);
                }
            } else {
                run_linear(e, L.gate_proj, mlp_in, df2.d_gate, rows, false);
                run_linear(e, L.up_proj,   mlp_in, df2.d_up,   rows, false);
                const size_t mid = static_cast<size_t>(rows) * df2.inter_loc;
                k_eng_mlp_act_f32<<<static_cast<unsigned>((mid + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    df2.d_gate, df2.d_up, df2.d_act, mid, 0u, 10.0f);
                e->cur_launches++;
                run_linear(e, L.down_proj, df2.d_act, df2.d_y, rows, false);
            }
            if (e->roce && df2.tp_ws > 1u) {
                if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
                    e->roce, df2.d_y, nullptr, nullptr, nullptr, df2.d_y, nullptr, nullptr,
                    rows, rows, H, 1.0f, df2.rms_eps, df2.rms_eps, 0u, 0u, e->stream), "df2_down_ar")) return;
                e->cur_launches++;
            }

            const bool is_last = (li + 1u == df2.num_layers);
            const float* next_nw = is_last ? df2.d_final_norm : df2.layers[li + 1u].d_in_norm;
            bloodengine::spark::dflash2::k_df2_grouped_conv1_add_rmsnorm_f32<<<rows, 256, 0, e->stream>>>(
                df2.d_h, df2.d_y,
                L.d_mlp_conv_base ? df2.d_delta : nullptr,
                L.d_mlp_conv_base,
                next_nw, df2.d_x,
                rows, H, df2.conv_kernel_size, df2.conv_group_size, df2.rms_eps,
                is_last ? 1u : 0u);
            e->cur_launches++;
        }

        if (df2.has_selector && df2.sel_hidden_proj.kind != MAT_NONE) {
            run_linear(e, df2.sel_hidden_proj, df2.d_x, df2.d_sel_h, K, false);
        }

        if (use_indexed && eff_cap > 0u) {
            const float* lm_x = df2.d_x;
            if (head.d_signs != nullptr && head.kind != MAT_JANGT && head.had_block >= 64u && (head.K % head.had_block) == 0u) {
                k_eng_prism_fwht_rows<<<dim3(head.K / head.had_block, K), 256, 0, e->stream>>>(
                    lm_x, head.d_signs, e->d_xhad, K, head.K, head.had_block, 0u);
                e->cur_launches++;
                lm_x = e->d_xhad;
            }
            if (e->d_xq8 && head.K <= e->xq8_max_k && head_dp4a_aff) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    lm_x, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, K, head.K, 1e-6f, 0u, 0u, 0u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_indexed_lm_head_g64(
                    reinterpret_cast<const uint32_t*>(head.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(head.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(head.d_b),
                    df2.d_active_rows, e->d_xq8, e->d_xsc, e->d_xsum, df2.d_logits,
                    K, eff_cap, head.K, head.bits, head.gs, head.wpr,
                    df2.output_mult, pre_cap, e->stream, true);
                e->cur_launches += 2u;
            } else if (e->d_xq8 && head.K <= e->xq8_max_k && head_dp4a_h2) {
                bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                    lm_x, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, K, head.K, 1e-6f, 0u, 0u, 1u, e->stream, true);
                bloodengine::spark::dp4a::launch_dp4a_indexed_lm_head_g64(
                    reinterpret_cast<const uint32_t*>(head.d_w),
                    reinterpret_cast<const __half*>(head.d_s),
                    df2.d_active_rows, e->d_xq8, e->d_xsc, df2.d_logits,
                    K, eff_cap, head.K, head.wpr,
                    df2.output_mult, pre_cap, e->stream, true);
                e->cur_launches += 2u;
            } else if (head.kind == MAT_JANG_AFFINE) {
                const uint32_t g_idx = (eff_cap + 7u) >> 3u;
                bloodengine::spark::dflash2::k_df2_indexed_lm_head_affine_bm16<<<g_idx, 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(head.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(head.d_s),
                    reinterpret_cast<const __nv_bfloat16*>(head.d_b),
                    df2.d_active_rows, lm_x, df2.d_logits,
                    K, eff_cap, head.K, head.bits, head.gs, head.wpr,
                    df2.output_mult, pre_cap);
                e->cur_launches++;
            } else if (head.kind == MAT_BF16) {
                const uint32_t g_idx = (eff_cap + 7u) >> 3u;
                bloodengine::spark::dflash2::k_df2_indexed_lm_head_bf16_bm16<<<g_idx, 256, 0, e->stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(head.d_w),
                    df2.d_active_rows, lm_x, df2.d_logits,
                    K, eff_cap, head.K, df2.output_mult, pre_cap);
                e->cur_launches++;
            } else {
                const uint32_t g_idx = (eff_cap + 7u) >> 3u;
                k_eng_fwht32_rows<<<dim3(head.K >> 5u, K), 32, 0, e->stream>>>(lm_x, e->d_xhad, K, head.K);
                bloodengine::spark::dflash2::k_df2_indexed_lm_head_jangh2_bm16<<<g_idx, 256, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(head.d_w),
                    reinterpret_cast<const __half*>(head.d_s),
                    df2.d_active_rows, e->d_xhad, df2.d_logits,
                    K, eff_cap, head.K, head.wpr, df2.output_mult, pre_cap);
                e->cur_launches += 2u;
            }
            bloodengine::spark::dflash2::k_df2_extract_top16<<<K, 256, 0, e->stream>>>(
                df2.d_logits, df2.d_active_rows, df2.d_top16, K, eff_cap, b16_rank, b16_ws,
                eff_cap, d_cnt_ptr);
            e->cur_launches++;
        } else {
            run_linear(e, head, df2.d_x, df2.d_logits, K, false);
            if (df2.output_mult != 1.0f || pre_cap > 0.0f) {
                const size_t tot_v = static_cast<size_t>(K) * df2.vocab_loc;
                k_eng_final_logits_post<<<static_cast<unsigned>((tot_v + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                    df2.d_logits, static_cast<uint32_t>(tot_v), df2.output_mult, pre_cap);
                e->cur_launches++;
            }
            bloodengine::spark::dflash2::k_df2_extract_top16<<<K, 256, 0, e->stream>>>(
                df2.d_logits, nullptr, df2.d_top16, K, df2.vocab_loc, b16_rank, b16_ws);
            e->cur_launches++;
        }

        const bloodengine::spark::dflash2::Df2TopKCand* top16_final = df2.d_top16;
        if (e->roce && b16_ws > 1u) {
            if (!check_roce_rc(e, be_roce_allgather_u64_ring(
                e->roce, reinterpret_cast<const uint64_t*>(df2.d_top16),
                reinterpret_cast<uint64_t*>(df2.d_top16_all), K * 16u, e->stream), "df2_top16_ag")) return;
            bloodengine::spark::dflash2::k_df2_merge_top16_ranks<<<K, 64, 0, e->stream>>>(
                df2.d_top16_all, df2.d_top16_mrg, K, b16_ws);
            e->cur_launches += 2u;
            top16_final = df2.d_top16_mrg;
        }

        bloodengine::spark::dflash2::k_df2_markov_select_greedy<<<1, 256, 0, e->stream>>>(
            top16_final,
            df2.has_selector ? df2.d_sel_h : nullptr,
            df2.has_selector ? df2.d_pred_cb : nullptr,
            df2.has_selector ? df2.d_succ_cb : nullptr,
            anchor_tok, K, df2.selector_rank, df2.selector_top_k,
            df2.final_softcap, df2.softcap_after_corr ? 1u : 0u,
            df2.d_out_ids, d_anc_ptr);
        e->cur_launches++;
    };

    const bool can_pgraph = (e->opts.use_cuda_graph != 0) && !e->prof_enabled && (K >= 1u && K <= 15u);
    if (can_pgraph) {
        if (df2.propose_graph_ready[K][sb] && use_indexed && df2.propose_graph_cap[K][sb] != active_cap) {
            cudaGraphExecDestroy(df2.propose_execs[K][sb]);
            cudaGraphDestroy(df2.propose_graphs[K][sb]);
            df2.propose_graph_ready[K][sb] = false;
            df2.propose_graph_cap[K][sb]   = 0u;
        }
        cudaMemcpyAsync(df2.d_ids,              df2.h_ids_pin,     rows * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(df2.d_kv_len_dev,       &df2.h_meta_pin[0], sizeof(uint32_t),      cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(df2.d_anchor_dev,       &df2.h_meta_pin[1], sizeof(int32_t),       cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(df2.d_active_count_dev, &df2.h_meta_pin[2], sizeof(uint32_t),      cudaMemcpyHostToDevice, e->stream);
        if (!df2.propose_graph_ready[K][sb]) {
            cudaStreamSynchronize(e->stream);
            const auto tg0 = std::chrono::steady_clock::now();
            const uint64_t l0 = e->cur_launches;
            if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                emit_df2_body(true);
                if (cudaStreamEndCapture(e->stream, &df2.propose_graphs[K][sb]) == cudaSuccess &&
                    cudaGraphInstantiate(&df2.propose_execs[K][sb], df2.propose_graphs[K][sb], nullptr, nullptr, 0) == cudaSuccess) {
                    df2.propose_graph_launches[K][sb] = e->cur_launches - l0;
                    df2.propose_graph_cap[K][sb]      = use_indexed ? active_cap : df2.vocab_loc;
                    df2.propose_graph_ready[K][sb]    = true;
                }
            }
            e->cur_launches = l0;
            e->graph_record_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
        }
        if (df2.propose_graph_ready[K][sb]) {
            cudaGraphLaunch(df2.propose_execs[K][sb], e->stream);
            e->cur_launches += df2.propose_graph_launches[K][sb];
        } else {
            emit_df2_body(false);
        }
    } else {
        cudaMemcpyAsync(df2.d_ids, df2.h_ids_pin, rows * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        emit_df2_body(false);
    }

    cudaMemcpyAsync(df2.h_out_pin, df2.d_out_ids, K * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    cudaStreamSynchronize(e->stream);
    if (!check_roce_synced(e, "df2_propose_sync")) {
        out_draft.clear();
        return;
    }
    out_draft.assign(df2.h_out_pin, df2.h_out_pin + K);
#endif
}

/* Shared 0-ULP Certified Shortlist / Full-Vocab LM-Head Argmax (W in [1..16], TP=1..4, CUDA-Graph safe!) */
static void run_lm_head_argmax(be_engine* e, const float* head_in, uint32_t W) {
    if (e->cert_head_ready && !e->need_all_logits && W >= 1u && W <= 16u) {
        if (e->lm_head_sharded_b16 && e->roce && e->opts.tp_world_size > 1u) {
            e->cert_head.run_argmax_sharded_b16(
                head_in, W, e->opts.tp_rank, e->opts.tp_world_size, e->d_argmax_pairs, e->stream);
            if (!check_roce_rc(e, be_roce_argmax_allgather_u64(e->roce, e->d_argmax_pairs, e->d_argmax, W, e->stream), "cert_argmax")) return;
            e->cur_launches += 6u;
        } else {
            e->cert_head.run_argmax(head_in, W, e->d_argmax, e->stream);
            e->cur_launches += 5u;
        }
        return;
    }
    const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
    const uint32_t v_loc = head.N;
    run_linear(e, head, head_in, e->d_logits, W, false);
    if (e->output_mult != 1.0f || e->final_softcap > 0.0f) {
        const size_t tot_v = static_cast<size_t>(W) * v_loc;
        k_eng_final_logits_post<<<static_cast<unsigned>((tot_v + 255ULL) / 256ULL), 256, 0, e->stream>>>(
            e->d_logits, static_cast<uint32_t>(tot_v), e->output_mult, e->final_softcap);
        e->cur_launches++;
    }
    if (e->lm_head_sharded_b16 && e->roce && e->opts.tp_world_size > 1u) {
        k_eng_argmax_sharded_b16_u64<<<W, 256, 0, e->stream>>>(
            e->d_logits, W, v_loc, e->opts.tp_rank, e->opts.tp_world_size, e->d_argmax_pairs);
        if (!check_roce_rc(e, be_roce_argmax_allgather_u64(e->roce, e->d_argmax_pairs, e->d_argmax, W, e->stream), "lm_argmax")) return;
        e->cur_launches += 2u;
    } else if (W == 1u) {
        k_eng_argmax_f32<<<1, 256, 0, e->stream>>>(e->d_logits, v_loc, e->d_argmax);
        e->cur_launches++;
    } else {
        k_eng_argmax_rows_f32<<<W, 256, 0, e->stream>>>(e->d_logits, W, v_loc, e->d_argmax);
        e->cur_launches++;
    }
}

/* ============================================================================
 * 6. Causal Forward Step (Supports ALL Families, KV Modes, CUDA Graph, & TP=2!)
 * ============================================================================ */
/* Unified On-GPU Certified Sampler & Leviathan Sampled-MTP Helpers:
 *   Routes all eligible T > 0 / top_k / top_p / min_p / penalty / FSM
 *   requests through 4-kernel (or 6-kernel with penalties) SparkCertifiedSampler
 *   with 4-byte d_tok_out D2H when logprobs aren't requested! */
static inline bool spark_cert_sampler_enabled() noexcept {
    static const bool en = []() {
        const char* v = std::getenv("BE_CERT_SAMPLER");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return en;
}

static inline bool spark_sampled_mtp_eligible(const be_sampling_desc_v2_t* desc) noexcept {
    if (!desc) return false;
    if (bloodengine::spark::sampling::sampling_is_unconstrained_greedy(desc)) return false;
    if (!bloodengine::spark::sampling::samp_is_finite_f32(desc->temperature) || desc->temperature <= 0.0f) return false;
    if (desc->top_k == 1u) return false;
    if (bloodengine::spark::sampling::samp_is_finite_f32(desc->top_a) && desc->top_a > 0.0f) return false;
    if (desc->want_logprobs != 0u || desc->top_logprobs > 0u) return false;
    if (desc->fsm_bitmask_words > 0u && desc->fsm_bitmask_ptr != 0ULL) return false;
    return true;
}

#if defined(__CUDACC__)
static inline bool spark_prepare_penalized_logits_gpu(
    be_engine* e,
    const float* d_src_logits,
    uint32_t vocab_size,
    const be_sampling_desc_v2_t* desc,
    const int32_t* fallback_gen_hist,
    uint32_t fallback_gen_len,
    float* d_dst_override,
    const float** out_d_logits,
    const uint32_t** out_d_fsm,
    uint32_t* out_fsm_words,
    bool enable_pdl = true)
{
    using namespace bloodengine::spark::sampling;
    if (!e || !d_src_logits || vocab_size == 0u || !out_d_logits) return false;

    auto& ws = e->gpu_sampler;
    const SparkGpuSampleParams p = make_sample_params(vocab_size, desc, 0ULL);

    const uint32_t* h_fsm = (desc && desc->fsm_bitmask_ptr != 0ULL && desc->fsm_bitmask_words > 0u)
        ? reinterpret_cast<const uint32_t*>(static_cast<uintptr_t>(desc->fsm_bitmask_ptr))
        : nullptr;
    const uint32_t fsm_words = h_fsm ? std::min<uint32_t>(desc->fsm_bitmask_words, (vocab_size + 31u) >> 5u) : 0u;

    const int32_t* h_hist = (desc && desc->gen_history_ptr != 0ULL && desc->gen_history_len > 0u)
        ? reinterpret_cast<const int32_t*>(static_cast<uintptr_t>(desc->gen_history_ptr))
        : fallback_gen_hist;
    const uint32_t hist_len = (desc && desc->gen_history_ptr != 0ULL && desc->gen_history_len > 0u)
        ? desc->gen_history_len
        : fallback_gen_len;
    const bool need_hist = (h_hist != nullptr && hist_len > 0u) &&
                           ((p.repetition_penalty != 1.0f && p.repetition_penalty > 0.0f) ||
                            p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f);

    const be_logit_bias_entry_v2_t* raw_biases =
        (desc && desc->logit_bias_ptr != 0ULL && desc->logit_bias_len > 0u)
        ? reinterpret_cast<const be_logit_bias_entry_v2_t*>(static_cast<uintptr_t>(desc->logit_bias_ptr))
        : nullptr;
    canonicalize_logit_biases(raw_biases, raw_biases ? desc->logit_bias_len : 0u, vocab_size, ws.host_bias_scratch);
    const uint32_t bias_len = static_cast<uint32_t>(ws.host_bias_scratch.size());
    const bool need_mod = need_hist || (bias_len > 0u);

    if (h_fsm || need_mod || d_dst_override != nullptr) {
        if (!ws.ensure(vocab_size, fsm_words, need_hist ? hist_len : 0u, bias_len, e->stream)) return false;
    }
    if (h_fsm && fsm_words > 0u) {
        if (cudaMemcpyAsync(ws.d_fsm_bitmask, h_fsm, static_cast<size_t>(fsm_words) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
            return false;
        }
    }
    if (out_d_fsm)     *out_d_fsm     = (h_fsm && fsm_words > 0u) ? ws.d_fsm_bitmask : nullptr;
    if (out_fsm_words) *out_fsm_words = (h_fsm && fsm_words > 0u) ? fsm_words : 0u;

    if (!need_mod) {
        if (d_dst_override != nullptr && d_dst_override != d_src_logits) {
            if (cudaMemcpyAsync(d_dst_override, d_src_logits, static_cast<size_t>(vocab_size) * sizeof(float),
                                cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                return false;
            }
            *out_d_logits = d_dst_override;
        } else {
            *out_d_logits = d_src_logits;
        }
        return true;
    }

    if (need_hist) {
        if (cudaMemcpyAsync(ws.d_gen_history, h_hist, static_cast<size_t>(hist_len) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
            return false;
        }
    }
    if (bias_len > 0u) {
        if (cudaMemcpyAsync(ws.d_biases, ws.host_bias_scratch.data(),
                            static_cast<size_t>(bias_len) * sizeof(be_logit_bias_entry_v2_t),
                            cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
            return false;
        }
    }

    float* d_work = d_dst_override ? d_dst_override : ws.d_work_logits;
    const uint32_t copy_ctas = std::min<uint32_t>(128u, std::max<uint32_t>(1u, (vocab_size + 1023u) >> 10u));
    if (samp_launch_pdl(
            e->stream, dim3(copy_ctas), dim3(256u), enable_pdl, k_spark_samp_copy_mask,
            d_src_logits, (h_fsm && fsm_words > 0u) ? ws.d_fsm_bitmask : static_cast<const uint32_t*>(nullptr),
            d_work, ws.d_unmasked_max_val, ws.d_unmasked_max_id, vocab_size, fsm_words) != cudaSuccess) {
        return false;
    }
    if (samp_launch_pdl(
            e->stream, dim3(1u), dim3(256u), enable_pdl, k_spark_samp_penalties_bias,
            d_work, ws.d_gen_counts,
            need_hist ? ws.d_gen_history : static_cast<const int32_t*>(nullptr), need_hist ? hist_len : 0u,
            p.repetition_penalty, p.frequency_penalty, p.presence_penalty,
            (bias_len > 0u) ? ws.d_biases : static_cast<const be_logit_bias_entry_v2_t*>(nullptr), bias_len,
            (h_fsm && fsm_words > 0u) ? ws.d_fsm_bitmask : static_cast<const uint32_t*>(nullptr), fsm_words, vocab_size) != cudaSuccess) {
        return false;
    }
    *out_d_logits = d_work;
    return true;
}

static inline cudaError_t spark_enqueue_gpu_sample(
    be_engine* e,
    const float* d_src_logits,
    uint32_t vocab_size,
    const be_sampling_desc_v2_t* desc,
    const int32_t* fallback_gen_hist,
    uint32_t fallback_gen_len,
    uint64_t step_pos,
    bloodengine::spark::sampling::SparkGpuSampleResult* out_res,
    bool sync_out,
    bool enable_pdl,
    const int32_t** out_d_tok_ptr = nullptr,
    const float** out_d_lp_ptr = nullptr,
    const be_token_logprob_v2_t** out_d_top_ptr = nullptr)
{
    using namespace bloodengine::spark::sampling;
    using namespace bloodengine::spark::certified_sampler;
    static_assert(sizeof(BeTopLogprob) == sizeof(be_token_logprob_v2_t), "top_logprob POD layout must match");

    const SparkGpuSampleParams p = make_sample_params(vocab_size, desc, step_pos);
    const bool use_cert = spark_cert_sampler_enabled() && (p.top_a <= 0.0f);
    if (!use_cert) {
        const cudaError_t rc = e->fast_sampler.enqueue_sample(
            e->gpu_sampler, d_src_logits, vocab_size, desc,
            fallback_gen_hist, fallback_gen_len, step_pos,
            e->stream, out_res, sync_out, enable_pdl);
        if (rc == cudaSuccess) {
            if (out_d_tok_ptr) *out_d_tok_ptr = &e->gpu_sampler.d_result->sampled_token_id;
            if (out_d_lp_ptr)  *out_d_lp_ptr  = &e->gpu_sampler.d_result->sampled_logprob;
            if (out_d_top_ptr) *out_d_top_ptr = e->gpu_sampler.d_result->top_logprobs;
        }
        return rc;
    }

    const float*    d_eff_logits = nullptr;
    const uint32_t* d_fsm        = nullptr;
    uint32_t        fsm_words    = 0u;
    if (!spark_prepare_penalized_logits_gpu(
            e, d_src_logits, vocab_size, desc, fallback_gen_hist, fallback_gen_len,
            nullptr, &d_eff_logits, &d_fsm, &fsm_words, enable_pdl)) {
        return cudaErrorMemoryAllocation;
    }

    CertSampleConfig ccfg{};
    ccfg.vocab_size     = vocab_size;
    ccfg.fsm_words      = fsm_words;
    ccfg.temperature    = p.temperature;
    ccfg.top_p          = p.top_p;
    ccfg.top_k          = p.top_k;
    ccfg.min_p          = p.min_p;
    ccfg.top_logprobs_k = p.top_logprobs;
    ccfg.vocab_offset   = 0u;
    ccfg.seed           = p.rng_seed;
    ccfg.req_id         = 0ULL;
    ccfg.token_pos      = step_pos;

    const bool want_lp = (p.want_logprobs != 0u || p.top_logprobs > 0u);
    const cudaError_t err = e->cert_sampler.enqueue_sample(
        d_eff_logits, d_fsm, ccfg, e->stream, nullptr, /*sync_stream=*/false, enable_pdl);
    if (err != cudaSuccess) return err;

    if (out_d_tok_ptr) *out_d_tok_ptr = &e->cert_sampler.d_result->sampled_token_id;
    if (out_d_lp_ptr)  *out_d_lp_ptr  = &e->cert_sampler.d_result->sampled_logprob;
    if (out_d_top_ptr) *out_d_top_ptr = reinterpret_cast<const be_token_logprob_v2_t*>(e->cert_sampler.d_result->top_logprobs);

    if (sync_out && out_res != nullptr) {
        if (!want_lp) {
            /* Ultra-lean 4-byte D2H path (0 extra logprobs bytes copied!) */
            cudaError_t cerr = cudaMemcpyAsync(
                &e->cert_sampler.h_result_pin->sampled_token_id,
                &e->cert_sampler.d_result->sampled_token_id,
                sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
            if (cerr != cudaSuccess) return cerr;
            cerr = cudaStreamSynchronize(e->stream);
            if (cerr != cudaSuccess) return cerr;
            std::memset(out_res, 0, sizeof(*out_res));
            out_res->sampled_token_id     = e->cert_sampler.h_result_pin->sampled_token_id;
            out_res->sampled_logprob      = 0.0f;
            out_res->top_count            = 0u;
            out_res->surviving_candidates = 1u;
        } else {
            cudaError_t cerr = cudaMemcpyAsync(
                e->cert_sampler.h_result_pin, e->cert_sampler.d_result,
                sizeof(CertSampleResult), cudaMemcpyDeviceToHost, e->stream);
            if (cerr != cudaSuccess) return cerr;
            cerr = cudaStreamSynchronize(e->stream);
            if (cerr != cudaSuccess) return cerr;
            const CertSampleResult& cr = *e->cert_sampler.h_result_pin;
            std::memset(out_res, 0, sizeof(*out_res));
            out_res->sampled_token_id     = cr.sampled_token_id;
            out_res->sampled_logprob      = cr.sampled_logprob;
            out_res->top_count            = std::min<uint32_t>(cr.top_count, kSparkSampMaxTopLogprobs);
            out_res->surviving_candidates = cr.surviving_count;
            for (uint32_t r = 0u; r < out_res->top_count; ++r) {
                out_res->top_logprobs[r].token_id = cr.top_logprobs[r].token_id;
                out_res->top_logprobs[r].logprob  = cr.top_logprobs[r].logprob;
            }
        }
    }
    return cudaSuccess;
}
#endif
static inline bool launch_gguf_dp4a_linear(
    be_engine* e, const BeMatrix& w,
    const int8_t* x_q8, const float* x_sc, const float* x_sum,
    float* d_y, uint32_t M, bool add_bias = true)
{
    if (!gguf_dp4a_ok(w)) return false;
    switch (w.kind) {
        case MAT_GGUF_Q2_K:
            bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q2_k(w.d_w, x_q8, x_sc, x_sum, d_y, M, w.N, w.K, e->stream, true);
            break;
        case MAT_GGUF_Q3_K:
            bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q3_k(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            break;
        case MAT_GGUF_Q4_K:
            bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q4_k(w.d_w, x_q8, x_sc, x_sum, d_y, M, w.N, w.K, e->stream, true);
            break;
        case MAT_GGUF_Q5_K:
            bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q5_k(w.d_w, x_q8, x_sc, x_sum, d_y, M, w.N, w.K, e->stream, true);
            break;
        case MAT_GGUF_Q6_K:
            bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q6_k(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            break;
        case MAT_GGUF_Q4_0:
            bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q4_0(w.d_w, x_q8, x_sc, x_sum, d_y, M, w.N, w.K, e->stream, true);
            break;
        case MAT_GGUF_Q4_1:
            bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q4_1(w.d_w, x_q8, x_sc, x_sum, d_y, M, w.N, w.K, e->stream, true);
            break;
        case MAT_GGUF_Q5_0:
            bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q5_0(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            break;
        case MAT_GGUF_Q5_1:
            bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q5_1(w.d_w, x_q8, x_sc, x_sum, d_y, M, w.N, w.K, e->stream, true);
            break;
        case MAT_GGUF_Q8_0:
            bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q8_0(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            break;
        case MAT_GGUF_IQ4_NL:
            bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_iq4_nl(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            break;
#if defined(__CUDACC__)
        case MAT_GGUF_EXT:
            if (w.bits == 9u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q8_1(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            } else if (w.bits == 21u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_iq3_s(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            } else if (w.bits == 23u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_iq4_xs(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            } else if (w.bits == 29u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_iq1_mx(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            } else if (w.bits == 34u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_tq1_0(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            } else if (w.bits == 35u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_tq2_0(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            } else if (w.bits == 39u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_mxfp4(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            } else if (w.bits == 41u) {
                bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_q1_0(w.d_w, x_q8, x_sc, d_y, M, w.N, w.K, e->stream, true);
            } else {
                return false;
            }
            break;
#endif
        default: return false;
    }
    e->cur_launches++;
    if (add_bias && w.d_bias) {
        size_t tot = static_cast<size_t>(M) * w.N;
        k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(d_y, w.d_bias, M, w.N);
        e->cur_launches++;
    }
    return true;
}

/* Frontier 6-Family Modular Runtime Headers (Qwen4-35B, Hy4.1-Flash, Ling-3.3-Flash, DeepSeek-V4.1-1214, GLM-5.4, Kimi-K3.1) */
#include "spark_frontier_common.cuh"
#include "spark_frontier_qwen4.cuh"
#include "spark_frontier_hy41.cuh"
#include "spark_frontier_ling33.cuh"
#include "spark_frontier_ds41.cuh"
#include "spark_frontier_glm54.cuh"
#include "spark_frontier_kimi31.cuh"
#include "spark_frontier_mistral5.cuh"
#include "spark_frontier_inkling2.cuh"

#if defined(__CUDACC__)
/* Zero-Spill Single-Exit PDL Strata Slot-Indirect MoE & TP Block-16 Logits Unshuffle Kernels */
__global__ __launch_bounds__(128, 4) static void k_spark_strata_moe_gu_bf16(
    const uint8_t* const* __restrict__ d_active_ptrs,
    const float*          __restrict__ d_x,
    float*                __restrict__ d_act_out,
    uint32_t M,
    uint32_t top_k,
    uint32_t N,
    uint32_t K,
    uint32_t gate_off,
    uint32_t up_off,
    uint32_t act_kind,
    float    clamp_limit)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t mk   = blockIdx.y;
    const uint32_t tot_mk = M * top_k;
    if (row < N && mk < tot_mk) {
        const uint8_t* base = d_active_ptrs[mk];
        float out_v = 0.0f;
        if (base != nullptr && K > 0u) {
            const uint32_t m = mk / top_k;
            const float* xm  = d_x + static_cast<size_t>(m) * K;
            const uint16_t* gr = reinterpret_cast<const uint16_t*>(base + gate_off) + static_cast<size_t>(row) * K;
            const uint16_t* ur = reinterpret_cast<const uint16_t*>(base + up_off)   + static_cast<size_t>(row) * K;
            const bool aligned16 = ((reinterpret_cast<uintptr_t>(gr) & 15ULL) == 0ULL) &&
                                   ((reinterpret_cast<uintptr_t>(ur) & 15ULL) == 0ULL) &&
                                   ((reinterpret_cast<uintptr_t>(xm) & 15ULL) == 0ULL);
            const uint32_t k8 = aligned16 ? (K >> 3u) : 0u;
            const uint4*  g4 = reinterpret_cast<const uint4*>(gr);
            const uint4*  u4 = reinterpret_cast<const uint4*>(ur);
            const float4* x4 = reinterpret_cast<const float4*>(xm);
            float ag = 0.0f, au = 0.0f;
            for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
                const uint4  vg = load_u4_l1_noalloc(g4, c8);
                const uint4  vu = load_u4_l1_noalloc(u4, c8);
                const float4 a0 = __ldg(x4 + (c8 * 2u + 0u));
                const float4 a1 = __ldg(x4 + (c8 * 2u + 1u));
                ag = fmaf(__uint_as_float((vg.x & 0xFFFFu) << 16u), a0.x, ag);
                ag = fmaf(__uint_as_float(vg.x & 0xFFFF0000u),      a0.y, ag);
                ag = fmaf(__uint_as_float((vg.y & 0xFFFFu) << 16u), a0.z, ag);
                ag = fmaf(__uint_as_float(vg.y & 0xFFFF0000u),      a0.w, ag);
                ag = fmaf(__uint_as_float((vg.z & 0xFFFFu) << 16u), a1.x, ag);
                ag = fmaf(__uint_as_float(vg.z & 0xFFFF0000u),      a1.y, ag);
                ag = fmaf(__uint_as_float((vg.w & 0xFFFFu) << 16u), a1.z, ag);
                ag = fmaf(__uint_as_float(vg.w & 0xFFFF0000u),      a1.w, ag);
                au = fmaf(__uint_as_float((vu.x & 0xFFFFu) << 16u), a0.x, au);
                au = fmaf(__uint_as_float(vu.x & 0xFFFF0000u),      a0.y, au);
                au = fmaf(__uint_as_float((vu.y & 0xFFFFu) << 16u), a0.z, au);
                au = fmaf(__uint_as_float(vu.y & 0xFFFF0000u),      a0.w, au);
                au = fmaf(__uint_as_float((vu.z & 0xFFFFu) << 16u), a1.x, au);
                au = fmaf(__uint_as_float(vu.z & 0xFFFF0000u),      a1.y, au);
                au = fmaf(__uint_as_float((vu.w & 0xFFFFu) << 16u), a1.z, au);
                au = fmaf(__uint_as_float(vu.w & 0xFFFF0000u),      a1.w, au);
            }
            for (uint32_t c = (k8 << 3u) + lane; c < K; c += 32u) {
                const float xv = __ldg(xm + c);
                ag = fmaf(__uint_as_float(static_cast<uint32_t>(__ldg(gr + c)) << 16u), xv, ag);
                au = fmaf(__uint_as_float(static_cast<uint32_t>(__ldg(ur + c)) << 16u), xv, au);
            }
            const float sg = warp_reduce_sum(ag);
            const float su = warp_reduce_sum(au);
            out_v = apply_mlp_act_scalar(sg, su, act_kind, clamp_limit);
        }
        if (lane == 0u) {
            d_act_out[static_cast<size_t>(mk) * N + row] = out_v;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 4) static void k_spark_strata_moe_dn_bf16(
    const uint8_t* const* __restrict__ d_active_ptrs,
    const float*          __restrict__ d_moe_w,
    const float*          __restrict__ d_act_in,
    float*                __restrict__ d_y_out,
    uint32_t M,
    uint32_t top_k,
    uint32_t N,
    uint32_t K,
    uint32_t down_off)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row < N && m < M) {
        float total = 0.0f;
        for (uint32_t ks = 0u; ks < top_k; ++ks) {
            const uint32_t mk   = m * top_k + ks;
            const uint8_t* base = d_active_ptrs[mk];
            const float    wt   = d_moe_w[mk];
            if (base != nullptr && K > 0u) {
                const uint16_t* wr = reinterpret_cast<const uint16_t*>(base + down_off) + static_cast<size_t>(row) * K;
                const float*    xr = d_act_in + static_cast<size_t>(mk) * K;
                const bool aligned16 = ((reinterpret_cast<uintptr_t>(wr) & 15ULL) == 0ULL) &&
                                       ((reinterpret_cast<uintptr_t>(xr) & 15ULL) == 0ULL);
                const uint32_t k8 = aligned16 ? (K >> 3u) : 0u;
                const uint4*  w4 = reinterpret_cast<const uint4*>(wr);
                const float4* x4 = reinterpret_cast<const float4*>(xr);
                float acc = 0.0f;
                for (uint32_t c8 = lane; c8 < k8; c8 += 32u) {
                    const uint4  v  = load_u4_l1_noalloc(w4, c8);
                    const float4 a0 = __ldg(x4 + (c8 * 2u + 0u));
                    const float4 a1 = __ldg(x4 + (c8 * 2u + 1u));
                    acc = fmaf(__uint_as_float((v.x & 0xFFFFu) << 16u), a0.x, acc);
                    acc = fmaf(__uint_as_float(v.x & 0xFFFF0000u),      a0.y, acc);
                    acc = fmaf(__uint_as_float((v.y & 0xFFFFu) << 16u), a0.z, acc);
                    acc = fmaf(__uint_as_float(v.y & 0xFFFF0000u),      a0.w, acc);
                    acc = fmaf(__uint_as_float((v.z & 0xFFFFu) << 16u), a1.x, acc);
                    acc = fmaf(__uint_as_float(v.z & 0xFFFF0000u),      a1.y, acc);
                    acc = fmaf(__uint_as_float((v.w & 0xFFFFu) << 16u), a1.z, acc);
                    acc = fmaf(__uint_as_float(v.w & 0xFFFF0000u),      a1.w, acc);
                }
                for (uint32_t c = (k8 << 3u) + lane; c < K; c += 32u) {
                    acc = fmaf(__uint_as_float(static_cast<uint32_t>(__ldg(wr + c)) << 16u), __ldg(xr + c), acc);
                }
                total = fmaf(warp_reduce_sum(acc), wt, total);
            }
        }
        if (lane == 0u) {
            d_y_out[static_cast<size_t>(m) * N + row] = total;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 4) static void k_spark_strata_moe_gu_affine(
    const uint8_t* const* __restrict__ d_active_ptrs,
    const float*          __restrict__ d_x,
    float*                __restrict__ d_act_out,
    uint32_t M,
    uint32_t top_k,
    uint32_t N,
    uint32_t K,
    uint32_t bits,
    uint32_t gs,
    uint32_t wpr,
    uint32_t gate_q_off, uint32_t gate_s_off, uint32_t gate_b_off,
    uint32_t up_q_off,   uint32_t up_s_off,   uint32_t up_b_off,
    uint32_t act_kind,
    float    clamp_limit)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t mk   = blockIdx.y;
    const uint32_t tot_mk = M * top_k;
    if (row < N && mk < tot_mk) {
        const uint8_t* base = d_active_ptrs[mk];
        float out_v = 0.0f;
        if (base != nullptr && K > 0u && gs > 0u) {
            const uint32_t m   = mk / top_k;
            const float*   xm  = d_x + static_cast<size_t>(m) * K;
            const uint32_t gpr = K / gs;
            const uint32_t* wgr = reinterpret_cast<const uint32_t*>(base + gate_q_off) + static_cast<size_t>(row) * wpr;
            const uint32_t* wur = reinterpret_cast<const uint32_t*>(base + up_q_off)   + static_cast<size_t>(row) * wpr;
            const uint16_t* sgr = reinterpret_cast<const uint16_t*>(base + gate_s_off) + static_cast<size_t>(row) * gpr;
            const uint16_t* bgr = reinterpret_cast<const uint16_t*>(base + gate_b_off) + static_cast<size_t>(row) * gpr;
            const uint16_t* sur = reinterpret_cast<const uint16_t*>(base + up_s_off)   + static_cast<size_t>(row) * gpr;
            const uint16_t* bur = reinterpret_cast<const uint16_t*>(base + up_b_off)   + static_cast<size_t>(row) * gpr;
            const uint32_t mask = (bits >= 32u) ? 0xFFFFFFFFu : ((1u << bits) - 1u);
            float ag = 0.0f, au = 0.0f;
            for (uint32_t c = lane; c < K; c += 32u) {
                const uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
                uint32_t qg = load_u32_l1_noalloc(wgr, wi) >> sh;
                uint32_t qu = load_u32_l1_noalloc(wur, wi) >> sh;
                if (sh + bits > 32u) {
                    qg |= load_u32_l1_noalloc(wgr, wi + 1u) << (32u - sh);
                    qu |= load_u32_l1_noalloc(wur, wi + 1u) << (32u - sh);
                }
                const uint32_t g  = c / gs;
                const float    xv = __ldg(xm + c);
                const float    sg = __uint_as_float(static_cast<uint32_t>(__ldg(sgr + g)) << 16u);
                const float    bg = __uint_as_float(static_cast<uint32_t>(__ldg(bgr + g)) << 16u);
                const float    su = __uint_as_float(static_cast<uint32_t>(__ldg(sur + g)) << 16u);
                const float    bu = __uint_as_float(static_cast<uint32_t>(__ldg(bur + g)) << 16u);
                ag = fmaf(fmaf(static_cast<float>(qg & mask), sg, bg), xv, ag);
                au = fmaf(fmaf(static_cast<float>(qu & mask), su, bu), xv, au);
            }
            out_v = apply_mlp_act_scalar(warp_reduce_sum(ag), warp_reduce_sum(au), act_kind, clamp_limit);
        }
        if (lane == 0u) {
            d_act_out[static_cast<size_t>(mk) * N + row] = out_v;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(128, 4) static void k_spark_strata_moe_dn_affine(
    const uint8_t* const* __restrict__ d_active_ptrs,
    const float*          __restrict__ d_moe_w,
    const float*          __restrict__ d_act_in,
    float*                __restrict__ d_y_out,
    uint32_t M,
    uint32_t top_k,
    uint32_t N,
    uint32_t K,
    uint32_t bits,
    uint32_t gs,
    uint32_t wpr,
    uint32_t down_q_off, uint32_t down_s_off, uint32_t down_b_off)
{
    BE_PDL_ENTRY();
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t m    = blockIdx.y;
    if (row < N && m < M) {
        const uint32_t mask = (bits >= 32u) ? 0xFFFFFFFFu : ((1u << bits) - 1u);
        const uint32_t gpr  = (gs > 0u) ? (K / gs) : 0u;
        float total = 0.0f;
        for (uint32_t ks = 0u; ks < top_k; ++ks) {
            const uint32_t mk   = m * top_k + ks;
            const uint8_t* base = d_active_ptrs[mk];
            const float    wt   = d_moe_w[mk];
            if (base != nullptr && K > 0u && gs > 0u) {
                const uint32_t* wdr = reinterpret_cast<const uint32_t*>(base + down_q_off) + static_cast<size_t>(row) * wpr;
                const uint16_t* sdr = reinterpret_cast<const uint16_t*>(base + down_s_off) + static_cast<size_t>(row) * gpr;
                const uint16_t* bdr = reinterpret_cast<const uint16_t*>(base + down_b_off) + static_cast<size_t>(row) * gpr;
                const float*    xr  = d_act_in + static_cast<size_t>(mk) * K;
                float acc = 0.0f;
                for (uint32_t c = lane; c < K; c += 32u) {
                    const uint32_t bit = c * bits, wi = bit >> 5u, sh = bit & 31u;
                    uint32_t qd = load_u32_l1_noalloc(wdr, wi) >> sh;
                    if (sh + bits > 32u) {
                        qd |= load_u32_l1_noalloc(wdr, wi + 1u) << (32u - sh);
                    }
                    const uint32_t g  = c / gs;
                    const float    sd = __uint_as_float(static_cast<uint32_t>(__ldg(sdr + g)) << 16u);
                    const float    bd = __uint_as_float(static_cast<uint32_t>(__ldg(bdr + g)) << 16u);
                    acc = fmaf(fmaf(static_cast<float>(qd & mask), sd, bd), __ldg(xr + c), acc);
                }
                total = fmaf(warp_reduce_sum(acc), wt, total);
            }
        }
        if (lane == 0u) {
            d_y_out[static_cast<size_t>(m) * N + row] = total;
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(256, 4) static void k_spark_unshuffle_b16_logits(
    const float* __restrict__ d_part,
    float*       __restrict__ d_full,
    uint32_t part_n,
    uint32_t full_vocab,
    uint32_t tp_rank,
    uint32_t tp_ws)
{
    BE_PDL_ENTRY();
    const uint32_t gid     = blockIdx.x * 256u + threadIdx.x;
    const uint32_t gstride = gridDim.x * 256u;
    for (uint32_t i = gid; i < full_vocab; i += gstride) {
        d_full[i] = 0.0f;
    }
    for (uint32_t r = gid; r < part_n; r += gstride) {
        const uint32_t dst = (((r >> 4u) * tp_ws + tp_rank) << 4u) + (r & 15u);
        if (dst < full_vocab) {
            d_full[dst] = d_part[r];
        }
    }
    BE_PDL_TAIL();
}

struct SparkBatchRaggedPosDesc {
    uint32_t pos[32];
    uint32_t slot[32];
    float    eff_theta[32];
};

__global__ __launch_bounds__(128, 4) static void k_spark_batch_rope_rows(
    float*       __restrict__ x,
    const float* __restrict__ inv_freqs,
    const __grid_constant__ SparkBatchRaggedPosDesc d,
    uint32_t batch_size, uint32_t num_heads, uint32_t head_dim, uint32_t rope_dim,
    float scale, float mscale, uint32_t style)
{
    BE_PDL_ENTRY();
    const uint32_t h    = blockIdx.x;
    const uint32_t b    = blockIdx.y;
    const uint32_t pair = threadIdx.x;
    const uint32_t half_r = rope_dim >> 1u;
    if (b < batch_size && h < num_heads) {
        const float theta = d.eff_theta[b];
        if (theta > 0.0f || inv_freqs != nullptr) {
            const uint32_t pos = d.pos[b];
            float* xp = x + (static_cast<size_t>(b) * num_heads + h) * head_dim;
            for (uint32_t p = pair; p < half_r; p += blockDim.x) {
                float ang;
                if (inv_freqs) {
                    ang = static_cast<float>(pos) * inv_freqs[p];
                } else {
                    const float inv_freq = powf(theta, -static_cast<float>(2u * p) / static_cast<float>(rope_dim));
                    ang = (static_cast<float>(pos) / scale) * inv_freq;
                }
                float s, c;
                be_sincosf_zerostack(ang, &s, &c);
                c *= mscale;
                s *= mscale;
                const uint32_t i0 = (style == 0u) ? p : (2u * p);
                const uint32_t i1 = (style == 0u) ? (p + half_r) : (2u * p + 1u);
                const float x0 = xp[i0], x1 = xp[i1];
                xp[i0] = x0 * c - x1 * s;
                xp[i1] = x0 * s + x1 * c;
            }
        }
    }
    BE_PDL_TAIL();
}

__global__ __launch_bounds__(32, 4) static void k_spark_batch_kv_append_fp8(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    uint8_t*     __restrict__ k_cache,
    float*       __restrict__ k_scale,
    uint8_t*     __restrict__ v_cache,
    float*       __restrict__ v_scale,
    const __grid_constant__ SparkBatchRaggedPosDesc d,
    uint32_t batch_size, uint32_t num_kv_heads, uint32_t head_dim, uint32_t max_seq)
{
    BE_PDL_ENTRY();
    const uint32_t gph  = head_dim >> 5u;
    const uint32_t hg   = blockIdx.x;
    const uint32_t b    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (b < batch_size && hg < num_kv_heads * gph) {
        const uint32_t pos = d.pos[b];
        if (pos < max_seq) {
            const uint32_t slot = d.slot[b];
            const uint32_t kvh  = hg / gph;
            const uint32_t g    = hg - kvh * gph;

            const size_t src_off  = (static_cast<size_t>(b) * num_kv_heads + kvh) * head_dim + g * 32u + lane;
            const size_t dst_head = (static_cast<size_t>(slot) * max_seq + pos) * num_kv_heads + kvh;
            const size_t dst_off  = dst_head * head_dim + g * 32u + lane;
            const size_t dst_s    = dst_head * gph + g;

            const float kv    = k_src[src_off];
            const float kamax = warp_reduce_max(fabsf(kv));
            const float ksc   = (kamax > 0.0f) ? (kamax / 448.0f) : 1.0f;
            const float kinv  = (kamax > 0.0f) ? (448.0f / kamax) : 0.0f;
            k_cache[dst_off]  = f32_to_fp8_e4m3(kv * kinv);
            if (lane == 0u) k_scale[dst_s] = ksc;

            const float vv    = v_src[src_off];
            const float vamax = warp_reduce_max(fabsf(vv));
            const float vsc   = (vamax > 0.0f) ? (vamax / 448.0f) : 1.0f;
            const float vinv  = (vamax > 0.0f) ? (448.0f / vamax) : 0.0f;
            v_cache[dst_off]  = f32_to_fp8_e4m3(vv * vinv);
            if (lane == 0u) v_scale[dst_s] = vsc;
        }
    }
    BE_PDL_TAIL();
}
#endif /* defined(__CUDACC__) */

static bool forward_causal_internal(
    be_engine* e, const int32_t* d_ids, uint32_t M,
    uint32_t start_pos, const int32_t* d_start_pos, uint32_t slot, bool compute_logits,
    bool capture_taps = false, const int32_t* h_ids = nullptr)
{
    if (e->frontier_kind != 0u) {
        (void)slot; (void)capture_taps;
        bool ok_f = false;
        if (e->frontier_kind == 1u && e->qwen4_rt) {
            ok_f = e->qwen4_rt->forward_rows(e, d_ids, h_ids, M, start_pos, d_start_pos, compute_logits);
        } else if (e->frontier_kind == 2u && e->hy41_rt) {
            ok_f = e->hy41_rt->forward_rows(e, d_ids, h_ids, M, start_pos, d_start_pos, compute_logits);
            if (ok_f && !d_start_pos && e->hy41_rt->supports_multi_slot() && e->opts.max_batch_size > 1u) {
                (void)e->hy41_rt->sync_slot_kv_from_solo(e, slot, start_pos, M, h_ids);
            }
        } else if (e->frontier_kind == 3u && e->ling33_rt) {
            ok_f = e->ling33_rt->forward_rows(e, d_ids, h_ids, M, start_pos, d_start_pos, compute_logits);
        } else if (e->frontier_kind == 4u && e->ds41_rt) {
            ok_f = e->ds41_rt->forward_rows(e, d_ids, h_ids, M, start_pos, d_start_pos, compute_logits);
        } else if (e->frontier_kind == 5u && e->glm54_rt) {
            ok_f = e->glm54_rt->forward_rows(e, d_ids, h_ids, M, start_pos, d_start_pos, compute_logits);
        } else if (e->frontier_kind == 6u && e->kimi31_rt) {
            ok_f = e->kimi31_rt->forward_rows(e, d_ids, h_ids, M, start_pos, d_start_pos, compute_logits);
        } else if (e->frontier_kind == 7u && e->mistral5_rt) {
            ok_f = e->mistral5_rt->forward_rows(e, d_ids, h_ids, M, start_pos, d_start_pos, compute_logits);
        } else if (e->frontier_kind == 8u && e->inkling2_rt) {
            ok_f = e->inkling2_rt->forward_rows(e, d_ids, h_ids, M, start_pos, d_start_pos, compute_logits);
        }
        if (ok_f && !d_start_pos && slot < be_engine::kMaxSparkBatchSlots) {
            e->slot_recurrent_pos[slot] = start_pos + M;
        }
        // Short rows run as a graph that takes its position from one pinned buffer. Exact prefill chains such steps
        // without reading anything back, so wait here: the next step would overwrite a position still to be copied.
        if (ok_f && !d_start_pos && M <= 16u && !compute_logits && e->exact_prefill_parity) {
            ok_f = cudaStreamSynchronize(e->stream) == cudaSuccess;
        }
        return ok_f;
    }
    const uint32_t H = e->info.hidden_size;
    const uint32_t HD = e->info.head_dim;
    const uint32_t max_seq = e->opts.max_seq_len;
    if (M == 0u || M > e->max_m || slot >= be_engine_max_batch_slots(e)) return false;
    if (!d_start_pos && (start_pos >= max_seq || M > max_seq - start_pos)) return false;
    if (e->strata_offload_active && e->strata_pool && e->strata_prefill_dirty && M == 1u) {
        const auto wres = e->strata_pool->warm_from_prefill(
            e->strata_prefill_hist.data(), e->strata_prefill_hist.size(), e->stream);
        e->strata_prefill_warmed_total += static_cast<uint64_t>(wres.warmed_slots) +
                                          static_cast<uint64_t>(wres.already_resident);
        e->strata_prefill_dirty = false;
    }
    const float attn_scale = (e->direct_attn_scale > 0.0f)
        ? e->direct_attn_scale
        : (e->attn_scale_mult / sqrtf(static_cast<float>(HD)));

    /* 1. Embedding lookup */
    e->prof_mark(be_engine::PB_EMBED);
    if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
        k_eng_embed_affine<<<dim3((H + 255) / 256, M), 256, 0, e->stream>>>(
            reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
            reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
            d_ids, e->d_x, M, H, e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, e->embed_scale);
    } else if (e->embed_tokens.kind == MAT_FP4_MICRO) {
        k_eng_embed_fp4_micro<<<dim3((H + 255) / 256, M), 256, 0, e->stream>>>(
            reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const uint8_t*>(e->embed_tokens.d_s),
            d_ids, e->d_x, M, H, e->embed_tokens.bits, e->embed_tokens.global_mult, e->embed_scale);
    } else if (e->embed_tokens.kind == MAT_GGUF_Q4_0 || e->embed_tokens.kind == MAT_GGUF_Q8_0) {
        k_eng_embed_dense<<<dim3((H + 255) / 256, M), 256, 0, e->stream>>>(
            e->embed_tokens.d_w, d_ids, e->d_x, M, H, 0u, e->embed_scale);
    } else {
        uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
        k_eng_embed_dense<<<dim3((H + 255) / 256, M), 256, 0, e->stream>>>(
            e->embed_tokens.d_w, d_ids, e->d_x, M, H, dt, e->embed_scale);
    }
    e->cur_launches++;
    if (e->embed_tokens.d_signs != nullptr && e->embed_tokens.had_block >= 64u && (H % e->embed_tokens.had_block) == 0u) {
        k_eng_prism_fwht_rows<<<dim3(H / e->embed_tokens.had_block, M), 256, 0, e->stream>>>(
            e->d_x, e->embed_tokens.d_signs, e->d_x, M, H, e->embed_tokens.had_block, 1u);
        e->cur_launches++;
    }
    if (e->embed_rmsnorm) {
        e->prof_mark(be_engine::PB_NORM_HC);
        k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(e->d_x, nullptr, e->d_x, M, H, e->rms_eps, 0u);
        e->cur_launches++;
    }

    /* Optional 2x-lighter BF16 prefill residual stream for dense pure-attention FP8 prefill (M >= 17, 0 loss before FP8!) */
    bool use_bf16_x_pf = false;
#ifdef BE_HAS_CUBLASLT
    if (!e->exact_prefill_parity && M >= 17u && !e->post_norm_only && e->d_x_bf16 && H <= 8192u && (H & 31u) == 0u &&
        (e->opts.tp_world_size <= 1u || (M >= 256u && e->fp8_pf.roce_c0_mxfp8_bf16x_fn != nullptr)) &&
        !std::getenv("BE_NO_BF16_PF_RES")) {
        bool all_dense_fp8 = !e->layers.empty();
        for (const auto& Lc : e->layers) {
            if (Lc.kind != LAYER_ATTN || Lc.is_moe ||
                !e->fp8_pf.matrix_fp8_eligible(Lc.o_proj) || !e->fp8_pf.matrix_fp8_eligible(Lc.down_proj)) {
                all_dense_fp8 = false;
                break;
            }
        }
        if (all_dense_fp8) {
            const size_t tot_x = static_cast<size_t>(M) * H;
            k_eng_f32_to_bf16<<<static_cast<unsigned>((tot_x + 255ULL) / 256ULL), 256, 0, e->stream>>>(e->d_x, e->d_x_bf16, tot_x);
            e->cur_launches++;
            use_bf16_x_pf = true;
        }
    }
#endif

    /* 2. Transformer / Hybrid Layers (Supports Looped GQA num_loops >= 1!) */
    const uint32_t nloops = std::max(e->num_loops, 1u);
    for (uint32_t loop_idx = 0; loop_idx < nloops; ++loop_idx) {
    bool prev_fused_next_norm = false;
    bool x_q8_ready = false;
    bool x_q8_is_h32 = false;
    for (uint32_t li = 0; li < e->layers.size(); ++li) {
        CausalLayer& L = e->layers[li];
        const size_t kv_slots_elems = static_cast<size_t>(e->opts.max_batch_size) * max_seq * e->kv_heads_loc * HD;
        const size_t kv_slots_grps  = static_cast<size_t>(e->opts.max_batch_size) * max_seq * e->kv_heads_loc * (HD >> 5u);
        const size_t kv_data_off = static_cast<size_t>(loop_idx) * (
            (e->opts.kv_mode == BE_KV_FP8_DEFAULT) ? kv_slots_elems :
            ((e->opts.kv_mode == BE_KV_BF16) ? (kv_slots_elems * 2u) : (kv_slots_grps * 16u)));
        const size_t kv_sc_off = static_cast<size_t>(loop_idx) * kv_slots_grps;
        void* lk_cache = L.d_k_cache ? (reinterpret_cast<uint8_t*>(L.d_k_cache) + kv_data_off) : nullptr;
        void* lv_cache = L.d_v_cache ? (reinterpret_cast<uint8_t*>(L.d_v_cache) + kv_data_off) : nullptr;
        float* lk_scale = L.d_k_scale ? (L.d_k_scale + kv_sc_off) : nullptr;
        float* lv_scale = L.d_v_scale ? (L.d_v_scale + kv_sc_off) : nullptr;
        e->prof_mark(be_engine::PB_NORM_HC);
        if (!prev_fused_next_norm && !e->post_norm_only) {
            x_q8_ready = false;
            bool ran_mega_in_norm = false;
            const bool l_sep_ag = !L.fused_q_gate && e->has_attn_gate && L.agate_proj.kind != MAT_NONE;
            bool attn_h32 = false;
            if (M <= 16u && e->d_xq8 && H <= e->xq8_max_k && dp4a_attn_block_mode(L, l_sep_ag, attn_h32)) {
                bloodengine::spark::dp4a::launch_dp4a_rmsnorm_q8_g64(
                    e->d_x, L.d_in_norm, e->d_xq8, e->d_xsc, e->d_xsum, M, H,
                    e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u, attn_h32 ? 1u : 0u, e->stream, true);
                e->cur_launches++;
                x_q8_ready  = true;
                x_q8_is_h32 = attn_h32;
                ran_mega_in_norm = true;
            }
#ifdef BE_HAS_CUBLASLT
            if (!ran_mega_in_norm && !e->exact_prefill_parity && M >= 17u && L.kind == LAYER_ATTN && e->fp8_pf.matrix_fp8_eligible(L.q_proj) && H <= 8192u) {
                const uint32_t M_pad = (M + 15u) & ~15u;
                if (e->fp8_pf.ensure(M_pad, std::max(L.q_proj.N, H), H, e->stream)) {
                    const bool q_h32 = (L.q_proj.kind == MAT_JANGH2 && L.q_proj.had_block == 32u);
                    const size_t smem = static_cast<size_t>(H) * sizeof(float);
                    bloodengine::spark::prefill::k_mega_rmsnorm_quant_fp8<<<M_pad, 256, smem, e->stream>>>(
                        e->d_x, L.d_in_norm, e->d_norm, e->fp8_pf.d_x_fp8, e->fp8_pf.d_sx,
                        M, M_pad, H, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u, q_h32 ? 1u : 0u);
                    e->cur_launches++;
                    e->fp8_pf.last_x_tag = e->d_norm;
                    e->fp8_pf.last_x_M   = M;
                    e->fp8_pf.last_x_K   = H;
                    e->fp8_pf.last_x_h32 = q_h32;
                    ran_mega_in_norm = true;
                }
            }
#endif
            if (!ran_mega_in_norm) {
                k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(e->d_x, L.d_in_norm, e->d_norm, M, H, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
                e->cur_launches++;
#ifdef BE_HAS_CUBLASLT
                e->fp8_pf.invalidate_x_cache();
#endif
            }
        }
        prev_fused_next_norm = false;

        if (L.kind == LAYER_SHORTCONV) {
            /* LFM2 / LFM2.5 ShortConv block (multi-slot indexed by slot!) */
            e->prof_mark(be_engine::PB_SSM_GDN);
            const size_t sc_slot_elems = (L.sc_k > 1u) ? (static_cast<size_t>(H) * (L.sc_k - 1u)) : 0u;
            const uint32_t sc_slot_i = (L.sc_state_slots > slot) ? slot : 0u;
            float* d_sc_st_slot = (L.d_sc_state && sc_slot_elems > 0u)
                ? (L.d_sc_state + static_cast<size_t>(sc_slot_i) * sc_slot_elems)
                : L.d_sc_state;
            run_linear(e, L.sc_in_proj, e->d_norm, e->d_q, M);
            k_eng_shortconv_rows<<<(H + 255) / 256, 256, 0, e->stream>>>(
                e->d_q, L.d_sc_conv_w, d_sc_st_slot, e->d_attn, M, H, L.sc_k, 1u);
            e->cur_launches++;
#ifdef BE_HAS_CUBLASLT
            e->fp8_pf.invalidate_x_cache();
#endif
            run_linear(e, L.sc_out_proj, e->d_attn, e->d_o, M);
        } else if (L.kind == LAYER_GDN) {
            /* Qwen3.5 GDN (Gated DeltaNet) block (multi-slot indexed by slot!) */
            e->prof_mark(be_engine::PB_SSM_GDN);
            uint32_t conv_dim = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
            const size_t gc_slot_elems = (L.gdn_conv_k > 1u) ? (static_cast<size_t>(conv_dim) * (L.gdn_conv_k - 1u)) : 0u;
            const size_t gs_slot_elems = static_cast<size_t>(L.gdn_hv) * L.gdn_dk * L.gdn_dv;
            const uint32_t gdn_slot_i = (L.gdn_state_slots > slot) ? slot : 0u;
            float* d_gdn_conv_slot = (L.d_gdn_conv_st && gc_slot_elems > 0u)
                ? (L.d_gdn_conv_st + static_cast<size_t>(gdn_slot_i) * gc_slot_elems)
                : L.d_gdn_conv_st;
            float* d_gdn_ssm_slot = (L.d_gdn_ssm_st && gs_slot_elems > 0u)
                ? (L.d_gdn_ssm_st + static_cast<size_t>(gdn_slot_i) * gs_slot_elems)
                : L.d_gdn_ssm_st;
            run_linear(e, L.gdn_qkv, e->d_norm, e->d_q, M);
            run_linear(e, L.gdn_z,   e->d_norm, e->d_agate, M);
            run_linear(e, L.gdn_a,   e->d_norm, e->d_k, M);
            run_linear(e, L.gdn_b,   e->d_norm, e->d_v, M);
            k_eng_depthwise_conv1d_silu<<<(conv_dim + 255) / 256, 256, 0, e->stream>>>(
                e->d_q, L.d_gdn_conv_w, d_gdn_conv_slot, e->d_gate, M, conv_dim, L.gdn_conv_k);
            e->cur_launches++;
            bool ran_bw_gdn = false;
#ifdef BE_HAS_BLACKWELL
            if (e->bw_ctx && e->bw_caps.is_blackwell && L.gdn_dk <= 128u && L.gdn_hk > 0u && (L.gdn_hv % L.gdn_hk) == 0u) {
                /* Route BOTH prefill (M>=16 2-phase WY TC) and decode (M<16 recurrent) consistently through
                 * Blackwell so the [hv, dv, dk] GDN state layout is never mixed with Spark's [hv, dk, dv]. */
                uint32_t bw_l = 0u;
                if (be_bw_gdn_forward_f32(
                        e->bw_ctx, e->stream, e->d_gate, e->d_agate, e->d_k, e->d_v,
                        L.d_gdn_a_log, L.d_gdn_dt_bias, L.d_gdn_norm_w, d_gdn_ssm_slot, e->d_attn,
                        M, L.gdn_hk, L.gdn_hv, L.gdn_dk, L.gdn_dv, e->rms_eps, &bw_l) == BE_OK) {
                    e->cur_launches += bw_l;
                    ran_bw_gdn = true;
                }
            }
#endif
            if (!ran_bw_gdn) {
                bool ran_wy64 = false;
#if defined(__CUDACC__)
                if (!e->exact_prefill_parity && M >= 16u &&
                    L.gdn_hk > 0u && L.gdn_hv > 0u && (L.gdn_hv % L.gdn_hk) == 0u &&
                    L.gdn_dk > 0u && L.gdn_dk <= 128u && L.gdn_dv > 0u && L.gdn_dv <= 128u) {
                    if (bloodengine::spark::hybrids::launch_spark_gdn_wy64_prefill(
                            e->d_gate, e->d_agate, e->d_k, e->d_v,
                            L.d_gdn_a_log, L.d_gdn_dt_bias, L.d_gdn_norm_w,
                            d_gdn_ssm_slot, e->d_attn, e->gdn_wy64_sc,
                            M, L.gdn_hk, L.gdn_hv, L.gdn_dk, L.gdn_dv,
                            e->rms_eps, 0u, e->stream, true) == cudaSuccess) {
                        const uint32_t sm = e->gdn_wy64_sc.stripe_m ? e->gdn_wy64_sc.stripe_m : 128u;
                        e->cur_launches += 3u * ((M + sm - 1u) / sm);
                        ran_wy64 = true;
                    }
                }
#endif
                if (!ran_wy64) {
                    if (!e->exact_prefill_parity && M >= 16u && L.gdn_dv <= 128u) {
                        k_eng_gdn_chunked_wy16<<<L.gdn_hv, L.gdn_dv, 0, e->stream>>>(
                            e->d_gate, e->d_agate, e->d_k, e->d_v, L.d_gdn_a_log, L.d_gdn_dt_bias, L.d_gdn_norm_w,
                            d_gdn_ssm_slot, e->d_attn, M, L.gdn_hk, L.gdn_hv, L.gdn_dk, L.gdn_dv, e->rms_eps, 0u);
                    } else {
                        size_t smem = static_cast<size_t>(L.gdn_dk) * L.gdn_dv * sizeof(float);
                        if (smem > 49152) {
                            cudaFuncSetAttribute(k_eng_gdn_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
                        }
                        k_eng_gdn_rows<<<L.gdn_hv, L.gdn_dv, smem, e->stream>>>(
                            e->d_gate, e->d_k, e->d_v, e->d_agate, L.d_gdn_a_log, L.d_gdn_dt_bias, L.d_gdn_norm_w,
                            d_gdn_ssm_slot, e->d_attn, M, L.gdn_hk, L.gdn_hv, L.gdn_dk, L.gdn_dv, e->rms_eps);
                    }
                    e->cur_launches++;
                }
            }
#ifdef BE_HAS_CUBLASLT
            e->fp8_pf.invalidate_x_cache();
#endif
            run_linear(e, L.gdn_out, e->d_attn, e->d_o, M);
        } else if (L.kind == LAYER_MLA) {
            /* DeepSeek-V2 / V3 Multi-Head Latent Attention (MLA) */
            e->prof_mark(be_engine::PB_QKV);
            if (e->mla_q_lora > 0u) {
                run_linear(e, L.q_a_proj, e->d_norm, e->d_attn, M);
                k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(e->d_attn, L.d_q_a_norm, e->d_attn, M, e->mla_q_lora, e->rms_eps, 0u);
                e->cur_launches++;
                run_linear(e, L.q_b_proj, e->d_attn, e->d_q, M);
            } else {
                run_linear(e, L.q_proj, e->d_norm, e->d_q, M);
            }
            run_linear(e, L.kv_a_proj, e->d_norm, e->d_agate, M);
            const float mla_eff_theta = spark_layer_eff_rope_theta(L, e->mla_pe_dim, d_start_pos ? max_seq : (start_pos + M));
            k_eng_mla_rope_pe<<<dim3(e->q_heads_loc, M), 64, 0, e->stream>>>(
                e->d_q, L.d_rope_inv_freq, M, e->q_heads_loc, HD, e->mla_nope_dim, e->mla_pe_dim,
                start_pos, d_start_pos, mla_eff_theta, L.rope_mscale);
            k_eng_mla_rope_pe<<<dim3(1u, M), 64, 0, e->stream>>>(
                e->d_agate, L.d_rope_inv_freq, M, 1u, e->mla_kv_lora + e->mla_pe_dim, e->mla_kv_lora, e->mla_pe_dim,
                start_pos, d_start_pos, mla_eff_theta, L.rope_mscale);
            k_eng_rmsnorm_strided<<<M, 256, 0, e->stream>>>(
                e->d_agate, L.d_kv_a_norm, e->d_attn, M, e->mla_kv_lora, e->mla_kv_lora + e->mla_pe_dim, e->rms_eps);
            e->cur_launches += 3u;
            run_linear(e, L.kv_b_proj, e->d_attn, e->d_gate, M);
            e->prof_mark(be_engine::PB_ATTN_KV);
            size_t tot_kv = static_cast<size_t>(M) * e->q_heads_loc * HD;
            k_eng_mla_pack_kv<<<static_cast<unsigned>((tot_kv + 255) / 256), 256, 0, e->stream>>>(
                e->d_gate, e->d_agate, e->d_k, e->d_v, M, e->q_heads_loc,
                e->mla_nope_dim, e->mla_pe_dim, e->mla_v_dim, e->mla_kv_lora);
            e->cur_launches++;

            const uint32_t gph = HD >> 5u;
            if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                k_eng_kv_append_fp8<<<dim3(e->kv_heads_loc * gph, M), 32, 0, e->stream>>>(
                    e->d_k, e->d_v, reinterpret_cast<uint8_t*>(lk_cache), lk_scale,
                    reinterpret_cast<uint8_t*>(lv_cache), lv_scale,
                    M, start_pos, d_start_pos, e->kv_heads_loc, HD, max_seq, slot);
                k_eng_sdpa_fp8<<<dim3(e->q_heads_loc, M), 32, 0, e->stream>>>(
                    e->d_q, reinterpret_cast<const uint8_t*>(lk_cache), lk_scale,
                    reinterpret_cast<const uint8_t*>(lv_cache), lv_scale, nullptr, e->d_attn,
                    M, start_pos, d_start_pos, e->q_heads_loc, e->kv_heads_loc, HD,
                    max_seq, slot, attn_scale, e->attn_softcap, 0u);
            } else if (e->opts.kv_mode == BE_KV_BF16) {
                uint32_t kv_stride = e->kv_heads_loc * HD;
                k_eng_kv_append_bf16<<<dim3((kv_stride + 255) / 256, M), 256, 0, e->stream>>>(
                    e->d_k, e->d_v, reinterpret_cast<__nv_bfloat16*>(lk_cache),
                    reinterpret_cast<__nv_bfloat16*>(lv_cache),
                    M, start_pos, d_start_pos, e->kv_heads_loc, HD, max_seq, slot);
                k_eng_sdpa_bf16<<<dim3(e->q_heads_loc, M), 32, 0, e->stream>>>(
                    e->d_q, reinterpret_cast<const __nv_bfloat16*>(lk_cache),
                    reinterpret_cast<const __nv_bfloat16*>(lv_cache), nullptr, e->d_attn,
                    M, start_pos, d_start_pos, e->q_heads_loc, e->kv_heads_loc, HD,
                    max_seq, slot, attn_scale, e->attn_softcap, 0u);
            } else {
                k_eng_kv_append_tq4<<<dim3(e->kv_heads_loc * gph, M), 32, 0, e->stream>>>(
                    e->d_k, e->d_v, reinterpret_cast<uint32_t*>(lk_cache), lk_scale,
                    reinterpret_cast<uint32_t*>(lv_cache), lv_scale,
                    M, start_pos, d_start_pos, e->kv_heads_loc, HD, max_seq, slot);
                k_eng_sdpa_tq4<<<dim3(e->q_heads_loc, M), 32, 0, e->stream>>>(
                    e->d_q, reinterpret_cast<const uint32_t*>(lk_cache), lk_scale,
                    reinterpret_cast<const uint32_t*>(lv_cache), lv_scale, nullptr, e->d_attn,
                    M, start_pos, d_start_pos, e->q_heads_loc, e->kv_heads_loc, HD,
                    max_seq, slot, attn_scale, e->attn_softcap, 0u);
            }
            e->cur_launches += 2u;
            size_t tot_v = static_cast<size_t>(M) * e->q_heads_loc * e->mla_v_dim;
            k_eng_mla_slice_v<<<static_cast<unsigned>((tot_v + 255) / 256), 256, 0, e->stream>>>(
                e->d_attn, e->d_gate, M, e->q_heads_loc, HD, e->mla_v_dim);
            e->cur_launches++;
            e->prof_mark(be_engine::PB_QKV);
            run_linear(e, L.o_proj, e->d_gate, e->d_o, M);
        } else {
            /* Standard / GQA / SWA / NoPE / Gated Attention block */
            e->prof_mark(be_engine::PB_QKV);
            const bool has_sep_agate = !L.fused_q_gate && e->has_attn_gate && L.agate_proj.kind != MAT_NONE;
            auto is_h32_m = [](const BeMatrix& m) {
                return m.kind == MAT_JANGH2 && m.bits == 2u && m.had_block == 32u && !m.d_signs && (m.K & 31u) == 0u;
            };
            const uint32_t gqa_pf = e->q_heads_loc / e->kv_heads_loc;
            bool bf16_attn_pf = false;
            bool fused_qkva_pf = false;
            int  fused_qkva_sw = 0;
            uint32_t fused_qkva_ntot = 0u;
            bool attn_out_is_bf16 = false;
            bool attn_out_is_fp8  = false;
            bool attn_q8_ready    = false;
#ifdef BE_HAS_CUBLASLT
            if (!e->exact_prefill_parity && M >= 17u && !L.qk_norm_full_row && !L.interleaved_rope && !d_start_pos &&
                (e->opts.kv_mode == BE_KV_FP8_DEFAULT || e->opts.kv_mode == BE_KV_BF16) &&
                HD == 128u && ((gqa_pf % 16u) == 0u || (gqa_pf % 8u) == 0u) &&
                e->fp8_pf.matrix_fp8_eligible(L.q_proj) && e->fp8_pf.matrix_fp8_eligible(L.k_proj) &&
                e->fp8_pf.matrix_fp8_eligible(L.v_proj) &&
                (!has_sep_agate || e->fp8_pf.matrix_fp8_eligible(L.agate_proj)) &&
                !L.q_proj.d_signs && !L.k_proj.d_signs && !L.v_proj.d_signs &&
                (!has_sep_agate || !L.agate_proj.d_signs)) {
                const BeMatrix* pf_gate_overlap = (!L.is_moe && e->fp8_pf.matrix_fp8_eligible(L.gate_proj) && !L.gate_proj.d_signs)
                    ? &L.gate_proj : nullptr;
                if (w26d_fused_qkva_pf_enabled() &&
                    e->fp8_pf.fused_qkva_raw_into_c(
                        L.q_proj, L.k_proj, L.v_proj, has_sep_agate ? &L.agate_proj : nullptr,
                        e->d_iq_grids, e->d_norm, M, &L.o_proj, pf_gate_overlap,
                        fused_qkva_sw, fused_qkva_ntot, e->stream, e->cur_launches, 17u)) {
                    fused_qkva_pf = true;
                    bf16_attn_pf  = true;
                } else {
                    __nv_bfloat16* d_q_bf  = reinterpret_cast<__nv_bfloat16*>(e->d_q);
                    __nv_bfloat16* d_qg_bf = reinterpret_cast<__nv_bfloat16*>(e->d_gate);
                    __nv_bfloat16* d_k_bf  = reinterpret_cast<__nv_bfloat16*>(e->d_k);
                    __nv_bfloat16* d_v_bf  = reinterpret_cast<__nv_bfloat16*>(e->d_v);
                    __nv_bfloat16* d_ag_bf = reinterpret_cast<__nv_bfloat16*>(e->d_agate);
                    bool ok = e->fp8_pf.linear_bf16(L.q_proj, e->d_iq_grids, e->d_norm, L.fused_q_gate ? d_qg_bf : d_q_bf, M, true, 1.0f, &L.k_proj, e->stream, e->cur_launches, 17u);
                    if (ok) ok = e->fp8_pf.linear_bf16(L.k_proj, e->d_iq_grids, e->d_norm, d_k_bf, M, true, 1.0f, &L.v_proj, e->stream, e->cur_launches, 17u);
                    if (ok) ok = e->fp8_pf.linear_bf16(L.v_proj, e->d_iq_grids, e->d_norm, d_v_bf, M, true, 1.0f, has_sep_agate ? &L.agate_proj : &L.o_proj, e->stream, e->cur_launches, 17u);
                    if (ok && has_sep_agate) {
                        ok = e->fp8_pf.linear_bf16(L.agate_proj, e->d_iq_grids, e->d_norm, d_ag_bf, M, true, 1.0f, &L.o_proj, e->stream, e->cur_launches, 17u);
                    }
                    bf16_attn_pf = ok;
                }
            }
#endif
            if (e->post_norm_only) {
                run_linear(e, L.q_proj, e->d_x, e->d_q, M);
                run_linear(e, L.k_proj, e->d_x, e->d_k, M);
                run_linear(e, L.v_proj, e->d_x, e->d_v, M);
            } else if (!bf16_attn_pf) {
                if (M <= 16u && x_q8_ready && !x_q8_is_h32 && dp4a_qkva_ok(L, has_sep_agate)) {
                    /* 1-Launch Unified 0-ULP M=1..16 Fused Q+K+V[+AGate] DP4A (252 GB/s, zero redundant quant!) */
                    bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                        reinterpret_cast<const uint32_t*>(L.q_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.q_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.q_proj.d_b), e->d_q, L.q_proj.N, L.q_proj.bits, L.q_proj.wpr,
                        reinterpret_cast<const uint32_t*>(L.k_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.k_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.k_proj.d_b), e->d_k, L.k_proj.N, L.k_proj.bits, L.k_proj.wpr,
                        reinterpret_cast<const uint32_t*>(L.v_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.v_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.v_proj.d_b), e->d_v, L.v_proj.N, L.v_proj.bits, L.v_proj.wpr,
                        has_sep_agate ? reinterpret_cast<const uint32_t*>(L.agate_proj.d_w) : nullptr,
                        has_sep_agate ? reinterpret_cast<const __nv_bfloat16*>(L.agate_proj.d_s) : nullptr,
                        has_sep_agate ? reinterpret_cast<const __nv_bfloat16*>(L.agate_proj.d_b) : nullptr,
                        has_sep_agate ? e->d_agate : nullptr,
                        has_sep_agate ? L.agate_proj.N : 0u,
                        has_sep_agate ? L.agate_proj.bits : 4u,
                        has_sep_agate ? L.agate_proj.wpr : 0u,
                        e->d_xq8, e->d_xsc, e->d_xsum, M, H, L.q_proj.gs, e->stream, true);
                    e->cur_launches++;
                } else if (M <= 16u && x_q8_ready) {
                    auto run_q8_proj = [&](const BeMatrix& w, float* d_y) {
                        if (!x_q8_is_h32) {
                            bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                                reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __nv_bfloat16*>(w.d_s), reinterpret_cast<const __nv_bfloat16*>(w.d_b),
                                e->d_xq8, e->d_xsc, e->d_xsum, d_y, M, w.N, w.K, w.bits, w.gs, w.wpr, e->stream, true);
                        } else {
                            bloodengine::spark::dp4a::launch_dp4a_jangh2_linear_g64(
                                reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __half*>(w.d_s),
                                e->d_xq8, e->d_xsc, d_y, M, w.N, w.K, w.wpr, e->stream, true);
                        }
                        e->cur_launches++;
                        if (w.d_bias) {
                            size_t tot = static_cast<size_t>(M) * w.N;
                            k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(d_y, w.d_bias, M, w.N);
                            e->cur_launches++;
                        }
                    };
                    run_q8_proj(L.q_proj, L.fused_q_gate ? e->d_gate : e->d_q);
                    run_q8_proj(L.k_proj, e->d_k);
                    run_q8_proj(L.v_proj, e->d_v);
                    if (has_sep_agate) run_q8_proj(L.agate_proj, e->d_agate);
                } else if (M <= 16u && e->d_xq8 && H <= e->xq8_max_k &&
                           gguf_dp4a_ok(L.q_proj) && gguf_dp4a_ok(L.k_proj) && gguf_dp4a_ok(L.v_proj) &&
                           (!has_sep_agate || gguf_dp4a_ok(L.agate_proj))) {
                    /* Single Q8-g32 quant reused across Q + K + V [+ AGate] (-3 launches/layer on GGUF!) */
                    bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(
                        e->d_norm, e->d_xq8, e->d_xsc, e->d_xsum, M, H, e->stream, true);
                    e->cur_launches++;
                    launch_gguf_dp4a_linear(e, L.q_proj, e->d_xq8, e->d_xsc, e->d_xsum, L.fused_q_gate ? e->d_gate : e->d_q, M, true);
                    launch_gguf_dp4a_linear(e, L.k_proj, e->d_xq8, e->d_xsc, e->d_xsum, e->d_k, M, true);
                    launch_gguf_dp4a_linear(e, L.v_proj, e->d_xq8, e->d_xsc, e->d_xsum, e->d_v, M, true);
                    if (has_sep_agate) {
                        launch_gguf_dp4a_linear(e, L.agate_proj, e->d_xq8, e->d_xsc, e->d_xsum, e->d_agate, M, true);
                    }
                } else {
                    const bool reuse_qkv_h32 = (M <= 16u) && (is_h32_m(L.q_proj) || is_h32_m(L.k_proj) || is_h32_m(L.v_proj) || (has_sep_agate && is_h32_m(L.agate_proj)));
                    if (reuse_qkv_h32) {
                        k_eng_fwht32_rows<<<dim3(H >> 5u, M), 32, 0, e->stream>>>(e->d_norm, e->d_xhad, M, H);
                        e->cur_launches++;
                    }
                    if (L.fused_q_gate) {
                        /* Qwen3.5/4: q_proj outputs [M, q_heads_loc, 2, HD] -> split into d_q and d_agate! */
                        run_linear(e, L.q_proj, (reuse_qkv_h32 && is_h32_m(L.q_proj)) ? e->d_xhad : e->d_norm, e->d_gate, M, true, &L.k_proj, reuse_qkv_h32 && is_h32_m(L.q_proj));
                    } else {
                        run_linear(e, L.q_proj, (reuse_qkv_h32 && is_h32_m(L.q_proj)) ? e->d_xhad : e->d_norm, e->d_q, M, true, &L.k_proj, reuse_qkv_h32 && is_h32_m(L.q_proj));
                    }
                    run_linear(e, L.k_proj, (reuse_qkv_h32 && is_h32_m(L.k_proj)) ? e->d_xhad : e->d_norm, e->d_k, M, true, &L.v_proj, reuse_qkv_h32 && is_h32_m(L.k_proj));
                    run_linear(e, L.v_proj, (reuse_qkv_h32 && is_h32_m(L.v_proj)) ? e->d_xhad : e->d_norm, e->d_v, M, true, has_sep_agate ? &L.agate_proj : &L.o_proj, reuse_qkv_h32 && is_h32_m(L.v_proj));
                    if (has_sep_agate) {
                        run_linear(e, L.agate_proj, (reuse_qkv_h32 && is_h32_m(L.agate_proj)) ? e->d_xhad : e->d_norm, e->d_agate, M, true, &L.o_proj, reuse_qkv_h32 && is_h32_m(L.agate_proj));
                    }
                }
            }
            x_q8_ready = false;
            e->prof_mark(be_engine::PB_ATTN_KV);
            const bool has_agate = L.fused_q_gate || (e->has_attn_gate && L.agate_proj.kind != MAT_NONE);
            const float* gate_ptr = has_agate ? e->d_agate : nullptr;
            const uint32_t apply_rope = (L.rope_theta > 0.0f || L.d_rope_inv_freq) ? 1u : 0u;
            const uint32_t rdim = e->rope_dim ? e->rope_dim : HD;
            const float eff_rope_theta = spark_layer_eff_rope_theta(L, rdim, d_start_pos ? max_seq : (start_pos + M));
            bool ran_tc_flash = false;
#ifdef BE_HAS_CUBLASLT
            if (bf16_attn_pf) {
                using namespace bloodengine::spark::prefill;
                __nv_bfloat16* d_q_bf  = reinterpret_cast<__nv_bfloat16*>(e->d_q);
                __nv_bfloat16* d_qg_bf = L.fused_q_gate ? reinterpret_cast<__nv_bfloat16*>(e->d_gate) : nullptr;
                __nv_bfloat16* d_k_bf  = reinterpret_cast<__nv_bfloat16*>(e->d_k);
                __nv_bfloat16* d_v_bf  = reinterpret_cast<__nv_bfloat16*>(e->d_v);
                __nv_bfloat16* d_ag_bf = has_agate ? reinterpret_cast<__nv_bfloat16*>(e->d_agate) : nullptr;
                const float* qn_ptr = L.d_q_norm ? L.d_q_norm : (e->has_qk_norm ? e->d_unit_norm : nullptr);
                const float* kn_ptr = L.d_k_norm ? L.d_k_norm : (e->has_qk_norm ? e->d_unit_norm : nullptr);
                const uint32_t tot_warps = M * (e->q_heads_loc + e->kv_heads_loc);
                if (fused_qkva_pf) {
                    k_mega_qkv_split_qknorm_rope_kv_append_bf16_d128<<<(tot_warps + 7u) >> 3u, 256, 0, e->stream>>>(
                        e->fp8_pf.d_c0, e->fp8_pf.d_sx, e->fp8_pf.d_sw[fused_qkva_sw],
                        L.q_proj.d_bias, L.k_proj.d_bias, L.v_proj.d_bias,
                        has_sep_agate ? L.agate_proj.d_bias : nullptr,
                        d_q_bf, d_ag_bf, qn_ptr, kn_ptr,
                        L.d_rope_inv_freq, lk_cache, lk_scale, lv_cache, lv_scale,
                        M, e->q_heads_loc, e->kv_heads_loc, rdim,
                        L.q_proj.N, L.k_proj.N, L.v_proj.N, fused_qkva_ntot,
                        L.fused_q_gate ? 1u : 0u, has_sep_agate ? 1u : 0u,
                        start_pos, max_seq, slot, static_cast<uint32_t>(e->opts.kv_mode),
                        e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u, apply_rope,
                        eff_rope_theta, L.rope_scale, L.rope_mscale);
                    cudaEventRecord(e->fp8_pf.ev_sw_done[fused_qkva_sw], e->stream);
                } else {
                    k_mega_qknorm_rope_kv_append_bf16_d128<<<(tot_warps + 7u) >> 3u, 256, 0, e->stream>>>(
                        d_q_bf, d_qg_bf, L.fused_q_gate ? d_ag_bf : nullptr,
                        d_k_bf, d_v_bf, qn_ptr, kn_ptr,
                        L.d_rope_inv_freq, lk_cache, lk_scale, lv_cache, lv_scale,
                        M, e->q_heads_loc, e->kv_heads_loc, rdim,
                        start_pos, max_seq, slot, static_cast<uint32_t>(e->opts.kv_mode),
                        e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u, apply_rope,
                        eff_rope_theta, L.rope_scale, L.rope_mscale);
                }
                const uint32_t win = L.is_sliding ? L.window : 0u;
                const bool o_is_h32 = (L.o_proj.kind == MAT_JANGH2 && L.o_proj.had_block == 32u);
                const bool o_will_use_fp8_res =
                    ((!(e->roce && e->opts.tp_world_size > 1u) && H <= 8192u) ||
                     (e->roce && e->opts.tp_world_size > 1u && (H & 31u) == 0u && e->fp8_pf.roce_c0_mxfp8_fn != nullptr)) &&
                    e->fp8_pf.matrix_fp8_eligible(L.o_proj) && !L.o_proj.d_signs;
                const bool can_direct_fp8 =
                    o_will_use_fp8_res && (e->kv_heads_loc == 1u) && ((M & 15u) == 0u) && !o_is_h32 &&
                    ((e->q_heads_loc == 16u && (gqa_pf == 16u)) || (e->q_heads_loc == 8u && (gqa_pf == 8u))) &&
                    e->fp8_pf.ensure(M, std::max(L.o_proj.N, H), L.o_proj.K, e->stream);
                const bool can_bf16_out =
                    o_will_use_fp8_res && !can_direct_fp8 &&
                    (L.o_proj.K == e->q_heads_loc * HD) && ((L.o_proj.K & 7u) == 0u);
                if ((gqa_pf % 16u) == 0u) {
                    const dim3 gqa_grid((M + 7u) >> 3u, e->kv_heads_loc * (gqa_pf >> 4u));
                    if (can_direct_fp8) {
                        if (e->opts.kv_mode == BE_KV_FP8_DEFAULT)
                            k_gqa_tc_flash_prefill_d128<16, true, true, 2><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, lk_scale, lv_cache, lv_scale, d_ag_bf, e->fp8_pf.d_x_fp8, e->fp8_pf.d_sx, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        else
                            k_gqa_tc_flash_prefill_d128<16, false, true, 2><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, nullptr, lv_cache, nullptr, d_ag_bf, e->fp8_pf.d_x_fp8, e->fp8_pf.d_sx, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        attn_out_is_fp8 = true;
                    } else if (can_bf16_out) {
                        if (e->opts.kv_mode == BE_KV_FP8_DEFAULT)
                            k_gqa_tc_flash_prefill_d128<16, true, true, 1><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, lk_scale, lv_cache, lv_scale, d_ag_bf, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        else
                            k_gqa_tc_flash_prefill_d128<16, false, true, 1><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, nullptr, lv_cache, nullptr, d_ag_bf, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        attn_out_is_bf16 = true;
                    } else {
                        if (e->opts.kv_mode == BE_KV_FP8_DEFAULT)
                            k_gqa_tc_flash_prefill_d128<16, true, true, 0><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, lk_scale, lv_cache, lv_scale, d_ag_bf, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        else
                            k_gqa_tc_flash_prefill_d128<16, false, true, 0><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, nullptr, lv_cache, nullptr, d_ag_bf, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                    }
                } else {
                    const dim3 gqa_grid((M + 15u) >> 4u, e->kv_heads_loc * (gqa_pf >> 3u));
                    if (can_direct_fp8) {
                        if (e->opts.kv_mode == BE_KV_FP8_DEFAULT)
                            k_gqa_tc_flash_prefill_d128<8, true, true, 2><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, lk_scale, lv_cache, lv_scale, d_ag_bf, e->fp8_pf.d_x_fp8, e->fp8_pf.d_sx, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        else
                            k_gqa_tc_flash_prefill_d128<8, false, true, 2><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, nullptr, lv_cache, nullptr, d_ag_bf, e->fp8_pf.d_x_fp8, e->fp8_pf.d_sx, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        attn_out_is_fp8 = true;
                    } else if (can_bf16_out) {
                        if (e->opts.kv_mode == BE_KV_FP8_DEFAULT)
                            k_gqa_tc_flash_prefill_d128<8, true, true, 1><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, lk_scale, lv_cache, lv_scale, d_ag_bf, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        else
                            k_gqa_tc_flash_prefill_d128<8, false, true, 1><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, nullptr, lv_cache, nullptr, d_ag_bf, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        attn_out_is_bf16 = true;
                    } else {
                        if (e->opts.kv_mode == BE_KV_FP8_DEFAULT)
                            k_gqa_tc_flash_prefill_d128<8, true, true, 0><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, lk_scale, lv_cache, lv_scale, d_ag_bf, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        else
                            k_gqa_tc_flash_prefill_d128<8, false, true, 0><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf, lk_cache, nullptr, lv_cache, nullptr, d_ag_bf, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                    }
                }
                e->cur_launches += 2u;
                ran_tc_flash = true;
            } else if (!e->exact_prefill_parity && M >= 17u && !L.qk_norm_full_row && !L.interleaved_rope && !d_start_pos &&
                (e->opts.kv_mode == BE_KV_FP8_DEFAULT || e->opts.kv_mode == BE_KV_BF16) &&
                (HD == 64u || HD == 128u || HD == 256u)) {
                __nv_bfloat16* d_q_bf16 = e->fp8_pf.ensure_q_bf16(static_cast<size_t>(M) * e->q_heads_loc * HD);
                if (d_q_bf16) {
                    using namespace bloodengine::spark::prefill;
                    const float* qn_ptr = L.d_q_norm ? L.d_q_norm : (e->has_qk_norm ? e->d_unit_norm : nullptr);
                    const float* kn_ptr = L.d_k_norm ? L.d_k_norm : (e->has_qk_norm ? e->d_unit_norm : nullptr);
                    k_mega_qknorm_rope_kv_append<<<dim3(e->q_heads_loc + e->kv_heads_loc, M), 32, 0, e->stream>>>(
                        e->d_q, L.fused_q_gate ? e->d_gate : nullptr, L.fused_q_gate ? e->d_agate : nullptr,
                        e->d_k, e->d_v, d_q_bf16,
                        qn_ptr, kn_ptr,
                        L.d_rope_inv_freq, lk_cache, lk_scale, lv_cache, lv_scale,
                        M, e->q_heads_loc, e->kv_heads_loc, HD, rdim,
                        start_pos, nullptr, max_seq, slot, static_cast<uint32_t>(e->opts.kv_mode),
                        e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u, apply_rope,
                        eff_rope_theta, L.rope_scale, L.rope_mscale);
                    const uint32_t gqa = e->q_heads_loc / e->kv_heads_loc;
                    const uint32_t win = L.is_sliding ? L.window : 0u;
                    if (HD == 128u && (gqa % 16u) == 0u) {
                        const dim3 gqa_grid((M + 7u) >> 3u, e->kv_heads_loc * (gqa >> 4u));
                        if (e->opts.kv_mode == BE_KV_FP8_DEFAULT)
                            k_gqa_tc_flash_prefill_d128<16, true, false, 0><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf16, lk_cache, lk_scale, lv_cache, lv_scale, gate_ptr, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        else
                            k_gqa_tc_flash_prefill_d128<16, false, false, 0><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf16, lk_cache, nullptr, lv_cache, nullptr, gate_ptr, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                    } else if (HD == 128u && (gqa % 8u) == 0u) {
                        const dim3 gqa_grid((M + 15u) >> 4u, e->kv_heads_loc * (gqa >> 3u));
                        if (e->opts.kv_mode == BE_KV_FP8_DEFAULT)
                            k_gqa_tc_flash_prefill_d128<8, true, false, 0><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf16, lk_cache, lk_scale, lv_cache, lv_scale, gate_ptr, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        else
                            k_gqa_tc_flash_prefill_d128<8, false, false, 0><<<gqa_grid, 256, 0, e->stream>>>(d_q_bf16, lk_cache, nullptr, lv_cache, nullptr, gate_ptr, e->d_attn, nullptr, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                    } else {
                        const uint32_t h_tiles = (gqa + 3u) >> 2u;
                        const dim3 tc_grid((M + 15u) >> 4u, e->kv_heads_loc * h_tiles);
                        if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                            if (HD == 64u)       k_spark_tc_flash_prefill<64,  true><<<tc_grid, 128, 0, e->stream>>>(d_q_bf16, lk_cache, lk_scale, lv_cache, lv_scale, gate_ptr, e->d_attn, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                            else if (HD == 128u) k_spark_tc_flash_prefill<128, true><<<tc_grid, 128, 0, e->stream>>>(d_q_bf16, lk_cache, lk_scale, lv_cache, lv_scale, gate_ptr, e->d_attn, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                            else                 k_spark_tc_flash_prefill<256, true><<<tc_grid, 128, 0, e->stream>>>(d_q_bf16, lk_cache, lk_scale, lv_cache, lv_scale, gate_ptr, e->d_attn, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        } else {
                            if (HD == 64u)       k_spark_tc_flash_prefill<64,  false><<<tc_grid, 128, 0, e->stream>>>(d_q_bf16, lk_cache, nullptr, lv_cache, nullptr, gate_ptr, e->d_attn, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                            else if (HD == 128u) k_spark_tc_flash_prefill<128, false><<<tc_grid, 128, 0, e->stream>>>(d_q_bf16, lk_cache, nullptr, lv_cache, nullptr, gate_ptr, e->d_attn, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                            else                 k_spark_tc_flash_prefill<256, false><<<tc_grid, 128, 0, e->stream>>>(d_q_bf16, lk_cache, nullptr, lv_cache, nullptr, gate_ptr, e->d_attn, M, e->q_heads_loc, e->kv_heads_loc, start_pos, max_seq, slot, attn_scale, e->attn_softcap, win);
                        }
                    }
                    e->cur_launches += 2u;
                    ran_tc_flash = true;
                }
            }
#endif
            if (!ran_tc_flash) {
                bool ran_mega_prep = false;
#ifdef BE_HAS_CUBLASLT
                if (!L.qk_norm_full_row && !L.interleaved_rope && HD <= 256u && (HD & 31u) == 0u) {
                    using namespace bloodengine::spark::prefill;
                    const float* qn_ptr = L.d_q_norm ? L.d_q_norm : (e->has_qk_norm ? e->d_unit_norm : nullptr);
                    const float* kn_ptr = L.d_k_norm ? L.d_k_norm : (e->has_qk_norm ? e->d_unit_norm : nullptr);
                    k_mega_qknorm_rope_kv_append<<<dim3(e->q_heads_loc + e->kv_heads_loc, M), 32, 0, e->stream>>>(
                        e->d_q, L.fused_q_gate ? e->d_gate : nullptr, L.fused_q_gate ? e->d_agate : nullptr,
                        e->d_k, e->d_v, nullptr,
                        qn_ptr, kn_ptr,
                        L.d_rope_inv_freq, lk_cache, lk_scale, lv_cache, lv_scale,
                        M, e->q_heads_loc, e->kv_heads_loc, HD, rdim,
                        start_pos, d_start_pos, max_seq, slot, static_cast<uint32_t>(e->opts.kv_mode),
                        e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u, apply_rope,
                        eff_rope_theta, L.rope_scale, L.rope_mscale);
                    e->cur_launches++;
                    ran_mega_prep = true;
                }
#endif
                if (!ran_mega_prep) {
                    if (L.fused_q_gate) {
                        size_t tot = static_cast<size_t>(M) * e->q_heads_loc * HD;
                        k_eng_split_q_gate_f32<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(
                            e->d_gate, e->d_q, e->d_agate, M, e->q_heads_loc, HD);
                        e->cur_launches++;
                    }
                    const bool split_qk = e->post_norm_only && L.qk_norm_full_row && e->opts.tp_world_size > 1u;
                    if (split_qk) {
                        // Reuse the idle attention output for two FP32 sums per token.
                        const uint32_t ws = e->opts.tp_world_size, rank = e->opts.tp_rank;
                        const uint32_t nq = e->q_heads_loc * HD, nk = e->kv_heads_loc * HD;
                        const uint32_t k_start = (rank * e->info.num_kv_heads / ws) * HD;
                        k_eng_qk_squares<<<dim3(M, 2), 256, 0, e->stream>>>(e->d_q, e->d_k, e->d_attn, nq, nk);
                        if (!check_roce_rc(e, be_roce_allreduce_f32(e->roce, e->d_attn, 2u * M, e->stream), "qk_norm")) return false;
                        k_eng_qk_scale<<<dim3(M, 2), 256, 0, e->stream>>>(
                            e->d_q, e->d_k, L.d_q_norm + rank * nq, L.d_k_norm + k_start, e->d_attn, nq, nk, ws, e->rms_eps);
                        e->cur_launches += 3u;
                    } else if (e->has_qk_norm || L.d_q_norm) {
                        if (L.qk_norm_full_row) {
                            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(e->d_q, L.d_q_norm, e->d_q, M, e->q_heads_loc * HD, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
                        } else {
                            k_eng_head_rmsnorm<<<dim3(e->q_heads_loc, M), 32, 0, e->stream>>>(
                                e->d_q, L.d_q_norm, M, e->q_heads_loc, HD, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
                        }
                        e->cur_launches++;
                    }
                    if (!split_qk && (e->has_qk_norm || L.d_k_norm)) {
                        if (L.qk_norm_full_row) {
                            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(e->d_k, L.d_k_norm, e->d_k, M, e->kv_heads_loc * HD, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
                        } else {
                            k_eng_head_rmsnorm<<<dim3(e->kv_heads_loc, M), 32, 0, e->stream>>>(
                                e->d_k, L.d_k_norm, M, e->kv_heads_loc, HD, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
                        }
                        e->cur_launches++;
                    }
                    if (apply_rope) {
                        k_eng_rope_rows<<<dim3(e->q_heads_loc, M), 128, 0, e->stream>>>(
                            e->d_q, L.d_rope_inv_freq, M, e->q_heads_loc, HD, rdim, start_pos, d_start_pos,
                            eff_rope_theta, L.rope_scale, L.rope_mscale, L.interleaved_rope ? 1u : 0u);
                        k_eng_rope_rows<<<dim3(e->kv_heads_loc, M), 128, 0, e->stream>>>(
                            e->d_k, L.d_rope_inv_freq, M, e->kv_heads_loc, HD, rdim, start_pos, d_start_pos,
                            eff_rope_theta, L.rope_scale, L.rope_mscale, L.interleaved_rope ? 1u : 0u);
                        e->cur_launches += 2u;
                    }
                }

                /* Append K/V (if not already fused above) and run SDPA (64-CTA Split-KV for HD==128!) */
                const uint32_t gph = HD >> 5u;
                const uint32_t win = L.is_sliding ? L.window : 0u;
                if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                    if (!ran_mega_prep) {
                        k_eng_kv_append_fp8<<<dim3(e->kv_heads_loc * gph, M), 32, 0, e->stream>>>(
                            e->d_k, e->d_v, reinterpret_cast<uint8_t*>(lk_cache), lk_scale,
                            reinterpret_cast<uint8_t*>(lv_cache), lv_scale,
                            M, start_pos, d_start_pos, e->kv_heads_loc, HD, max_seq, slot);
                        e->cur_launches++;
                    }
                    bool ran_split = false;
#ifdef BE_HAS_BLACKWELL
                    if (e->bw_ctx && e->bw_caps.is_blackwell && M == 1u &&
                        HD >= 32u && HD <= 256u && (HD & 31u) == 0u) {
                        if (be_bw_fp8_splitk_sdpa_f32(
                                e->bw_ctx, e->stream, e->d_q,
                                reinterpret_cast<const uint8_t*>(lk_cache), lk_scale,
                                reinterpret_cast<const uint8_t*>(lv_cache), lv_scale,
                                gate_ptr, e->d_attn, start_pos, d_start_pos, max_seq, slot,
                                e->q_heads_loc, e->kv_heads_loc, HD, attn_scale, e->attn_softcap, win) == BE_OK) {
                            e->cur_launches += 2u;
                            ran_split = true;
                        }
                    }
#endif
#ifdef BE_HAS_CUBLASLT
                    if (!ran_split && M <= 16u && HD <= 256u) {
                        const uint32_t num_splits = spark_plan_sdpa_splits(HD, max_seq, win);
                        float* sbuf = e->fp8_pf.ensure_split_buf(static_cast<size_t>(M) * e->q_heads_loc * num_splits * (2u + HD));
                        if (sbuf) {
                            using namespace bloodengine::spark::prefill;
                            const uint32_t gqa = e->q_heads_loc / e->kv_heads_loc;
                            const uint32_t h_tiles = (gqa + 15u) >> 4u;
                            if (!e->exact_prefill_parity && HD == 128u && e->attn_tiles && gqa >= 16u && (gqa & 15u) == 0u) {
                                k_tc_sdpa_tiles_part_d128<true><<<dim3(num_splits, e->kv_heads_loc * h_tiles, (M + 6u) >> 2u), 128, 0, e->stream>>>(
                                    e->d_q, lk_cache, lk_scale, lv_cache, lv_scale, sbuf,
                                    M, e->q_heads_loc, e->kv_heads_loc, start_pos, d_start_pos,
                                    max_seq, slot, attn_scale, e->attn_softcap, win, num_splits);
                            } else if (HD == 128u) {
                                k_mega_sdpa_splitkv_part_d128<true><<<dim3(num_splits, e->kv_heads_loc * h_tiles, M), 256, 0, e->stream>>>(
                                    e->d_q, lk_cache, lk_scale, lv_cache, lv_scale, sbuf,
                                    M, e->q_heads_loc, e->kv_heads_loc, start_pos, d_start_pos,
                                    max_seq, slot, attn_scale, e->attn_softcap, win, num_splits);
                            } else {
                                k_mega_sdpa_splitkv_part<true><<<dim3(num_splits, e->kv_heads_loc * h_tiles, M), 256, 0, e->stream>>>(
                                    e->d_q, lk_cache, lk_scale, lv_cache, lv_scale, sbuf,
                                    M, e->q_heads_loc, e->kv_heads_loc, HD, start_pos, d_start_pos,
                                    max_seq, slot, attn_scale, e->attn_softcap, win, num_splits);
                            }
                            const bool fuse_o_q8 = !e->post_norm_only && e->d_xq8 &&
                                L.o_proj.K <= e->xq8_max_k && L.o_proj.K == e->q_heads_loc * HD &&
                                (HD & 63u) == 0u && dp4a_affine_ok(L.o_proj);
                            k_mega_sdpa_splitkv_merge<<<(M * e->q_heads_loc + 7u) >> 3u, 256, 0, e->stream>>>(
                                sbuf, gate_ptr, fuse_o_q8 ? static_cast<float*>(nullptr) : e->d_attn,
                                M, e->q_heads_loc, HD, num_splits,
                                fuse_o_q8 ? e->d_xq8 : static_cast<int8_t*>(nullptr),
                                fuse_o_q8 ? e->d_xsc : static_cast<float*>(nullptr),
                                fuse_o_q8 ? e->d_xsum : static_cast<float*>(nullptr));
                            if (fuse_o_q8) attn_q8_ready = true;
                            e->cur_launches += 2u;
                            ran_split = true;
                        }
                    }
#endif
                    if (!ran_split) {
                        k_eng_sdpa_fp8<<<dim3(e->q_heads_loc, M), 32, 0, e->stream>>>(
                            e->d_q, reinterpret_cast<const uint8_t*>(lk_cache), lk_scale,
                            reinterpret_cast<const uint8_t*>(lv_cache), lv_scale, gate_ptr, e->d_attn,
                            M, start_pos, d_start_pos, e->q_heads_loc, e->kv_heads_loc, HD,
                            max_seq, slot, attn_scale, e->attn_softcap, win);
                        e->cur_launches++;
                    }
                } else if (e->opts.kv_mode == BE_KV_BF16) {
                    if (!ran_mega_prep) {
                        uint32_t kv_stride = e->kv_heads_loc * HD;
                        k_eng_kv_append_bf16<<<dim3((kv_stride + 255) / 256, M), 256, 0, e->stream>>>(
                            e->d_k, e->d_v, reinterpret_cast<__nv_bfloat16*>(lk_cache),
                            reinterpret_cast<__nv_bfloat16*>(lv_cache),
                            M, start_pos, d_start_pos, e->kv_heads_loc, HD, max_seq, slot);
                        e->cur_launches++;
                    }
                    bool ran_split = false;
#ifdef BE_HAS_CUBLASLT
                    if (M <= 16u && HD == 128u) {
                        const uint32_t num_splits = spark_plan_sdpa_splits(HD, max_seq, win);
                        float* sbuf = e->fp8_pf.ensure_split_buf(static_cast<size_t>(M) * e->q_heads_loc * num_splits * 130u);
                        if (sbuf) {
                            using namespace bloodengine::spark::prefill;
                            const uint32_t gqa = e->q_heads_loc / e->kv_heads_loc;
                            const uint32_t h_tiles = (gqa + 15u) >> 4u;
                            if (!e->exact_prefill_parity && e->attn_tiles && gqa >= 16u && (gqa & 15u) == 0u) {
                                k_tc_sdpa_tiles_part_d128<false><<<dim3(num_splits, e->kv_heads_loc * h_tiles, (M + 6u) >> 2u), 128, 0, e->stream>>>(
                                    e->d_q, lk_cache, nullptr, lv_cache, nullptr, sbuf,
                                    M, e->q_heads_loc, e->kv_heads_loc, start_pos, d_start_pos,
                                    max_seq, slot, attn_scale, e->attn_softcap, win, num_splits);
                            } else {
                                k_mega_sdpa_splitkv_part_d128<false><<<dim3(num_splits, e->kv_heads_loc * h_tiles, M), 256, 0, e->stream>>>(
                                    e->d_q, lk_cache, nullptr, lv_cache, nullptr, sbuf,
                                    M, e->q_heads_loc, e->kv_heads_loc, start_pos, d_start_pos,
                                    max_seq, slot, attn_scale, e->attn_softcap, win, num_splits);
                            }
                            const bool fuse_o_q8 = !e->post_norm_only && e->d_xq8 &&
                                L.o_proj.K <= e->xq8_max_k && L.o_proj.K == e->q_heads_loc * HD &&
                                (HD & 63u) == 0u && dp4a_affine_ok(L.o_proj);
                            k_mega_sdpa_splitkv_merge<<<(M * e->q_heads_loc + 7u) >> 3u, 256, 0, e->stream>>>(
                                sbuf, gate_ptr, fuse_o_q8 ? static_cast<float*>(nullptr) : e->d_attn,
                                M, e->q_heads_loc, HD, num_splits,
                                fuse_o_q8 ? e->d_xq8 : static_cast<int8_t*>(nullptr),
                                fuse_o_q8 ? e->d_xsc : static_cast<float*>(nullptr),
                                fuse_o_q8 ? e->d_xsum : static_cast<float*>(nullptr));
                            if (fuse_o_q8) attn_q8_ready = true;
                            e->cur_launches += 2u;
                            ran_split = true;
                        }
                    }
#endif
                    if (!ran_split) {
                        k_eng_sdpa_bf16<<<dim3(e->q_heads_loc, M), 32, 0, e->stream>>>(
                            e->d_q, reinterpret_cast<const __nv_bfloat16*>(lk_cache),
                            reinterpret_cast<const __nv_bfloat16*>(lv_cache), gate_ptr, e->d_attn,
                            M, start_pos, d_start_pos, e->q_heads_loc, e->kv_heads_loc, HD,
                            max_seq, slot, attn_scale, e->attn_softcap, win);
                        e->cur_launches++;
                    }
                } else {
                    if (!ran_mega_prep) {
                        k_eng_kv_append_tq4<<<dim3(e->kv_heads_loc * gph, M), 32, 0, e->stream>>>(
                            e->d_k, e->d_v, reinterpret_cast<uint32_t*>(lk_cache), lk_scale,
                            reinterpret_cast<uint32_t*>(lv_cache), lv_scale,
                            M, start_pos, d_start_pos, e->kv_heads_loc, HD, max_seq, slot);
                        e->cur_launches++;
                    }
                    k_eng_sdpa_tq4<<<dim3(e->q_heads_loc, M), 32, 0, e->stream>>>(
                        e->d_q, reinterpret_cast<const uint32_t*>(lk_cache), lk_scale,
                        reinterpret_cast<const uint32_t*>(lv_cache), lv_scale, gate_ptr, e->d_attn,
                        M, start_pos, d_start_pos, e->q_heads_loc, e->kv_heads_loc, HD,
                        max_seq, slot, attn_scale, e->attn_softcap, win);
                    e->cur_launches++;
                }
            }
            e->prof_mark(be_engine::PB_QKV);
#ifdef BE_HAS_CUBLASLT
            if (attn_out_is_fp8) {
                e->fp8_pf.last_x_tag = e->d_attn;
                e->fp8_pf.last_x_M   = M;
                e->fp8_pf.last_x_K   = L.o_proj.K;
                e->fp8_pf.last_x_h32 = false;
            } else {
                e->fp8_pf.invalidate_x_cache();
            }
#endif
            if (e->post_norm_only) {
                // OLMo 2 normalizes each complete projection before adding it.
                // The fused residual paths would normalize the MLP input as well.
                auto add_projection = [&](const BeMatrix& w, const float* input, float* out, const float* norm) {
                    run_linear(e, w, input, out, M);
                    if (!roce_allreduce_hidden(e, out, M, H)) return false;
                    k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(out, norm, out, M, H, e->post_norm_eps, 0u);
                    const size_t n = static_cast<size_t>(M) * H;
                    k_eng_add_scaled_f32<<<static_cast<unsigned>((n + 255) / 256), 256, 0, e->stream>>>(
                        e->d_x, out, e->residual_mult, n);
                    e->cur_launches += 2u;
#ifdef BE_HAS_CUBLASLT
                    e->fp8_pf.invalidate_x_cache();
#endif
                    return true;
                };
                if (!add_projection(L.o_proj, e->d_attn, e->d_o, L.d_post_attn_norm)) return false;
                e->prof_mark(be_engine::PB_MOE_MLP);
                run_linear(e, L.gate_proj, e->d_x, e->d_gate, M);
                run_linear(e, L.up_proj, e->d_x, e->d_up, M);
                const size_t mid = static_cast<size_t>(M) * L.gate_proj.N;
                k_eng_mlp_act_f32<<<static_cast<unsigned>((mid + 255) / 256), 256, 0, e->stream>>>(
                    e->d_gate, e->d_up, e->d_act, mid, e->mlp_act, 10.0f);
                e->cur_launches++;
                if (!add_projection(L.down_proj, e->d_act, e->d_down, L.d_post_ff_norm)) return false;
                goto after_res2_norm;
            }
            bool ran_o_res_norm = false;
            const BeMatrix* pf_ff_w  = (!L.is_moe) ? &L.gate_proj : nullptr;
#ifdef BE_HAS_CUBLASLT
            const float* post_attn_w = (e->has_sandwich_norm && L.d_post_attn_norm && L.d_pre_ff_norm) ? L.d_post_attn_norm : nullptr;
            const float* next_ff_w   = (e->has_sandwich_norm && L.d_post_attn_norm && L.d_pre_ff_norm) ? L.d_pre_ff_norm : L.d_post_attn_norm;
            const bool   next_ff_h32 = (!L.is_moe && L.gate_proj.kind == MAT_JANGH2 && L.gate_proj.had_block == 32u);
            const bool ff_only_fp8 = (!L.is_moe) && (next_ff_w != nullptr) &&
                e->fp8_pf.matrix_fp8_eligible(L.gate_proj) && e->fp8_pf.matrix_fp8_eligible(L.up_proj) &&
                !L.gate_proj.d_bias && !L.up_proj.d_bias && (L.gate_proj.N == L.up_proj.N) &&
                ((L.up_proj.kind == MAT_JANGH2 && L.up_proj.had_block == 32u) == next_ff_h32);
            if (!e->exact_prefill_parity && M >= 17u && !(e->roce && e->opts.tp_world_size > 1u) && H <= 8192u) {
                ran_o_res_norm = e->fp8_pf.linear_residual_norm(
                    L.o_proj, e->d_iq_grids, e->d_attn, use_bf16_x_pf ? static_cast<void*>(e->d_x_bf16) : static_cast<void*>(e->d_x),
                    post_attn_w, next_ff_w, ff_only_fp8 ? nullptr : e->d_norm, e->d_norm,
                    M, e->residual_mult, e->post_norm_eps, e->rms_eps,
                    e->rmsnorm_unit_offset, next_ff_h32, /*write_fp8=*/(next_ff_w != nullptr),
                    pf_ff_w, e->stream, e->cur_launches, use_bf16_x_pf, attn_out_is_bf16);
            } else if (!e->exact_prefill_parity && M >= 17u && e->roce && e->opts.tp_world_size > 1u && (H & 31u) == 0u) {
                ran_o_res_norm = e->fp8_pf.linear_roce_residual_norm(
                    L.o_proj, e->d_iq_grids, e->d_attn, use_bf16_x_pf ? static_cast<void*>(e->d_x_bf16) : static_cast<void*>(e->d_x),
                    post_attn_w, next_ff_w, ff_only_fp8 ? nullptr : e->d_norm, e->d_norm,
                    M, e->residual_mult, e->post_norm_eps, e->rms_eps,
                    e->rmsnorm_unit_offset, next_ff_h32, /*write_fp8=*/(next_ff_w != nullptr && !L.is_moe),
                    pf_ff_w, e->stream, e->cur_launches, use_bf16_x_pf, attn_out_is_bf16);
            }
#endif
            if (!ran_o_res_norm) {
                if (attn_q8_ready) {
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.o_proj.d_w),
                        reinterpret_cast<const __nv_bfloat16*>(L.o_proj.d_s),
                        reinterpret_cast<const __nv_bfloat16*>(L.o_proj.d_b),
                        e->d_xq8, e->d_xsc, e->d_xsum, e->d_o,
                        M, L.o_proj.N, L.o_proj.K, L.o_proj.bits, L.o_proj.gs, L.o_proj.wpr, e->stream, true);
                    e->cur_launches++;
                    if (L.o_proj.d_bias) {
                        size_t tot = static_cast<size_t>(M) * L.o_proj.N;
                        k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(e->d_o, L.o_proj.d_bias, M, L.o_proj.N);
                        e->cur_launches++;
                    }
                } else {
                    run_linear(e, L.o_proj, e->d_attn, e->d_o, M, true, (M >= 17u) ? pf_ff_w : nullptr);
                }
            }
            if (ran_o_res_norm) {
                goto after_res1_norm;
            }
        }

        // GDN and ShortConv already compute the complete projection on every rank.
        if ((L.kind == LAYER_ATTN || L.kind == LAYER_MLA) && e->opts.tp_world_size > 1u && L.o_needs_allreduce) {
            if (!e->roce) {
                if (!roce_allreduce_hidden(e, e->d_o, M, H)) return false;
            } else {
                /* 1-Launch PDL Super-Megakernel: F32 -> BF16-wire RoCE AR (13.3 KiB <= 16 KiB single doorbell!)
                 * + optional sandwich post_attn_norm + Residual #1 + next pre_ff_norm (+ direct Q8-g64 on M<=16 OR Row-FP8 on M>=17!) */
                e->prof_mark(be_engine::PB_NORM_HC);
                const float* post_attn_w = (e->has_sandwich_norm && L.d_post_attn_norm && L.d_pre_ff_norm) ? L.d_post_attn_norm : nullptr;
                const float* next_ff_w   = (e->has_sandwich_norm && L.d_post_attn_norm && L.d_pre_ff_norm) ? L.d_pre_ff_norm : L.d_post_attn_norm;
                bool mlp_h32 = false;
                if (M <= 16u && next_ff_w && e->d_xq8 && H <= e->xq8_max_k && dp4a_mlp_block_mode(L, mlp_h32)) {
                    if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm_q8(
                        e->roce, e->d_o, e->d_x, post_attn_w, next_ff_w, nullptr,
                        e->d_xq8, e->d_xsc, e->d_xsum, M, H,
                        e->residual_mult, e->post_norm_eps, e->rms_eps,
                        e->rmsnorm_unit_offset ? 1u : 0u, mlp_h32 ? 1u : 0u, e->stream), "attn_o_ar_q8")) return false;
                    e->cur_launches++;
                    x_q8_ready  = true;
                    x_q8_is_h32 = mlp_h32;
                    goto after_res1_norm;
                }
                const bool   next_ff_h32 = (!L.is_moe && L.gate_proj.kind == MAT_JANGH2 && L.gate_proj.had_block == 32u);
                const uint32_t M_pad = (M >= 17u) ? ((M + 15u) & ~15u) : M;
                void*  out_fp8 = nullptr;
                float* out_sx  = nullptr;
#ifdef BE_HAS_CUBLASLT
                if (M >= 17u && next_ff_w && !L.is_moe && e->fp8_pf.ensure(M_pad, std::max(L.gate_proj.N, H), H, e->stream)) {
                    out_fp8 = e->fp8_pf.d_x_fp8;
                    out_sx  = e->fp8_pf.d_sx;
                }
#endif
                if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
                    e->roce, e->d_o, e->d_x, post_attn_w, next_ff_w, e->d_norm, out_fp8, out_sx,
                    M, M_pad, H, e->residual_mult, e->post_norm_eps, e->rms_eps,
                    e->rmsnorm_unit_offset ? 1u : 0u, next_ff_h32 ? 1u : 0u, e->stream), "attn_o_ar")) return false;
                e->cur_launches++;
#ifdef BE_HAS_CUBLASLT
                if (out_fp8) {
                    e->fp8_pf.last_x_tag = e->d_norm;
                    e->fp8_pf.last_x_M   = M;
                    e->fp8_pf.last_x_K   = H;
                    e->fp8_pf.last_x_h32 = next_ff_h32;
                } else {
                    e->fp8_pf.invalidate_x_cache();
                }
#endif
                goto after_res1_norm;
            }
        }

        /* Residual #1 + Pre-FF Norm (1-launch Sandwich+Res+RMSNorm+Q8-g64 on M<=16 DP4A!) */
        e->prof_mark(be_engine::PB_NORM_HC);
        {
            const float* post_attn_w = (e->has_sandwich_norm && L.d_post_attn_norm && L.d_pre_ff_norm) ? L.d_post_attn_norm : nullptr;
            const float* next_ff_w   = (e->has_sandwich_norm && L.d_post_attn_norm && L.d_pre_ff_norm) ? L.d_pre_ff_norm : L.d_post_attn_norm;
            bool mlp_h32 = false;
            if (M <= 16u && next_ff_w && e->d_xq8 && H <= e->xq8_max_k && dp4a_mlp_block_mode(L, mlp_h32)) {
                be_launch_pdl(e->stream, dim3(M), dim3(256u), 0, true,
                    k_eng_sandwich_res_rmsnorm_q8_g64,
                    e->d_x, e->d_o, post_attn_w, next_ff_w, static_cast<float*>(nullptr),
                    e->d_xq8, e->d_xsc, e->d_xsum, M, H,
                    e->residual_mult, e->post_norm_eps, e->rms_eps,
                    e->rmsnorm_unit_offset ? 1u : 0u, mlp_h32 ? 1u : 0u);
                e->cur_launches++;
                x_q8_ready  = true;
                x_q8_is_h32 = mlp_h32;
                goto after_res1_norm;
            }
        }
        if (e->has_sandwich_norm && L.d_post_attn_norm && L.d_pre_ff_norm) {
            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(e->d_o, L.d_post_attn_norm, e->d_o, M, H, e->post_norm_eps, e->rmsnorm_unit_offset ? 1u : 0u);
            k_eng_add_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                e->d_x, e->d_o, L.d_pre_ff_norm, e->d_norm, M, H, e->residual_mult, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
            e->cur_launches += 2u;
        } else {
            k_eng_add_rmsnorm_rows<<<M, 256, 0, e->stream>>>(
                e->d_x, e->d_o, L.d_post_attn_norm, e->d_norm, M, H, e->residual_mult, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
            e->cur_launches++;
        }
#ifdef BE_HAS_CUBLASLT
        e->fp8_pf.invalidate_x_cache();
#endif
        after_res1_norm:;

        /* MLP / Sparse MoE */
        e->prof_mark(be_engine::PB_MOE_MLP);
        if (L.is_moe && L.strata_offloaded && e->strata_offload_active && e->strata_pool) {
#if defined(__CUDACC__)
            const uint32_t E = e->info.num_experts;
            const uint32_t K_top = e->info.top_k;
            const uint32_t ei = L.moe_inter_loc;
            const size_t need_mk = static_cast<size_t>(M) * K_top;
            if (!spark_ensure_strata_ids_pin_scratch(e, need_mk)) {
                return false;
            }
            if (M == 1u && E <= 512u && K_top <= 32u &&
                (L.moe_router.kind == MAT_BF16 || L.moe_router.kind == MAT_BF12 || L.moe_router.kind == MAT_F32)) {
                const uint32_t rfmt = (L.moe_router.kind == MAT_BF16) ? 1u : ((L.moe_router.kind == MAT_BF12) ? 2u : 0u);
                k_eng_moe_fused_router_topk<<<1, 256, 0, e->stream>>>(
                    L.moe_router.d_w, L.moe_router.d_bias, L.d_expert_bias, e->d_norm, e->d_moe_ids, e->d_moe_w,
                    E, H, K_top, rfmt, e->moe_norm_topk ? 1u : 0u, L.moe_use_sigmoid ? 1u : 0u, e->moe_groups);
                e->cur_launches++;
            } else {
                run_linear(e, L.moe_router, e->d_norm, e->d_moe_logits, M);
                k_eng_moe_route_batch<<<M, 256, 0, e->stream>>>(
                    e->d_moe_logits, L.d_expert_bias, e->d_moe_ids, e->d_moe_w,
                    M, E, K_top, L.moe_use_sigmoid ? 1u : (e->moe_norm_topk ? 0u : 2u), 1.0f, e->moe_groups);
                e->cur_launches++;
            }
            cudaMemcpyAsync(e->h_strata_ids_pin, e->d_moe_ids, need_mk * sizeof(uint32_t), cudaMemcpyDeviceToHost, e->stream);
            cudaStreamSynchronize(e->stream);

            if (M > 1u && e->strata_prefill_hist.size() == static_cast<size_t>(e->layers.size()) * E) {
                uint32_t* lhist = e->strata_prefill_hist.data() + static_cast<size_t>(li) * E;
                for (size_t i = 0u; i < need_mk; ++i) {
                    const uint32_t eid = e->h_strata_ids_pin[i];
                    if (eid < E) {
                        lhist[eid] += 1u;
                    }
                }
                if (li == 0u) e->strata_prefill_routed += M;
                e->strata_prefill_dirty = true;
            }

            /* Predict L+1 and L+2 lookahead experts from live prefill/decode frequency profile. */
            uint32_t l1_pred[32]{};
            uint32_t l2_pred[32]{};
            uint32_t l1_cnt = 0u, l2_cnt = 0u;
            const uint32_t max_pred = std::min<uint32_t>(K_top, 16u);
            auto fill_lookahead = [&](uint32_t target_li, uint32_t* dst, uint32_t& out_c) {
                out_c = 0u;
                if (target_li >= e->layers.size() || !e->layers[target_li].strata_offloaded) return;
                if (e->strata_prefill_hist.size() == static_cast<size_t>(e->layers.size()) * E) {
                    const uint32_t* th = e->strata_prefill_hist.data() + static_cast<size_t>(target_li) * E;
                    for (uint32_t p = 0u; p < max_pred; ++p) {
                        uint32_t best_c = 0u;
                        uint32_t best_e = E;
                        for (uint32_t ex = 0u; ex < E; ++ex) {
                            bool dup = false;
                            for (uint32_t q = 0u; q < out_c; ++q) if (dst[q] == ex) { dup = true; break; }
                            if (!dup && th[ex] > best_c) { best_c = th[ex]; best_e = ex; }
                        }
                        if (best_e < E) dst[out_c++] = best_e;
                    }
                }
                for (size_t i = 0u; out_c < max_pred && i < need_mk; ++i) {
                    const uint32_t eid = e->h_strata_ids_pin[i];
                    if (eid >= E) continue;
                    bool dup = false;
                    for (uint32_t q = 0u; q < out_c; ++q) if (dst[q] == eid) { dup = true; break; }
                    if (!dup) dst[out_c++] = eid;
                }
            };
            fill_lookahead(li + 1u, l1_pred, l1_cnt);
            fill_lookahead(li + 2u, l2_pred, l2_cnt);

            const uint32_t num_vslots = std::max<uint32_t>(e->strata_pool->telemetry().num_vram_slots, K_top);
            std::vector<uint8_t> wave_seen(E, 0u);
            std::vector<uint32_t> wave_list;
            wave_list.reserve(num_vslots);

            uint32_t m_cur = 0u;
            while (m_cur < M) {
                wave_list.clear();
                uint32_t m_end = m_cur;
                while (m_end < M) {
                    uint32_t add_new = 0u;
                    for (uint32_t k = 0u; k < K_top; ++k) {
                        const uint32_t eid = e->h_strata_ids_pin[static_cast<size_t>(m_end) * K_top + k];
                        if (eid >= E) return false;
                        if (!wave_seen[eid]) { wave_seen[eid] = 2u; ++add_new; }
                    }
                    const bool fits = (wave_list.size() + add_new <= num_vslots);
                    for (uint32_t k = 0u; k < K_top; ++k) {
                        const uint32_t eid = e->h_strata_ids_pin[static_cast<size_t>(m_end) * K_top + k];
                        if (wave_seen[eid] == 2u) {
                            if (fits) { wave_seen[eid] = 1u; wave_list.push_back(eid); }
                            else      { wave_seen[eid] = 0u; }
                        }
                    }
                    if (!fits) {
                        if (m_end == m_cur) return false;
                        break;
                    }
                    ++m_end;
                }
                for (uint32_t u : wave_list) wave_seen[u] = 0u;

                const uint32_t m_chunk = m_end - m_cur;
                const bool is_last_wave = (m_end == M);
                const auto sres = e->strata_pool->resolve_layer_batch(
                    li, e->h_strata_ids_pin + static_cast<size_t>(m_cur) * K_top,
                    m_chunk, K_top, e->stream,
                    (is_last_wave && l1_cnt) ? l1_pred : nullptr, is_last_wave ? l1_cnt : 0u,
                    (is_last_wave && l2_cnt) ? l2_pred : nullptr, is_last_wave ? l2_cnt : 0u);
                if (sres.status != 0 || !sres.d_active_ptrs) return false;

                const size_t chunk_act = static_cast<size_t>(m_chunk) * K_top * ei;
                float* d_act_buf = e->d_act;
                const size_t std_act_cap = static_cast<size_t>(e->alloc_m_rows) *
                    std::max<uint32_t>(std::max(e->inter_loc, e->info.hidden_size), K_top * ei);
                if (chunk_act > std_act_cap) {
                    if (!spark_ensure_moe_act_tmp_scratch(e, chunk_act)) return false;
                    d_act_buf = e->d_moe_act_tmp;
                }

                const float* d_x_wave = e->d_norm + static_cast<size_t>(m_cur) * H;
                const float* d_w_wave = e->d_moe_w + static_cast<size_t>(m_cur) * K_top;
                float*       d_y_wave = e->d_down  + static_cast<size_t>(m_cur) * H;

                if (L.moe_exp_kind == MAT_JANG_AFFINE) {
                    bloodengine::spark::sampling::samp_launch_pdl(
                        e->stream, dim3((ei + 3u) / 4u, m_chunk * K_top), dim3(128u), true,
                        k_spark_strata_moe_gu_affine,
                        sres.d_active_ptrs, d_x_wave, d_act_buf,
                        m_chunk, K_top, ei, H, L.moe_bits, L.moe_gs, L.moe_gu_wpr,
                        L.strata_gate_off, L.strata_gate_s_off, L.strata_gate_b_off,
                        L.strata_up_off,   L.strata_up_s_off,   L.strata_up_b_off,
                        e->mlp_act, 10.0f);
                    bloodengine::spark::sampling::samp_launch_pdl(
                        e->stream, dim3((H + 3u) / 4u, m_chunk), dim3(128u), true,
                        k_spark_strata_moe_dn_affine,
                        sres.d_active_ptrs, d_w_wave, d_act_buf, d_y_wave,
                        m_chunk, K_top, H, ei, L.moe_bits, L.moe_gs, L.moe_dn_wpr,
                        L.strata_down_off, L.strata_down_s_off, L.strata_down_b_off);
                } else {
                    bloodengine::spark::sampling::samp_launch_pdl(
                        e->stream, dim3((ei + 3u) / 4u, m_chunk * K_top), dim3(128u), true,
                        k_spark_strata_moe_gu_bf16,
                        sres.d_active_ptrs, d_x_wave, d_act_buf,
                        m_chunk, K_top, ei, H, L.strata_gate_off, L.strata_up_off,
                        e->mlp_act, 10.0f);
                    bloodengine::spark::sampling::samp_launch_pdl(
                        e->stream, dim3((H + 3u) / 4u, m_chunk), dim3(128u), true,
                        k_spark_strata_moe_dn_bf16,
                        sres.d_active_ptrs, d_w_wave, d_act_buf, d_y_wave,
                        m_chunk, K_top, H, ei, L.strata_down_off);
                }
                e->cur_launches += 2u;
                if (!is_last_wave) {
                    /* Ensure compute_stream consumes wave slots before next wave reuses `d_slot_pool`! */
                    cudaStreamSynchronize(e->stream);
                }
                m_cur = m_end;
            }
#endif
        } else if (L.is_moe) {
            const bool gpu_moe_dense = (L.d_exp_gate_w && L.d_exp_up_w && L.d_exp_down_w) &&
                                       (L.moe_exp_kind == MAT_BF16 || L.moe_exp_kind == MAT_BF12) &&
                                       ((H & 7u) == 0u) && ((L.moe_inter_loc & 7u) == 0u);
            const bool gpu_moe_affine = (L.d_moe_gate_q && L.d_moe_up_q && L.d_moe_down_q) &&
                                        (L.moe_exp_kind == MAT_JANG_AFFINE);
            const bool gpu_moe_gguf_ok = L.gpu_moe_gguf && L.d_exp_gate_w && L.d_exp_up_w && L.d_exp_down_w &&
                                         L.d_exp_gate_fmt && L.d_exp_up_fmt && L.d_exp_down_fmt;
            bool ran_grouped_moe = false;
#ifdef BE_HAS_BLACKWELL
            if (e->bw_ctx && e->bw_caps.is_blackwell && L.d_bw_moe_gu && L.d_bw_moe_dn && e->mlp_act == 0u &&
                e->d_moe_logits && e->d_moe_ids && e->d_moe_w &&
                ((M <= 16u && M * e->info.top_k <= 1024u) ||
                 (M > 16u && e->bw_caps.has_tcgen05 && (H & 7u) == 0u && (L.moe_inter_loc & 7u) == 0u))) {
                run_linear(e, L.moe_router, e->d_norm, e->d_moe_logits, M);
                k_eng_moe_route_batch<<<M, 256, 0, e->stream>>>(
                    e->d_moe_logits, L.d_expert_bias, e->d_moe_ids, e->d_moe_w,
                    M, e->info.num_experts, e->info.top_k,
                    L.moe_use_sigmoid ? 1u : (e->moe_norm_topk ? 0u : 2u), 1.0f, e->moe_groups);
                e->cur_launches++;
                uint32_t bw_l = 0u;
                if (be_bw_moe_bf16_forward_f32(
                        e->bw_ctx, e->stream, e->d_norm, L.d_bw_moe_gu, L.d_bw_moe_dn,
                        e->d_moe_ids, e->d_moe_w, e->d_down, M, H, L.moe_inter_loc,
                        e->info.num_experts, e->info.top_k, &bw_l) == BE_OK) {
                    e->cur_launches += bw_l;
                    ran_grouped_moe = true;
                }
            }
#endif
#ifdef BE_HAS_CUBLASLT
            if (!ran_grouped_moe && M >= 17u && (gpu_moe_dense || gpu_moe_affine) &&
                e->fp8_pf.ensure_moe_scratch(M, e->info.num_experts, e->info.top_k, L.moe_inter_loc, H, e->stream)) {
                run_linear(e, L.moe_router, e->d_norm, e->fp8_pf.d_moe_logits_pf, M);
                ran_grouped_moe = e->fp8_pf.grouped_moe_prefill(
                    M, e->info.num_experts, e->info.top_k, H, L.moe_inter_loc, H,
                    e->d_norm, e->d_down, e->fp8_pf.d_moe_logits_pf, L.d_expert_bias,
                    nullptr, nullptr, L.moe_use_sigmoid ? 1u : 0u, e->moe_norm_topk ? 1u : 0u, 0u, 1.0f, e->moe_groups,
                    static_cast<uint32_t>(L.moe_exp_kind), L.moe_bits, L.moe_gs, L.moe_gu_wpr, L.moe_dn_wpr,
                    reinterpret_cast<const void* const*>(L.d_exp_gate_w),
                    reinterpret_cast<const void* const*>(L.d_exp_up_w),
                    reinterpret_cast<const void* const*>(L.d_exp_down_w),
                    L.d_moe_gate_q, L.d_moe_gate_s, L.d_moe_gate_b, nullptr,
                    L.d_moe_up_q,   L.d_moe_up_s,   L.d_moe_up_b,   nullptr,
                    L.d_moe_down_q, L.d_moe_down_s, L.d_moe_down_b, nullptr,
                    e->mlp_act, 10.0f, e->stream, e->cur_launches);
            }
#endif
            if (ran_grouped_moe) {
                /* 100% GPU-Resident Zero-Sync Expert-Grouped FP8 TC MoE Prefill completed! */
            } else if (gpu_moe_dense || gpu_moe_affine) {
                /* Batched M-Row Zero-Host-Sync GPU-Resident Sparse MoE (CUDA-Graph safe, 3 launches/layer total!) */
                const uint32_t ei = L.moe_inter_loc;
                const dim3 g_gu((ei + 3u) / 4u, e->info.top_k, M);
                const dim3 g_dn((H + 3u) / 4u, M);
                const bool can_fuse_router =
                    (e->info.num_experts <= 512u) && (e->info.top_k <= 32u) &&
                    (L.moe_router.kind == MAT_BF16 || L.moe_router.kind == MAT_BF12 || L.moe_router.kind == MAT_F32);
                if (can_fuse_router) {
                    const uint32_t rfmt = (L.moe_router.kind == MAT_BF16) ? 1u : ((L.moe_router.kind == MAT_BF12) ? 2u : 0u);
                    k_eng_moe_fused_router_topk<<<M, 256, 0, e->stream>>>(
                        L.moe_router.d_w, L.moe_router.d_bias, L.d_expert_bias, e->d_norm, e->d_moe_ids, e->d_moe_w,
                        e->info.num_experts, H, e->info.top_k,
                        rfmt, e->moe_norm_topk ? 1u : 0u, L.moe_use_sigmoid ? 1u : 0u, e->moe_groups);
                    e->cur_launches++;
                } else {
                    run_linear(e, L.moe_router, e->d_norm, e->d_moe_logits, M);
                    k_eng_moe_route_batch<<<M, 256, 0, e->stream>>>(
                        e->d_moe_logits, L.d_expert_bias, e->d_moe_ids, e->d_moe_w,
                        M, e->info.num_experts, e->info.top_k,
                        L.moe_use_sigmoid ? 1u : (e->moe_norm_topk ? 0u : 2u), 1.0f, e->moe_groups);
                    e->cur_launches++;
                }
                if (gpu_moe_affine) {
                    k_eng_moe_fused_gate_up_act_affine<<<g_gu, 128, 0, e->stream>>>(
                        L.d_moe_gate_q, reinterpret_cast<const __nv_bfloat16*>(L.d_moe_gate_s), reinterpret_cast<const __nv_bfloat16*>(L.d_moe_gate_b),
                        L.d_moe_up_q,   reinterpret_cast<const __nv_bfloat16*>(L.d_moe_up_s),   reinterpret_cast<const __nv_bfloat16*>(L.d_moe_up_b),
                        e->d_moe_ids, e->d_norm, e->d_act, e->info.top_k, ei, H,
                        L.moe_bits, L.moe_gs, L.moe_gu_wpr, e->mlp_act, 10.0f);
                    k_eng_moe_down_weighted_affine<<<g_dn, 128, 0, e->stream>>>(
                        L.d_moe_down_q, reinterpret_cast<const __nv_bfloat16*>(L.d_moe_down_s), reinterpret_cast<const __nv_bfloat16*>(L.d_moe_down_b),
                        e->d_moe_ids, e->d_moe_w, e->d_act, e->d_down, e->info.top_k, H, ei,
                        L.moe_bits, L.moe_gs, L.moe_dn_wpr);
                } else if (L.moe_exp_kind == MAT_BF12) {
                    k_eng_moe_fused_gate_up_act_bf12<<<g_gu, 128, 0, e->stream>>>(
                        L.d_exp_gate_w, L.d_exp_up_w, e->d_moe_ids, e->d_norm, e->d_act,
                        e->info.top_k, ei, H, e->mlp_act, 10.0f);
                    k_eng_moe_down_weighted_bf12<<<g_dn, 128, 0, e->stream>>>(
                        L.d_exp_down_w, e->d_moe_ids, e->d_moe_w, e->d_act, e->d_down,
                        e->info.top_k, H, ei);
                } else {
                    k_eng_moe_fused_gate_up_act_bf16<<<g_gu, 128, 0, e->stream>>>(
                        L.d_exp_gate_w, L.d_exp_up_w, e->d_moe_ids, e->d_norm, e->d_act,
                        e->info.top_k, ei, H, e->mlp_act, 10.0f);
                    k_eng_moe_down_weighted_bf16<<<g_dn, 128, 0, e->stream>>>(
                        L.d_exp_down_w, e->d_moe_ids, e->d_moe_w, e->d_act, e->d_down,
                        e->info.top_k, H, ei);
                }
                e->cur_launches += 2u;
            } else if (M <= 16u && gpu_moe_gguf_ok) {
                /* Batched M-Row Zero-Host-Sync GPU-Indexed GGUF / Heterogeneous MoE (0 sync, CUDA-Graph safe!) */
                const uint32_t ei = L.moe_inter_loc;
                const dim3 g_gu((ei + 3u) / 4u, e->info.top_k, M);
                const dim3 g_dn((H + 3u) / 4u, M);
                const bool can_fuse_router =
                    (e->info.num_experts <= 512u) && (e->info.top_k <= 32u) &&
                    (L.moe_router.kind == MAT_BF16 || L.moe_router.kind == MAT_BF12 || L.moe_router.kind == MAT_F32);
                if (can_fuse_router) {
                    const uint32_t rfmt = (L.moe_router.kind == MAT_BF16) ? 1u : ((L.moe_router.kind == MAT_BF12) ? 2u : 0u);
                    k_eng_moe_fused_router_topk<<<M, 256, 0, e->stream>>>(
                        L.moe_router.d_w, L.moe_router.d_bias, L.d_expert_bias, e->d_norm, e->d_moe_ids, e->d_moe_w,
                        e->info.num_experts, H, e->info.top_k,
                        rfmt, e->moe_norm_topk ? 1u : 0u, L.moe_use_sigmoid ? 1u : 0u, e->moe_groups);
                    e->cur_launches++;
                } else {
                    run_linear(e, L.moe_router, e->d_norm, e->d_moe_logits, M);
                    k_eng_moe_route_batch<<<M, 256, 0, e->stream>>>(
                        e->d_moe_logits, L.d_expert_bias, e->d_moe_ids, e->d_moe_w,
                        M, e->info.num_experts, e->info.top_k,
                        L.moe_use_sigmoid ? 1u : (e->moe_norm_topk ? 0u : 2u), 1.0f, e->moe_groups);
                    e->cur_launches++;
                }
                k_eng_moe_gguf_gate_up_act<<<g_gu, 128, 0, e->stream>>>(
                    L.d_exp_gate_w, L.d_exp_gate_fmt, L.d_exp_up_w, L.d_exp_up_fmt,
                    e->d_moe_ids, e->d_norm, e->d_act, e->info.top_k, ei, H, e->mlp_act, 10.0f);
                k_eng_moe_gguf_down_weighted<<<g_dn, 128, 0, e->stream>>>(
                    L.d_exp_down_w, L.d_exp_down_fmt, e->d_moe_ids, e->d_moe_w,
                    e->d_act, e->d_down, e->info.top_k, H, ei);
                e->cur_launches += 2u;
            } else if (M >= 2u && !L.exp_gate.empty()) {
                /* High-Speed Expert-Grouped Batch Prefill for GGUF / Exotic / Large-E MoE (1 sync/layer, FP8 TC!) */
                const uint32_t E = e->info.num_experts;
                const uint32_t K_top = e->info.top_k;
                const size_t need_x = static_cast<size_t>(M) * H;
                const size_t need_lg = static_cast<size_t>(std::max<uint32_t>(M, e->alloc_m_rows)) * E;
                const size_t need_mk = static_cast<size_t>(M) * K_top;
                if (!spark_ensure_moe_grp_scratch(e, need_x, need_lg, need_mk)) return false;
                run_linear(e, L.moe_router, e->d_norm, e->d_moe_grp_logits, M);
                k_eng_moe_route_batch<<<M, 256, 0, e->stream>>>(
                    e->d_moe_grp_logits, L.d_expert_bias, e->d_moe_grp_ids, e->d_moe_grp_wts,
                    M, E, K_top, L.moe_use_sigmoid ? 1u : (e->moe_norm_topk ? 0u : 2u), 1.0f, e->moe_groups);
                e->cur_launches++;
                std::vector<int32_t> h_ids(need_mk);
                std::vector<float>   h_wts(need_mk);
                cudaMemcpyAsync(h_ids.data(), e->d_moe_grp_ids, need_mk * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
                cudaMemcpyAsync(h_wts.data(), e->d_moe_grp_wts, need_mk * sizeof(float),   cudaMemcpyDeviceToHost, e->stream);
                cudaStreamSynchronize(e->stream);

                std::vector<uint32_t> counts(E, 0u);
                for (size_t i = 0; i < need_mk; ++i) {
                    const int32_t eid = h_ids[i];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < E) counts[eid]++;
                }
                std::vector<uint32_t> offsets(E + 1u, 0u);
                for (uint32_t ex = 0u; ex < E; ++ex) offsets[ex + 1u] = offsets[ex] + counts[ex];
                std::vector<uint32_t> curs = offsets;
                std::vector<int32_t> h_toks(need_mk, 0);
                std::vector<float>   h_ewts(need_mk, 0.0f);
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t k = 0u; k < K_top; ++k) {
                        const size_t idx = static_cast<size_t>(m) * K_top + k;
                        const int32_t eid = h_ids[idx];
                        if (eid >= 0 && static_cast<uint32_t>(eid) < E) {
                            const uint32_t dst = curs[eid]++;
                            h_toks[dst] = static_cast<int32_t>(m);
                            h_ewts[dst] = h_wts[idx];
                        }
                    }
                }
                cudaMemcpyAsync(e->d_moe_grp_toks, h_toks.data(), need_mk * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
                cudaMemcpyAsync(e->d_moe_grp_ewts, h_ewts.data(), need_mk * sizeof(float),   cudaMemcpyHostToDevice, e->stream);
                cudaMemsetAsync(e->d_down, 0, need_x * sizeof(float), e->stream);

                const uint32_t hb = (H + 255u) / 256u;
                for (uint32_t ex = 0u; ex < E; ++ex) {
                    const uint32_t me = counts[ex];
                    if (me == 0u) continue;
                    const uint32_t off = offsets[ex];
                    const uint32_t ei  = L.exp_gate[ex].N;
                    k_eng_gather_rows_f32<<<dim3(hb, me), 256, 0, e->stream>>>(
                        e->d_norm, e->d_moe_grp_toks + off, e->d_moe_grp_x, me, H);
                    e->cur_launches++;
#ifdef BE_HAS_CUBLASLT
                    e->fp8_pf.invalidate_x_cache();
#endif
                    run_linear(e, L.exp_gate[ex], e->d_moe_grp_x, e->d_gate, me);
                    run_linear(e, L.exp_up[ex],   e->d_moe_grp_x, e->d_up,   me);
                    const size_t mid = static_cast<size_t>(me) * ei;
                    k_eng_mlp_act_f32<<<static_cast<unsigned>((mid + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        e->d_gate, e->d_up, e->d_act, mid, e->mlp_act, 10.0f);
                    e->cur_launches++;
#ifdef BE_HAS_CUBLASLT
                    e->fp8_pf.invalidate_x_cache();
#endif
                    run_linear(e, L.exp_down[ex], e->d_act, e->d_o, me);
                    k_eng_scatter_add_weighted_f32<<<dim3(hb, me), 256, 0, e->stream>>>(
                        e->d_o, e->d_moe_grp_toks + off, e->d_moe_grp_ewts + off, e->d_down, me, H);
                    e->cur_launches++;
                }
            } else if (!L.exp_gate.empty()) {
                /* M == 1 exotic biased/Hadamard MoE decode path (single fused/batched router, DP4A fast path) */
                cudaMemsetAsync(e->d_down, 0, static_cast<size_t>(H) * sizeof(float), e->stream);
                const float* xm = e->d_norm;
                const bool can_fuse_r1 =
                    (e->info.num_experts <= 512u) && (e->info.top_k <= 32u) &&
                    (L.moe_router.kind == MAT_BF16 || L.moe_router.kind == MAT_BF12 || L.moe_router.kind == MAT_F32);
                if (can_fuse_r1) {
                    const uint32_t rfmt = (L.moe_router.kind == MAT_BF16) ? 1u : ((L.moe_router.kind == MAT_BF12) ? 2u : 0u);
                    k_eng_moe_fused_router_topk<<<1, 256, 0, e->stream>>>(
                        L.moe_router.d_w, L.moe_router.d_bias, L.d_expert_bias, xm, e->d_moe_ids, e->d_moe_w,
                        e->info.num_experts, H, e->info.top_k,
                        rfmt, e->moe_norm_topk ? 1u : 0u, L.moe_use_sigmoid ? 1u : 0u, e->moe_groups);
                    e->cur_launches++;
                } else {
                    run_linear(e, L.moe_router, xm, e->d_moe_logits, 1u);
                    k_eng_moe_route_batch<<<1, 256, 0, e->stream>>>(
                        e->d_moe_logits, L.d_expert_bias, e->d_moe_ids, e->d_moe_w,
                        1u, e->info.num_experts, e->info.top_k,
                        L.moe_use_sigmoid ? 1u : (e->moe_norm_topk ? 0u : 2u), 1.0f, e->moe_groups);
                    e->cur_launches++;
                }
                int32_t h_ids[32]; float h_wts[32];
                cudaMemcpyAsync(h_ids, e->d_moe_ids, e->info.top_k * 4, cudaMemcpyDeviceToHost, e->stream);
                cudaMemcpyAsync(h_wts, e->d_moe_w, e->info.top_k * 4, cudaMemcpyDeviceToHost, e->stream);
                cudaStreamSynchronize(e->stream);
                bool moe_q8_ready = false;
                for (uint32_t k = 0; k < e->info.top_k; ++k) {
                    int32_t eid = h_ids[k];
                    uint32_t ei = L.exp_gate[eid].N;
                    if (!moe_q8_ready && e->d_xq8 && H <= e->xq8_max_k && gguf_dp4a_ok(L.exp_gate[eid]) && gguf_dp4a_ok(L.exp_up[eid])) {
                        bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(
                            xm, e->d_xq8, e->d_xsc, e->d_xsum, 1u, H, e->stream, true);
                        e->cur_launches++;
                        moe_q8_ready = true;
                    }
                    const bool can_fuse_q4k = moe_q8_ready && (e->mlp_act == 0u) && e->d_act_q8 && (ei <= e->act_q8_max_k) &&
                        (L.exp_gate[eid].kind == MAT_GGUF_Q4_K && L.exp_up[eid].kind == MAT_GGUF_Q4_K) &&
                        !L.exp_gate[eid].d_bias && !L.exp_up[eid].d_bias && ((H & 255u) == 0u) && ((ei & 255u) == 0u);
                    const bool can_fuse_q6k = moe_q8_ready && (e->mlp_act == 0u) && e->d_act_q8 && (ei <= e->act_q8_max_k) &&
                        (L.exp_gate[eid].kind == MAT_GGUF_Q6_K && L.exp_up[eid].kind == MAT_GGUF_Q6_K) &&
                        !L.exp_gate[eid].d_bias && !L.exp_up[eid].d_bias && ((H & 255u) == 0u) && ((ei & 255u) == 0u);
                    if (can_fuse_q4k && gguf_dp4a_ok(L.exp_down[eid])) {
                        bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_fused_gu_swiglu_q4_k(
                            L.exp_gate[eid].d_w, L.exp_up[eid].d_w,
                            e->d_xq8, e->d_xsc, e->d_xsum,
                            nullptr, e->d_act_q8, e->d_act_sc, e->d_act_sum, 1u, ei, H, e->mlp_act, 10.0f, e->stream, true);
                        e->cur_launches++;
                        launch_gguf_dp4a_linear(e, L.exp_down[eid], e->d_act_q8, e->d_act_sc, e->d_act_sum, e->d_o, 1u, true);
                    } else if (can_fuse_q6k && gguf_dp4a_ok(L.exp_down[eid])) {
                        bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_fused_gu_swiglu_q6_k(
                            L.exp_gate[eid].d_w, L.exp_up[eid].d_w,
                            e->d_xq8, e->d_xsc,
                            nullptr, e->d_act_q8, e->d_act_sc, e->d_act_sum, 1u, ei, H, e->mlp_act, 10.0f, e->stream, true);
                        e->cur_launches++;
                        launch_gguf_dp4a_linear(e, L.exp_down[eid], e->d_act_q8, e->d_act_sc, e->d_act_sum, e->d_o, 1u, true);
                    } else {
                        if (moe_q8_ready && gguf_dp4a_ok(L.exp_gate[eid]) && gguf_dp4a_ok(L.exp_up[eid])) {
                            launch_gguf_dp4a_linear(e, L.exp_gate[eid], e->d_xq8, e->d_xsc, e->d_xsum, e->d_gate, 1u, true);
                            launch_gguf_dp4a_linear(e, L.exp_up[eid], e->d_xq8, e->d_xsc, e->d_xsum, e->d_up, 1u, true);
                        } else {
                            run_linear(e, L.exp_gate[eid], xm, e->d_gate, 1u);
                            run_linear(e, L.exp_up[eid], xm, e->d_up, 1u);
                        }
                        k_eng_mlp_act_f32<<<(ei + 255) / 256, 256, 0, e->stream>>>(e->d_gate, e->d_up, e->d_act, ei, e->mlp_act, 10.0f);
                        run_linear(e, L.exp_down[eid], e->d_act, e->d_o, 1u);
                        moe_q8_ready = false;  // run_linear quantizes its own input into d_xq8
                    }
                    k_eng_scale_f32<<<(H + 255) / 256, 256, 0, e->stream>>>(e->d_o, h_wts[k], H);
                    k_eng_add_f32<<<(H + 255) / 256, 256, 0, e->stream>>>(e->d_down, e->d_o, H);
                }
            }
            if (e->routed_scaling_factor != 1.0f) {
                size_t tot_m = static_cast<size_t>(M) * H;
                k_eng_scale_f32<<<static_cast<unsigned>((tot_m + 255) / 256), 256, 0, e->stream>>>(e->d_down, e->routed_scaling_factor, tot_m);
            }
            if (L.has_shared_expert) {
                run_linear(e, L.shared_gate, e->d_norm, e->d_gate, M);
                run_linear(e, L.shared_up,   e->d_norm, e->d_up, M);
                size_t smid = static_cast<size_t>(M) * L.shared_gate.N;
                k_eng_mlp_act_f32<<<static_cast<unsigned>((smid + 255) / 256), 256, 0, e->stream>>>(
                    e->d_gate, e->d_up, e->d_act, smid, e->mlp_act, 10.0f);
                run_linear(e, L.shared_down, e->d_act, e->d_o, M);
                if (L.shared_expert_gate.kind != MAT_NONE) {
                    run_linear(e, L.shared_expert_gate, e->d_norm, e->d_gate, M);
                    k_eng_add_sigmoid_gated_rows_f32<<<dim3((H + 255u) / 256u, M), 256, 0, e->stream>>>(
                        e->d_down, e->d_o, e->d_gate, M, H);
                    e->cur_launches++;
                } else {
                    size_t tot_m = static_cast<size_t>(M) * H;
                    k_eng_add_f32<<<static_cast<unsigned>((tot_m + 255) / 256), 256, 0, e->stream>>>(e->d_down, e->d_o, tot_m);
                }
            }
        } else {
            bool act_pre_fwht32 = false;
            bool ran_dp4a_down  = false;
            bool mlp_h32 = false;
            const bool can_dp4a_mlp = (M <= 16u) && e->d_xq8 && e->d_act_q8 &&
                (L.gate_proj.K <= e->xq8_max_k) && (L.gate_proj.N <= e->act_q8_max_k) &&
                dp4a_mlp_block_mode(L, mlp_h32);
            const bool same_gu = (L.gate_proj.kind == L.up_proj.kind) &&
                                 !L.gate_proj.d_bias && !L.up_proj.d_bias &&
                                 !L.gate_proj.d_signs && !L.up_proj.d_signs &&
                                 (L.gate_proj.N == L.up_proj.N) && (L.gate_proj.K == L.up_proj.K) &&
                                 (L.gate_proj.bits == L.up_proj.bits) && (L.gate_proj.gs == L.up_proj.gs);
            const bool can_fuse_m1 = (M == 1u) && same_gu &&
                                     (L.gate_proj.kind != MAT_JANG_AFFINE) && (L.gate_proj.kind != MAT_JANGH2);
            dim3 fg((L.gate_proj.N + 3u) / 4u, M);
            if (can_dp4a_mlp && mlp_h32) {
                /* Unified 0-ULP M=1..16 JANGH2 DP4A Fused Gate+Up+SwiGLU + FWHT32 + Direct SMEM Q8-g64 -> Down! */
                if (!x_q8_ready || !x_q8_is_h32) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, L.gate_proj.K, 1e-6f, 0u, 0u, 1u, e->stream, true);
                    e->cur_launches++;
                }
                const bool down_is_h32 = dp4a_jangh2_ok(L.down_proj) && !L.down_proj.d_bias && ((L.gate_proj.N & 31u) == 0u);
                const bool down_is_aff = dp4a_affine_ok(L.down_proj) && !L.down_proj.d_bias;
                const bool down_q8 = down_is_h32 || down_is_aff;
                bloodengine::spark::dp4a::launch_dp4a_jangh2_fused_gu_swiglu_h32_q8(
                    reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __half*>(L.gate_proj.d_s),
                    reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __half*>(L.up_proj.d_s),
                    e->d_xq8, e->d_xsc,
                    down_q8 ? nullptr : e->d_act,
                    down_q8 ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                    M, L.gate_proj.N, L.gate_proj.K, L.gate_proj.wpr,
                    e->mlp_act, 10.0f, down_is_h32, e->stream, true);
                e->cur_launches++;
                if (down_is_h32) {
                    bloodengine::spark::dp4a::launch_dp4a_jangh2_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.down_proj.d_w), reinterpret_cast<const __half*>(L.down_proj.d_s),
                        e->d_act_q8, e->d_act_sc, e->d_down, M, L.down_proj.N, L.down_proj.K, L.down_proj.wpr, e->stream, true);
                    e->cur_launches++;
                    ran_dp4a_down = true;
                } else if (down_is_aff) {
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.down_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_b),
                        e->d_act_q8, e->d_act_sc, e->d_act_sum, e->d_down,
                        M, L.down_proj.N, L.down_proj.K, L.down_proj.bits, L.down_proj.gs, L.down_proj.wpr, e->stream, true);
                    e->cur_launches++;
                    ran_dp4a_down = true;
                }
            } else if (can_dp4a_mlp && !mlp_h32) {
                /* Unified 0-ULP M=1..16 Affine DP4A Fused Gate+Up+SwiGLU (incl. 3b/2b Muse-2D-CRACK!) + Direct SMEM Q8-g64 -> Down! */
                if (!x_q8_ready || x_q8_is_h32) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, M, L.gate_proj.K, 1e-6f, 0u, 0u, 0u, e->stream, true);
                    e->cur_launches++;
                }
                const bool down_is_aff = dp4a_affine_ok(L.down_proj) && !L.down_proj.d_bias;
                bloodengine::spark::dp4a::launch_dp4a_affine_fused_gu_swiglu_g64(
                    reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_b),
                    reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_b),
                    e->d_xq8, e->d_xsc, e->d_xsum,
                    down_is_aff ? nullptr : e->d_act,
                    down_is_aff ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                    M, L.gate_proj.N, L.gate_proj.K, L.gate_proj.bits, L.up_proj.bits,
                    L.gate_proj.gs, L.gate_proj.wpr, L.up_proj.wpr, e->mlp_act, 10.0f, e->stream, true);
                e->cur_launches++;
                if (down_is_aff) {
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.down_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_b),
                        e->d_act_q8, e->d_act_sc, e->d_act_sum, e->d_down,
                        M, L.down_proj.N, L.down_proj.K, L.down_proj.bits, L.down_proj.gs, L.down_proj.wpr, e->stream, true);
                    e->cur_launches++;
                    ran_dp4a_down = true;
                }
            } else if (M <= 16u && same_gu && L.gate_proj.kind == MAT_JANGH2 && L.gate_proj.bits == 2u &&
                L.gate_proj.had_block == 32u && L.up_proj.had_block == 32u && (L.gate_proj.K & 31u) == 0u) {
                /* Fallback HMMA Fused Gate+Up+SwiGLU */
                k_eng_fwht32_rows<<<dim3(L.gate_proj.K >> 5u, M), 32, 0, e->stream>>>(e->d_norm, e->d_xhad, M, L.gate_proj.K);
                const bool down_is_h32 = (L.down_proj.kind == MAT_JANGH2 && L.down_proj.bits == 2u &&
                                          L.down_proj.had_block == 32u && !L.down_proj.d_signs && (L.gate_proj.N & 31u) == 0u);
                bloodengine::spark::fast::launch_fast_jangh2_fused_gu_swiglu_h32_hmma(
                    reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __half*>(L.gate_proj.d_s),
                    reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __half*>(L.up_proj.d_s),
                    e->d_xhad, e->d_act, M, L.gate_proj.N, L.gate_proj.K, L.gate_proj.wpr,
                    e->mlp_act, 10.0f, down_is_h32, e->stream, true);
                act_pre_fwht32 = down_is_h32;
                e->cur_launches += 2u;
            } else if (M <= 16u && same_gu && L.gate_proj.kind == MAT_JANG_AFFINE &&
                       (L.gate_proj.bits == 4u || L.gate_proj.bits == 6u || L.gate_proj.bits == 8u) &&
                       L.gate_proj.gs >= 32u && (L.gate_proj.gs & 31u) == 0u) {
                /* Unified 0-ULP M=1..16 HMMA.16816 Fused Affine Gate+Up+SwiGLU (zero d_gate/d_up bounce, 4x M=16!) */
                if (L.gate_proj.bits == 4u) {
                    bloodengine::spark::fast::launch_fast_affine_fused_gu_swiglu_hmma<4>(
                        reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_b),
                        reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_b),
                        e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, L.gate_proj.gs, L.gate_proj.wpr, e->mlp_act, 10.0f, e->stream, true);
                } else if (L.gate_proj.bits == 6u) {
                    bloodengine::spark::fast::launch_fast_affine_fused_gu_swiglu_hmma<6>(
                        reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_b),
                        reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_b),
                        e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, L.gate_proj.gs, L.gate_proj.wpr, e->mlp_act, 10.0f, e->stream, true);
                } else {
                    bloodengine::spark::fast::launch_fast_affine_fused_gu_swiglu_hmma<8>(
                        reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_b),
                        reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_b),
                        e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, L.gate_proj.gs, L.gate_proj.wpr, e->mlp_act, 10.0f, e->stream, true);
                }
                e->cur_launches++;
            } else if (can_fuse_m1 && L.gate_proj.kind == MAT_BF16 && (L.gate_proj.K & 7u) == 0u) {
                k_eng_fused_gate_up_act_bf16<<<fg, 128, 0, e->stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_w),
                    reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_w),
                    e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, e->mlp_act, 10.0f);
                e->cur_launches++;
            } else if (can_fuse_m1 && L.gate_proj.kind == MAT_BF12 && (L.gate_proj.K & 7u) == 0u) {
                k_eng_fused_gate_up_act_bf12<<<fg, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(L.gate_proj.d_w),
                    reinterpret_cast<const uint32_t*>(L.up_proj.d_w),
                    e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, e->mlp_act, 10.0f);
                e->cur_launches++;
            } else if (can_fuse_m1 && L.gate_proj.kind == MAT_BLOCK_FP8 && (L.gate_proj.K & 15u) == 0u) {
                k_eng_fused_gate_up_act_block_fp8<<<fg, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint8_t*>(L.gate_proj.d_w), reinterpret_cast<const float*>(L.gate_proj.d_s),
                    reinterpret_cast<const uint8_t*>(L.up_proj.d_w), reinterpret_cast<const float*>(L.up_proj.d_s),
                    e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, L.gate_proj.bits, L.gate_proj.gs, e->mlp_act, 10.0f);
                e->cur_launches++;
            } else if (M <= 16u && same_gu && e->d_xq8 && e->d_act_q8 &&
                       L.gate_proj.K <= e->xq8_max_k && L.gate_proj.N <= e->act_q8_max_k &&
                       (L.gate_proj.K & 255u) == 0u &&
                       (L.gate_proj.kind == MAT_GGUF_Q4_K || L.gate_proj.kind == MAT_GGUF_Q6_K)) {
                /* 0-ULP M=1..16 GGUF DP4A Fused Gate+Up+SwiGLU + Direct SMEM Q8-g32 -> DP4A Down! */
                bloodengine::spark::gguf_dp4a::launch_gguf_quant_x_q8_g32(
                    e->d_norm, e->d_xq8, e->d_xsc, e->d_xsum, M, L.gate_proj.K, e->stream, true);
                e->cur_launches++;
                const bool down_gguf_q8 = gguf_dp4a_ok(L.down_proj) && !L.down_proj.d_bias;
                if (L.gate_proj.kind == MAT_GGUF_Q4_K) {
                    bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_fused_gu_swiglu_q4_k(
                        L.gate_proj.d_w, L.up_proj.d_w, e->d_xq8, e->d_xsc, e->d_xsum,
                        down_gguf_q8 ? nullptr : e->d_act,
                        down_gguf_q8 ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                        M, L.gate_proj.N, L.gate_proj.K, e->mlp_act, 10.0f, e->stream, true);
                } else {
                    bloodengine::spark::gguf_dp4a::launch_gguf_dp4a_fused_gu_swiglu_q6_k(
                        L.gate_proj.d_w, L.up_proj.d_w, e->d_xq8, e->d_xsc,
                        down_gguf_q8 ? nullptr : e->d_act,
                        down_gguf_q8 ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                        M, L.gate_proj.N, L.gate_proj.K, e->mlp_act, 10.0f, e->stream, true);
                }
                e->cur_launches++;
                if (down_gguf_q8) {
                    launch_gguf_dp4a_linear(e, L.down_proj, e->d_act_q8, e->d_act_sc, e->d_act_sum, e->d_down, M, false);
                    ran_dp4a_down = true;
                }
            } else if (can_fuse_m1 && L.gate_proj.kind == MAT_GGUF_Q4_K) {
                k_eng_fused_gate_up_act_gguf_q4_k<<<fg, 128, 0, e->stream>>>(
                    reinterpret_cast<const EngGgufQ4K*>(L.gate_proj.d_w), reinterpret_cast<const EngGgufQ4K*>(L.up_proj.d_w),
                    e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, e->mlp_act, 10.0f);
                e->cur_launches++;
            } else if (can_fuse_m1 && L.gate_proj.kind == MAT_GGUF_Q6_K) {
                k_eng_fused_gate_up_act_gguf_q6_k<<<fg, 128, 0, e->stream>>>(
                    reinterpret_cast<const EngGgufQ6K*>(L.gate_proj.d_w), reinterpret_cast<const EngGgufQ6K*>(L.up_proj.d_w),
                    e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, e->mlp_act, 10.0f);
                e->cur_launches++;
            } else if (can_fuse_m1 && L.gate_proj.kind == MAT_GGUF_IQ4_NL) {
                k_eng_fused_gate_up_act_gguf_iq4_nl<<<fg, 128, 0, e->stream>>>(
                    reinterpret_cast<const EngGgufIQ4NL*>(L.gate_proj.d_w), reinterpret_cast<const EngGgufIQ4NL*>(L.up_proj.d_w),
                    e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, e->mlp_act, 10.0f);
                e->cur_launches++;
            } else if (can_fuse_m1 && L.gate_proj.kind == MAT_GGUF_Q4_0) {
                k_eng_fused_gate_up_act_gguf_q4_0<<<fg, 128, 0, e->stream>>>(
                    reinterpret_cast<const EngGgufQ40*>(L.gate_proj.d_w), reinterpret_cast<const EngGgufQ40*>(L.up_proj.d_w),
                    e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, e->mlp_act, 10.0f);
                e->cur_launches++;
            } else if (can_fuse_m1 && L.gate_proj.kind == MAT_GGUF_Q8_0) {
                k_eng_fused_gate_up_act_gguf_q8_0<<<fg, 128, 0, e->stream>>>(
                    reinterpret_cast<const EngGgufQ80*>(L.gate_proj.d_w), reinterpret_cast<const EngGgufQ80*>(L.up_proj.d_w),
                    e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, e->mlp_act, 10.0f);
                e->cur_launches++;
            } else if (can_fuse_m1 && L.gate_proj.kind == MAT_FP4_MICRO && (L.gate_proj.K & 7u) == 0u) {
                k_eng_fused_gate_up_act_fp4_micro<<<fg, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const uint8_t*>(L.gate_proj.d_s), L.gate_proj.global_mult,
                    reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const uint8_t*>(L.up_proj.d_s),   L.up_proj.global_mult,
                    e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, L.gate_proj.bits, e->mlp_act, 10.0f);
                e->cur_launches++;
            } else if (can_fuse_m1 && L.gate_proj.kind == MAT_NF4 && (L.gate_proj.K & 7u) == 0u) {
                k_eng_fused_gate_up_act_nf4<<<fg, 128, 0, e->stream>>>(
                    reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_s), reinterpret_cast<const float*>(L.gate_proj.d_b),
                    reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_s),   reinterpret_cast<const float*>(L.up_proj.d_b),
                    e->d_norm, e->d_act, M, L.gate_proj.N, L.gate_proj.K, L.gate_proj.gs, e->mlp_act, 10.0f);
                e->cur_launches++;
            } else {
                bool ran_fused_fp8_mlp = false;
#ifdef BE_HAS_CUBLASLT
                if (!e->exact_prefill_parity && M >= 17u && e->fp8_pf.matrix_fp8_eligible(L.down_proj) && L.down_proj.d_signs == nullptr) {
                    const bool down_h32 = (L.down_proj.kind == MAT_JANGH2 && L.down_proj.had_block == 32u);
                    ran_fused_fp8_mlp = e->fp8_pf.fused_gate_up_swiglu(
                        L.gate_proj, L.up_proj, e->d_iq_grids, e->d_norm, e->d_act,
                        M, e->mlp_act, 10.0f, down_h32, &L.down_proj, e->stream, e->cur_launches);
                }
#endif
                if (!ran_fused_fp8_mlp) {
                    run_linear(e, L.gate_proj, e->d_norm, e->d_gate, M);
                    run_linear(e, L.up_proj,   e->d_norm, e->d_up, M);
                    size_t mid = static_cast<size_t>(M) * L.gate_proj.N;
                    k_eng_mlp_act_f32<<<static_cast<unsigned>((mid + 255) / 256), 256, 0, e->stream>>>(
                        e->d_gate, e->d_up, e->d_act, mid, e->mlp_act, 10.0f);
                    e->cur_launches++;
#ifdef BE_HAS_CUBLASLT
                    e->fp8_pf.invalidate_x_cache();
#endif
                }
            }
            const bool has_next_l = (li + 1u < e->layers.size());
            const float* next_in_w = has_next_l ? e->layers[li + 1u].d_in_norm : nullptr;
            const BeMatrix* next_q_w = (has_next_l && e->layers[li + 1u].kind == LAYER_ATTN) ? &e->layers[li + 1u].q_proj : nullptr;
#ifdef BE_HAS_CUBLASLT
            const float* post_ff_w = (e->has_sandwich_norm && L.d_post_ff_norm) ? L.d_post_ff_norm : nullptr;
            const bool next_q_h32 = (next_q_w && next_q_w->kind == MAT_JANGH2 && next_q_w->had_block == 32u);
            bool next_qkv_only_fp8 = false;
            bloodengine::spark::prefill::SparkFp8PrefillEngine::SparkQkvaPrefetch next_qkva_pf{};
            const bloodengine::spark::prefill::SparkFp8PrefillEngine::SparkQkvaPrefetch* next_qkva_ptr = nullptr;
            if (has_next_l && next_in_w && next_q_w) {
                const CausalLayer& LN = e->layers[li + 1u];
                const bool ln_sep_ag = !LN.fused_q_gate && e->has_attn_gate && LN.agate_proj.kind != MAT_NONE;
                auto same_h32 = [next_q_h32](const BeMatrix& m) {
                    return (m.kind == MAT_JANGH2 && m.had_block == 32u) == next_q_h32;
                };
                next_qkv_only_fp8 =
                    e->fp8_pf.matrix_fp8_eligible(LN.q_proj) && e->fp8_pf.matrix_fp8_eligible(LN.k_proj) &&
                    e->fp8_pf.matrix_fp8_eligible(LN.v_proj) &&
                    same_h32(LN.k_proj) && same_h32(LN.v_proj) &&
                    (!ln_sep_ag || (e->fp8_pf.matrix_fp8_eligible(LN.agate_proj) && same_h32(LN.agate_proj)));
                const uint32_t gqa_ln = (e->kv_heads_loc > 0u) ? (e->q_heads_loc / e->kv_heads_loc) : 0u;
                if (w26d_fused_qkva_pf_enabled() && next_qkv_only_fp8 && !LN.qk_norm_full_row && !LN.interleaved_rope &&
                    (e->opts.kv_mode == BE_KV_FP8_DEFAULT || e->opts.kv_mode == BE_KV_BF16) &&
                    HD == 128u && ((gqa_ln % 16u) == 0u || (gqa_ln % 8u) == 0u) &&
                    !LN.q_proj.d_signs && !LN.k_proj.d_signs && !LN.v_proj.d_signs &&
                    (!ln_sep_ag || !LN.agate_proj.d_signs)) {
                    const uint32_t qkn = LN.q_proj.N + LN.k_proj.N + LN.v_proj.N + (ln_sep_ag ? LN.agate_proj.N : 0u);
                    if (bloodengine::spark::prefill::SparkFp8PrefillEngine::choose_tile_n(qkn, LN.q_proj.K) >= qkn) {
                        next_qkva_pf.wq  = &LN.q_proj;
                        next_qkva_pf.wk  = &LN.k_proj;
                        next_qkva_pf.wv  = &LN.v_proj;
                        next_qkva_pf.wag = ln_sep_ag ? &LN.agate_proj : nullptr;
                        next_qkva_ptr = &next_qkva_pf;
                    }
                }
            }
            if (!e->exact_prefill_parity && M >= 17u && !(e->roce && e->opts.tp_world_size > 1u) && H <= 8192u) {
                const bool ran_down_res_norm = e->fp8_pf.linear_residual_norm(
                    L.down_proj, e->d_iq_grids, e->d_act, use_bf16_x_pf ? static_cast<void*>(e->d_x_bf16) : static_cast<void*>(e->d_x),
                    post_ff_w, next_in_w, next_qkv_only_fp8 ? nullptr : e->d_norm, e->d_norm,
                    M, e->residual_mult, e->post_norm_eps, e->rms_eps,
                    e->rmsnorm_unit_offset, next_q_h32, /*write_fp8=*/(next_in_w != nullptr && next_q_w != nullptr),
                    next_qkva_ptr ? nullptr : next_q_w, e->stream, e->cur_launches, use_bf16_x_pf, false, next_qkva_ptr);
                if (ran_down_res_norm) {
                    prev_fused_next_norm = (next_in_w != nullptr);
                    goto after_res2_norm;
                }
            } else if (!e->exact_prefill_parity && M >= 17u && e->roce && e->opts.tp_world_size > 1u && (H & 31u) == 0u) {
                const bool ran_down_res_norm = e->fp8_pf.linear_roce_residual_norm(
                    L.down_proj, e->d_iq_grids, e->d_act, use_bf16_x_pf ? static_cast<void*>(e->d_x_bf16) : static_cast<void*>(e->d_x),
                    post_ff_w, next_in_w, next_qkv_only_fp8 ? nullptr : e->d_norm, e->d_norm,
                    M, e->residual_mult, e->post_norm_eps, e->rms_eps,
                    e->rmsnorm_unit_offset, next_q_h32, /*write_fp8=*/(next_in_w != nullptr && next_q_w != nullptr),
                    next_qkva_ptr ? nullptr : next_q_w, e->stream, e->cur_launches, use_bf16_x_pf, false, next_qkva_ptr);
                if (ran_down_res_norm) {
                    prev_fused_next_norm = (next_in_w != nullptr);
                    goto after_res2_norm;
                }
            }
#endif
            x_q8_ready = false;
            if (!ran_dp4a_down) {
                run_linear(e, L.down_proj, e->d_act, e->d_down, M, true, (M >= 17u) ? next_q_w : nullptr, act_pre_fwht32);
            }
        }

        if (e->opts.tp_world_size > 1u && L.down_needs_allreduce) {
            if (!e->roce) {
                if (!roce_allreduce_hidden(e, e->d_down, M, H)) return false;
            } else {
                e->prof_mark(be_engine::PB_NORM_HC);
                const bool has_next_l = (li + 1u < e->layers.size());
                const float* post_ff_w = (e->has_sandwich_norm && L.d_post_ff_norm) ? L.d_post_ff_norm : nullptr;
                const float* next_in_w = has_next_l ? e->layers[li + 1u].d_in_norm : nullptr;
                if (M <= 16u && has_next_l && next_in_w && e->d_xq8 && H <= e->xq8_max_k) {
                    const CausalLayer& LN = e->layers[li + 1u];
                    const bool ln_sep_ag = !LN.fused_q_gate && e->has_attn_gate && LN.agate_proj.kind != MAT_NONE;
                    bool next_h32 = false;
                    if (dp4a_attn_block_mode(LN, ln_sep_ag, next_h32)) {
                        if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm_q8(
                            e->roce, e->d_down, e->d_x, post_ff_w, next_in_w, nullptr,
                            e->d_xq8, e->d_xsc, e->d_xsum, M, H,
                            e->residual_mult, e->post_norm_eps, e->rms_eps,
                            e->rmsnorm_unit_offset ? 1u : 0u, next_h32 ? 1u : 0u, e->stream), "mlp_down_ar_q8")) return false;
                        e->cur_launches++;
                        prev_fused_next_norm = true;
                        x_q8_ready  = true;
                        x_q8_is_h32 = next_h32;
                        goto after_res2_norm;
                    }
                }
                const BeMatrix* next_q_w = (has_next_l && e->layers[li + 1u].kind == LAYER_ATTN) ? &e->layers[li + 1u].q_proj : nullptr;
                const bool next_q_h32 = (next_q_w && next_q_w->kind == MAT_JANGH2 && next_q_w->had_block == 32u);
                const uint32_t M_pad = (M >= 17u) ? ((M + 15u) & ~15u) : M;
                void*  out_fp8 = nullptr;
                float* out_sx  = nullptr;
#ifdef BE_HAS_CUBLASLT
                if (M >= 17u && next_in_w && next_q_w && e->fp8_pf.ensure(M_pad, std::max(next_q_w->N, H), H, e->stream)) {
                    out_fp8 = e->fp8_pf.d_x_fp8;
                    out_sx  = e->fp8_pf.d_sx;
                }
#endif
                if (!check_roce_rc(e, be_roce_allreduce_f32_bf16wire_resnorm(
                    e->roce, e->d_down, e->d_x, post_ff_w, next_in_w, e->d_norm, out_fp8, out_sx,
                    M, M_pad, H, e->residual_mult, e->post_norm_eps, e->rms_eps,
                    e->rmsnorm_unit_offset ? 1u : 0u, next_q_h32 ? 1u : 0u, e->stream), "mlp_down_ar")) return false;
                e->cur_launches++;
                prev_fused_next_norm = (next_in_w != nullptr);
#ifdef BE_HAS_CUBLASLT
                if (out_fp8) {
                    e->fp8_pf.last_x_tag = e->d_norm;
                    e->fp8_pf.last_x_M   = M;
                    e->fp8_pf.last_x_K   = H;
                    e->fp8_pf.last_x_h32 = next_q_h32;
                } else {
                    e->fp8_pf.invalidate_x_cache();
                }
#endif
                goto after_res2_norm;
            }
        }

        /* Residual #2 (+ 1-launch fused next-layer pre-attn RMSNorm + Q8-g64 on 1x M<=16 DP4A!) */
        e->prof_mark(be_engine::PB_NORM_HC);
        if (M <= 16u && (li + 1u < e->layers.size()) && e->d_xq8 && H <= e->xq8_max_k) {
            const CausalLayer& LN = e->layers[li + 1u];
            const float* post_ff_w = (e->has_sandwich_norm && L.d_post_ff_norm) ? L.d_post_ff_norm : nullptr;
            const float* next_in_w = LN.d_in_norm;
            const bool ln_sep_ag = !LN.fused_q_gate && e->has_attn_gate && LN.agate_proj.kind != MAT_NONE;
            bool next_h32 = false;
            if (next_in_w && dp4a_attn_block_mode(LN, ln_sep_ag, next_h32)) {
                be_launch_pdl(e->stream, dim3(M), dim3(256u), 0, true,
                    k_eng_sandwich_res_rmsnorm_q8_g64,
                    e->d_x, e->d_down, post_ff_w, next_in_w, static_cast<float*>(nullptr),
                    e->d_xq8, e->d_xsc, e->d_xsum, M, H,
                    e->residual_mult, e->post_norm_eps, e->rms_eps,
                    e->rmsnorm_unit_offset ? 1u : 0u, next_h32 ? 1u : 0u);
                e->cur_launches++;
                prev_fused_next_norm = true;
                x_q8_ready  = true;
                x_q8_is_h32 = next_h32;
                goto after_res2_norm;
            }
        }
        if (e->has_sandwich_norm && L.d_post_ff_norm) {
            k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(e->d_down, L.d_post_ff_norm, e->d_down, M, H, e->post_norm_eps, e->rmsnorm_unit_offset ? 1u : 0u);
            e->cur_launches++;
        }
        k_eng_add_scaled_f32<<<static_cast<unsigned>((static_cast<size_t>(M) * H + 255) / 256), 256, 0, e->stream>>>(
            e->d_x, e->d_down, e->residual_mult, static_cast<size_t>(M) * H);
        e->cur_launches++;
        after_res2_norm:;

        if (capture_taps && e->df2.loaded && loop_idx == 0u && !e->df2.target_layer_ids.empty()) {
            const uint32_t n_taps = static_cast<uint32_t>(e->df2.target_layer_ids.size());
            const uint32_t col_lo = e->df2.tp_rank * e->df2.fc_k_loc;
            for (uint32_t ti = 0u; ti < n_taps; ++ti) {
                if (e->df2.target_layer_ids[ti] == li) {
                    float* taps = e->df2.ensure_taps(M);
                    if (taps) {
                        const size_t tot = static_cast<size_t>(M) * H;
                        if (use_bf16_x_pf) {
                            bloodengine::spark::dflash2::k_df2_capture_tap_bf16<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                                e->d_x_bf16, taps, M, H, ti, col_lo, e->df2.fc_k_loc);
                        } else {
                            bloodengine::spark::dflash2::k_df2_capture_tap_f32<<<static_cast<unsigned>((tot + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                                e->d_x, taps, M, H, ti, col_lo, e->df2.fc_k_loc);
                        }
                        e->cur_launches++;
                    }
                    break;
                }
            }
        }
    }
    if (use_bf16_x_pf && nloops > 1u) {
        const size_t tot_x = static_cast<size_t>(M) * H;
        k_eng_bf16_to_f32<<<static_cast<unsigned>((tot_x + 255ULL) / 256ULL), 256, 0, e->stream>>>(e->d_x_bf16, e->d_x, tot_x);
        e->cur_launches++;
    }
    if (nloops > 1u && !e->skip_loop_final_norm) {
        e->prof_mark(be_engine::PB_NORM_HC);
        k_eng_rmsnorm_rows<<<M, 256, 0, e->stream>>>(e->d_x, e->d_final_norm, e->d_x, M, H, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
        e->cur_launches++;
        if (use_bf16_x_pf && loop_idx + 1u < nloops) {
            const size_t tot_x = static_cast<size_t>(M) * H;
            k_eng_f32_to_bf16<<<static_cast<unsigned>((tot_x + 255ULL) / 256ULL), 256, 0, e->stream>>>(e->d_x, e->d_x_bf16, tot_x);
            e->cur_launches++;
        }
    }
    } /* end loop_idx */

    /* 3. Final RMSNorm + LM Head on last row */
    if (compute_logits) {
        if (use_bf16_x_pf && nloops == 1u) {
            const size_t last_off = static_cast<size_t>(M - 1u) * H;
            k_eng_bf16_to_f32<<<static_cast<unsigned>((H + 255u) / 256u), 256, 0, e->stream>>>(
                e->d_x_bf16 + last_off, e->d_x + last_off, H);
            e->cur_launches++;
        }
        const float* last_x = e->d_x + static_cast<size_t>(M - 1u) * H;
        const float* head_in = last_x;
        if (nloops == 1u || e->skip_loop_final_norm) {
            e->prof_mark(be_engine::PB_NORM_HC);
            k_eng_rmsnorm_rows<<<1, 256, 0, e->stream>>>(last_x, e->d_final_norm, e->d_norm, 1u, H, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
            e->cur_launches++;
            head_in = e->d_norm;
        }
        e->prof_mark(be_engine::PB_LM_HEAD);
        run_lm_head_argmax(e, head_in, 1u);
    }
    if (!d_start_pos && slot < be_engine::kMaxSparkBatchSlots) {
        e->slot_recurrent_pos[slot] = start_pos + M;
    }
    e->prof_mark(be_engine::PB_NONE);
    return !e->roce_fault;
}

/* ============================================================================
 * 7. Public Engine Lifecycle, BERT Embed, Vision Forward, Generation & Batching
 * ============================================================================ */
extern "C" int32_t be_engine_load(const be_engine_opts_t *opts, be_engine_t **out_eng, be_engine_info_t *out_info) try {
    if (!opts || !opts->model_path || !out_eng) return BE_ERR_INVALID_ARG;
    if (opts->struct_size != static_cast<uint32_t>(sizeof(be_engine_opts_t)) ||
        opts->abi_version != BE_SPARK_ENGINE_OPTS_ABI_VERSION) {
        return BE_ERR_ABI_MISMATCH;
    }
    *out_eng = nullptr;
    // A named Engram folder that isn't there is an error: loading on would quietly run the model without its tables.
    if (const char* dir = opts->engram_dir; dir && dir[0] && strcmp(dir, "auto") != 0 && strcmp(dir, "off") != 0 &&
        strcmp(dir, "none") != 0 && strcmp(dir, "0") != 0) {
        struct stat st{};
        if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
            fprintf(stderr, "Engram folder not found: %s\n", dir);
            return BE_ERR_INVALID_ARG;
        }
    }
    auto t0 = std::chrono::steady_clock::now();

    std::unique_ptr<be_engine, decltype(&be_engine_free)> owner(new be_engine(), be_engine_free);
    auto* e = owner.get();
    e->opts = *opts;
    if (e->opts.max_seq_len == 0) e->opts.max_seq_len = 2048;
    if (e->opts.max_batch_size == 0) e->opts.max_batch_size = 1;
    if (e->opts.tp_world_size == 0) e->opts.tp_world_size = 1;
    cudaStreamCreate(&e->stream);
    e->prof_init(e->opts.profile_ms != 0);
#ifdef BE_HAS_CUBLASLT
    cublasLtCreate(&e->lt_handle);
#endif
    /* Sample file-backed page-cache baseline AFTER CUDA/cuBLASLt init (before any model file I/O). */
    uint64_t cached_before = read_cached_kb();

    /* Zero-Root GB10 UMA Fast-Page Decoy Drain held across RoCE slabs + weights + KV + prewarm, released on return!
     * Headroom-aware: automatically skips/shrinks decoys on >85 GiB/rank frontier models to avoid UMA pressure. */
    BeFastPageGuard fast_page_guard(opts->model_path, e->opts.tp_world_size);
    const uint32_t ws = e->opts.tp_world_size;
    if ((ws != 1u && ws != 2u && ws != 3u && ws != 4u) || e->opts.tp_rank >= ws) {
        fprintf(stderr, "Invalid Spark TP rank %u for world size %u (expected 1..4 ranks)\n", e->opts.tp_rank, ws);
        return BE_ERR_INVALID_ARG;
    }
    if (ws > 1u) {
        be_roce_config_t rc{};
        rc.rank = e->opts.tp_rank;
        rc.world_size = ws;
        rc.mtu_bytes = 4096;
        rc.enable_inline_rdma = 1;
        rc.bootstrap_port = e->opts.roce_port ? e->opts.roce_port : 29520u;
        rc.peer_host = e->opts.roce_peer_host;
        rc.max_msg_bytes = 32ULL << 20;
        if (be_roce_init(&rc, &e->roce) != BE_OK) { return BE_ERR_COMM_FAILED; }
    }
#ifdef BE_HAS_CUBLASLT
    e->fp8_pf.roce_comm     = e->roce;
    e->fp8_pf.tp_rank       = e->opts.tp_rank;
    e->fp8_pf.tp_world_size = e->opts.tp_world_size;
    e->fp8_pf.roce_bcast_fn = [](void* comm_p, void* msg64) -> int32_t {
        return be_roce_bcast_ctrl_64b(static_cast<be_roce_comm_t*>(comm_p), msg64);
    };
    const char* pf_wire_env = std::getenv("BE_ROCE_PREFILL_WIRE");
    if (!pf_wire_env || std::strcmp(pf_wire_env, "bf16") != 0) {
        e->fp8_pf.roce_c0_mxfp8_fn = [](
            void* comm_p, const void* c0, const float* sxi, const float* swi, const float* bias,
            float* xr, const float* pw, const float* nw, float* on, void* fp8, float* sx,
            uint32_t r, uint32_t rp, uint32_t cols, float rm, float pe, float ne, uint32_t uo, uint32_t h32, void* st) -> int32_t
        {
            return be_roce_allreduce_c0_mxfp8wire_resnorm(
                static_cast<be_roce_comm_t*>(comm_p), c0, sxi, swi, bias,
                xr, pw, nw, on, fp8, sx, r, rp, cols, rm, pe, ne, uo, h32, st);
        };
        e->fp8_pf.roce_c0_mxfp8_bf16x_fn = [](
            void* comm_p, const void* c0, const float* sxi, const float* swi, const float* bias,
            void* xr, const float* pw, const float* nw, float* on, void* fp8, float* sx,
            uint32_t r, uint32_t rp, uint32_t cols, float rm, float pe, float ne, uint32_t uo, uint32_t h32, void* st) -> int32_t
        {
            return be_roce_allreduce_c0_mxfp8wire_resnorm_bf16x(
                static_cast<be_roce_comm_t*>(comm_p), c0, sxi, swi, bias,
                xr, pw, nw, on, fp8, sx, r, rp, cols, rm, pe, ne, uo, h32, st);
        };
    }
#endif
    uint32_t target_chunk = (e->opts.tp_world_size >= 3u) ? 8192u : 4096u;
    if (const char* v = std::getenv("BE_ATTN_TILES"); v && v[0]) e->attn_tiles = strcmp(v, "0") != 0;
    if (const char* ep = std::getenv("BE_EXACT_PREFILL"); ep && ep[0]) {
        e->exact_prefill_parity = (strcmp(ep, "0") != 0 && strcmp(ep, "false") != 0 && strcmp(ep, "FALSE") != 0);
    }
    if (const char* pce = std::getenv("BE_PREFILL_CHUNK")) {
        long v = std::strtol(pce, nullptr, 10);
        if (v >= 256 && v <= 32768) target_chunk = static_cast<uint32_t>((v + 15) & ~15);
    }
    e->max_m = std::min<uint32_t>(target_chunk, std::max<uint32_t>(e->opts.max_seq_len, 256u));

    uint64_t config_hash = 0;
    std::string mpath = opts->model_path;
    e->model_path_id = mpath;
    TensorStore ts;
    ts.use_dio = (opts->use_direct_io != 0);
    bool is_gguf = (mpath.size() > 5 && mpath.substr(mpath.size() - 5) == ".gguf");
    uint64_t tot_bytes = 0;
    uint64_t kv_tot = 0;
    auto upload_inv_freq = [&](CausalLayer& layer, const std::vector<float>& inv) {
        const size_t bytes = inv.size() * sizeof(float);
        if (cudaMalloc(&layer.d_rope_inv_freq, bytes) != cudaSuccess || !layer.d_rope_inv_freq) {
            layer.d_rope_inv_freq = nullptr;
            throw OutOfMemory{"model.rope_inv_freq"};
        }
        cudaMemcpy(layer.d_rope_inv_freq, inv.data(), bytes, cudaMemcpyHostToDevice);
        tot_bytes += bytes;
    };
    enum Split { Rows, Columns, KvHeads };
    auto load_shard = [&](const std::string& name, uint32_t n, uint32_t k, Split split,
                          BeMatrix& out, bool bias = true, uint32_t sub = 0, GgufPairedRows pairs = {}) {
        uint32_t parts = ws, rank = e->opts.tp_rank;
        if (split == KvHeads && e->info.num_kv_heads < ws && e->info.num_kv_heads) {
            parts = e->info.num_kv_heads;
            rank /= ws / parts;
        }
        const bool ok = load_matrix(ts, name, n, k, split == Columns ? 2 : 1, rank, parts,
                                    is_gguf ? 0u : e->opts.weight_mode, out, tot_bytes, bias, sub, pairs);
        if (!ok && ws > 1) {
            fprintf(stderr, "Spark TP%u cannot split %s [%u,%u] by %s: check weights and group alignment\n",
                    ws, name.c_str(), n, k, split == Columns ? "columns" : "rows");
        }
        if (!ok) throw TensorLoadError{name + ".weight"};
    };
    auto valid_heads = [&]() {
        const uint32_t q = e->info.num_q_heads, kv = e->info.num_kv_heads;
        if (ws == 1 || (q && kv && q % ws == 0 && q % kv == 0 &&
                        (kv % ws == 0 || ws % kv == 0))) return true;
        fprintf(stderr, "Spark TP%u cannot split %u query heads and %u KV heads\n", ws, q, kv);
        return false;
    };

    if (is_gguf) {
        if (!ts.index_gguf_file(mpath)) { return BE_ERR_IO_FAILED; }
        std::string arch = ts.gguf_str_kv["general.architecture"];
        if (arch == "qwen4exp" || arch == "qwen4moe" || arch == "qwen4_moe") {
            JVal empty_cfg{};
            e->frontier_kind = 1u;
            e->can_graph_decode = false;
            e->qwen4_rt = new Qwen4Runtime();
            if (!e->qwen4_rt->load(e, ts, nullptr, empty_cfg, mpath, true, tot_bytes, kv_tot)) {
                return BE_ERR_IO_FAILED;
            }
        } else {
        // Only layouts with adjacent rotary pairs in separate attn_q/attn_k tensors.
        // HF Mistral and Mixtral also use "llama". Llama 4, Qwen, Gemma and Phi do not.
        const bool paired_bias = arch == "llama" || arch == "mistral3" || arch == "granite" ||
            arch == "granite_swa" || arch == "granitemoe" || arch == "granitehybrid" ||
            arch == "llama-embed" || arch == "arcee" || arch == "smollm3" || arch == "nanbeige" ||
            arch == "cogvlm" || arch == "chameleon" || arch == "deci" || arch == "deepseek" ||
            arch == "llada" || arch == "eagle3" || arch == "nemotron_h" || arch == "nemotron_h_moe";
        // Some converters reorder only weights, including when unpacking fused QKV.
        const bool paired_qk = paired_bias || arch == "arctic" || arch == "baichuan" ||
            arch == "internlm2" || arch == "minicpm" || arch == "olmo" || arch == "xverse" ||
            arch == "bailingmoe" || arch == "muse-glimmer" || arch == "muse_glimmer";
        snprintf(e->info.arch_name, sizeof(e->info.arch_name), "gguf:%s", arch.c_str());
        snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "GGUF-native");
        if (arch.empty()) {
            fprintf(stderr, "Spark: GGUF file %s is missing general.architecture\n", mpath.c_str());
            return BE_ERR_IO_FAILED;
        }
        auto bad_gguf_dim = [&](const std::string& field, uint64_t val) {
            fprintf(stderr, "Spark: invalid %s (%llu) in GGUF %s\n",
                    field.c_str(), static_cast<unsigned long long>(val), mpath.c_str());
            return BE_ERR_INVALID_ARG;
        };
        const uint64_t g_layers = ts.gguf_u64_kv[arch + ".block_count"];
        const uint64_t g_hidden = ts.gguf_u64_kv[arch + ".embedding_length"];
        const uint64_t g_inter  = ts.gguf_u64_kv[arch + ".feed_forward_length"];
        const uint64_t g_qheads = ts.gguf_u64_kv[arch + ".attention.head_count"];
        if (g_layers == 0ULL || g_layers > (1ULL << 20)) return bad_gguf_dim(arch + ".block_count", g_layers);
        if (g_hidden == 0ULL || g_hidden > (1ULL << 24)) return bad_gguf_dim(arch + ".embedding_length", g_hidden);
        if (g_inter  == 0ULL || g_inter  > (1ULL << 24)) return bad_gguf_dim(arch + ".feed_forward_length", g_inter);
        if (g_qheads == 0ULL || g_qheads > (1ULL << 16)) return bad_gguf_dim(arch + ".attention.head_count", g_qheads);
        e->info.num_layers        = static_cast<uint32_t>(g_layers);
        e->info.hidden_size       = static_cast<uint32_t>(g_hidden);
        e->info.intermediate_size = static_cast<uint32_t>(g_inter);
        e->info.num_q_heads       = static_cast<uint32_t>(g_qheads);
        e->info.num_kv_heads      = static_cast<uint32_t>(ts.gguf_u64_kv[arch + ".attention.head_count_kv"]);
        if (e->info.num_kv_heads == 0 && ts.gguf_u64_arr_kv.count(arch + ".attention.head_count_kv")) {
            for (uint64_t v : ts.gguf_u64_arr_kv[arch + ".attention.head_count_kv"]) {
                if (v > e->info.num_kv_heads) e->info.num_kv_heads = static_cast<uint32_t>(v);
            }
        }
        if (e->info.num_kv_heads == 0) e->info.num_kv_heads = e->info.num_q_heads;
        e->info.head_dim          = static_cast<uint32_t>(ts.gguf_u64_kv[arch + ".attention.key_length"]);
        if (e->info.head_dim == 0) e->info.head_dim = e->info.hidden_size / e->info.num_q_heads;
        if (e->info.head_dim == 0) return bad_gguf_dim(arch + ".attention.key_length", 0);
        const TensorEntry* emb = ts.get("token_embd.weight");
        e->info.vocab_size = (emb && !emb->shape.empty()) ? static_cast<uint32_t>(emb->shape[0]) : 32000u;
        if (e->info.vocab_size == 0) return bad_gguf_dim("vocab_size", 0);
        for (const char* key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
                                "tokenizer.ggml.eom_token_id"}) {
            const auto id = ts.gguf_u64_kv.find(key);
            if (id != ts.gguf_u64_kv.end() && id->second < e->info.vocab_size && id->second <= INT32_MAX) {
                e->eos_ids.push_back(static_cast<int32_t>(id->second));
            }
        }
        if (ts.gguf_u64_kv.count(arch + ".num_loops") && ts.gguf_u64_kv[arch + ".num_loops"] > 1ULL) {
            e->num_loops = static_cast<uint32_t>(ts.gguf_u64_kv[arch + ".num_loops"]);
        }
        if (ts.gguf_u64_kv.count(arch + ".skip_loop_final_norm")) {
            e->skip_loop_final_norm = (ts.gguf_u64_kv[arch + ".skip_loop_final_norm"] != 0ULL);
        }
        if (ts.gguf_u64_kv.count(arch + ".expert_count")) {
            e->info.num_experts = static_cast<uint32_t>(ts.gguf_u64_kv[arch + ".expert_count"]);
        }
        if (ts.gguf_u64_kv.count(arch + ".expert_used_count")) {
            e->info.top_k = static_cast<uint32_t>(ts.gguf_u64_kv[arch + ".expert_used_count"]);
        }
        const uint32_t gguf_moe_inter = ts.gguf_u64_kv.count(arch + ".expert_feed_forward_length")
            ? static_cast<uint32_t>(ts.gguf_u64_kv[arch + ".expert_feed_forward_length"]) : e->info.intermediate_size;
        const uint32_t gguf_sc_k = ts.gguf_u64_kv.count(arch + ".shortconv.l_cache")
            ? static_cast<uint32_t>(ts.gguf_u64_kv[arch + ".shortconv.l_cache"]) : 3u;
        const uint32_t gguf_gating_fn = ts.gguf_u64_kv.count(arch + ".expert_gating_func")
            ? static_cast<uint32_t>(ts.gguf_u64_kv[arch + ".expert_gating_func"]) : 0u;
        const uint32_t gguf_swa_win = ts.gguf_u64_kv.count(arch + ".attention.sliding_window")
            ? static_cast<uint32_t>(ts.gguf_u64_kv[arch + ".attention.sliding_window"]) : 0u;
        const bool is_gguf_muse = (arch == "muse-glimmer" || arch == "muse_glimmer");
        const bool is_gguf_lfm2 = (arch == "lfm2" || arch == "lfm2moe");
        if (ts.gguf_f64_kv.count(arch + ".final_logit_softcapping")) {
            e->final_softcap = static_cast<float>(ts.gguf_f64_kv[arch + ".final_logit_softcapping"]);
        }
        if (ts.gguf_f64_kv.count(arch + ".attn_logit_softcapping")) {
            e->attn_softcap = static_cast<float>(ts.gguf_f64_kv[arch + ".attn_logit_softcapping"]);
        }
        if (ts.gguf_f64_kv.count(arch + ".logit_scale") && ts.gguf_f64_kv[arch + ".logit_scale"] > 0.0) {
            e->output_mult = static_cast<float>(ts.gguf_f64_kv[arch + ".logit_scale"]);
        }
        e->rms_eps = ts.gguf_f64_kv.count(arch + ".attention.layer_norm_rms_epsilon")
            ? static_cast<float>(ts.gguf_f64_kv[arch + ".attention.layer_norm_rms_epsilon"]) : 1e-5f;
        e->post_norm_eps = e->rms_eps;
        float theta = ts.gguf_f64_kv.count(arch + ".rope.freq_base")
            ? static_cast<float>(ts.gguf_f64_kv[arch + ".rope.freq_base"]) : 10000.0f;
        float rope_scale = 1.0f;
        bool gguf_dyn_ntk = false;
        float gguf_dyn_factor = 1.0f;
        uint32_t gguf_orig_ctx = 0u;
        const std::string gguf_rst = ts.gguf_str_kv[arch + ".rope.scaling.type"];
        if (gguf_rst == "linear") {
            const float factor = static_cast<float>(ts.gguf_f64_kv[arch + ".rope.scaling.factor"]);
            if (std::isfinite(factor) && factor > 0.0f) rope_scale = factor;
        } else if (gguf_rst == "dynamic" || gguf_rst == "dynamic_ntk") {
            const float factor = static_cast<float>(ts.gguf_f64_kv[arch + ".rope.scaling.factor"]);
            uint64_t orig_c = ts.gguf_u64_kv.count(arch + ".rope.scaling.orig_ctx_len")
                ? ts.gguf_u64_kv[arch + ".rope.scaling.orig_ctx_len"]
                : (ts.gguf_u64_kv.count(arch + ".context_length") ? ts.gguf_u64_kv[arch + ".context_length"] : 4096ULL);
            if (std::isfinite(factor) && factor > 1.0f && orig_c > 0ULL && orig_c <= UINT32_MAX) {
                gguf_dyn_ntk = true;
                gguf_dyn_factor = factor;
                gguf_orig_ctx = static_cast<uint32_t>(orig_c);
                if (e->opts.max_seq_len > gguf_orig_ctx) e->can_graph_decode = false;
            }
        }
        if (arch == "granite") {
            auto scale = [&](const char* suffix, float fallback) {
                const float v = static_cast<float>(ts.gguf_f64_kv[arch + suffix]);
                return std::isfinite(v) && v > 0.0f ? v : fallback;
            };
            e->embed_scale = scale(".embedding_scale", 1.0f);
            e->direct_attn_scale = scale(".attention.scale", 0.0f);
            e->residual_mult = scale(".residual_scale", 1.0f);
            // Granite stores the same divisor as logits_scaling in config.json.
            e->output_mult = 1.0f / scale(".logit_scale", 1.0f);
            if (e->embed_scale != 1.0f || e->direct_attn_scale > 0.0f || e->residual_mult != 1.0f)
                config_hash |= 8u; // Older KV snapshots used unscaled hidden states.
        }
        std::vector<float> inv_freq;
        if (arch == "llama") {
            inv_freq = gguf_llama_inv_freq(ts, e->info.head_dim, theta, rope_scale);
            // Fused prefill also divides by rope_scale, while decode uses the table directly.
            if (!inv_freq.empty()) rope_scale = 1.0f;
        }
        const bool is_gemma = arch == "gemma2" || arch == "gemma3";
        float local_theta = theta;
        if (is_gemma) {
            e->rmsnorm_unit_offset = true; e->mlp_act = 1; e->embed_scale = sqrtf((float)e->info.hidden_size); e->has_sandwich_norm = true;
            if (arch == "gemma3") {
                const float swa = static_cast<float>(ts.gguf_f64_kv[arch + ".rope.freq_base_swa"]);
                local_theta = std::isfinite(swa) && swa > 0.0f ? swa : 10000.0f; // Older files lack the key.
            }
            // 27B divides attention scores by hidden/heads. GGUF has no key for that.
            if (e->info.num_layers == (arch == "gemma2" ? 46u : 62u))
                e->attn_scale_mult = sqrtf(static_cast<float>(e->info.head_dim) * e->info.num_q_heads / e->info.hidden_size);
        }
        if (is_gguf_muse) {
            e->embed_rmsnorm = true; e->has_sandwich_norm = true; e->has_attn_gate = true; e->has_qk_norm = true;
            e->post_norm_eps = 1e-8f;
            e->rmsnorm_unit_offset = false;
            if (const TensorEntry* ne = ts.get("blk.0.attn_norm.weight")) {
                std::vector<uint8_t> rn;
                if (ts.read_tensor_host("blk.0.attn_norm.weight", rn) && !ne->shape.empty()) {
                    size_t cnt = static_cast<size_t>(ne->shape[0]);
                    double s = 0.0;
                    for (size_t i = 0; i < cnt; ++i) s += static_cast<double>(host_elem_to_f32(rn.data(), ne->dtype, i));
                    e->rmsnorm_unit_offset = ((s / static_cast<double>(cnt)) <= 0.85);
                }
            }
        }

        if (!valid_heads()) { return BE_ERR_INVALID_ARG; }
        const uint32_t gguf_kv_ws   = std::min(ws, e->info.num_kv_heads);
        e->q_heads_loc = e->info.num_q_heads / e->opts.tp_world_size;
        e->kv_heads_loc = e->info.num_kv_heads / gguf_kv_ws;
        e->inter_loc = e->info.intermediate_size / e->opts.tp_world_size;

        /* Load GGUF embed_tokens (dequant any GGUF quantized type -> F32 for fast O(1) gather) */
        if (emb && emb->dtype.rfind("GGUF_", 0) == 0) {
            static constexpr int8_t kHostIq4Nl[16] = { -127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113 };
            std::vector<uint8_t> raw;
            ts.read_tensor_host("token_embd.weight", raw);
            const uint32_t H = e->info.hidden_size;
            std::vector<float> ef32(static_cast<size_t>(e->info.vocab_size) * H);
            if (emb->dtype == "GGUF_Q4_0" || emb->dtype == "GGUF_Q4_1" || emb->dtype == "GGUF_Q5_0" ||
                emb->dtype == "GGUF_Q5_1" || emb->dtype == "GGUF_Q8_0" || emb->dtype == "GGUF_IQ4_NL") {
                uint32_t bpr = H / 32u;
                for (uint32_t r = 0; r < e->info.vocab_size; ++r) {
                    for (uint32_t b = 0; b < bpr; ++b) {
                        size_t base = static_cast<size_t>(r) * H + b * 32u;
                        if (emb->dtype == "GGUF_Q4_0") {
                            const EngGgufQ40* bk = reinterpret_cast<const EngGgufQ40*>(raw.data()) + (size_t)r * bpr + b;
                            __half dh; memcpy(&dh, &bk->d, 2); float sc = __half2float(dh);
                            for (uint32_t j = 0; j < 16; ++j) {
                                ef32[base + j]      = ((int)(bk->qs[j] & 15u) - 8) * sc;
                                ef32[base + j + 16] = ((int)(bk->qs[j] >> 4u) - 8) * sc;
                            }
                        } else if (emb->dtype == "GGUF_IQ4_NL") {
                            const EngGgufIQ4NL* bk = reinterpret_cast<const EngGgufIQ4NL*>(raw.data()) + (size_t)r * bpr + b;
                            __half dh; memcpy(&dh, &bk->d, 2); float sc = __half2float(dh);
                            for (uint32_t j = 0; j < 16; ++j) {
                                ef32[base + j]      = static_cast<float>(kHostIq4Nl[bk->qs[j] & 15u]) * sc;
                                ef32[base + j + 16] = static_cast<float>(kHostIq4Nl[bk->qs[j] >> 4u]) * sc;
                            }
                        } else if (emb->dtype == "GGUF_Q4_1") {
                            const EngGgufQ41* bk = reinterpret_cast<const EngGgufQ41*>(raw.data()) + (size_t)r * bpr + b;
                            __half dh, mh; memcpy(&dh, &bk->d, 2); memcpy(&mh, &bk->m, 2);
                            float sc = __half2float(dh), mn = __half2float(mh);
                            for (uint32_t j = 0; j < 16; ++j) {
                                ef32[base + j]      = (bk->qs[j] & 15u) * sc + mn;
                                ef32[base + j + 16] = (bk->qs[j] >> 4u) * sc + mn;
                            }
                        } else if (emb->dtype == "GGUF_Q5_0") {
                            const EngGgufQ50* bk = reinterpret_cast<const EngGgufQ50*>(raw.data()) + (size_t)r * bpr + b;
                            __half dh; memcpy(&dh, &bk->d, 2); float sc = __half2float(dh);
                            uint32_t qh = 0; memcpy(&qh, bk->qh, 4);
                            for (uint32_t j = 0; j < 16; ++j) {
                                uint32_t lo = (bk->qs[j] & 15u) | (((qh >> j) & 1u) << 4u);
                                uint32_t hi = (bk->qs[j] >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u);
                                ef32[base + j]      = ((int)lo - 16) * sc;
                                ef32[base + j + 16] = ((int)hi - 16) * sc;
                            }
                        } else if (emb->dtype == "GGUF_Q5_1") {
                            const EngGgufQ51* bk = reinterpret_cast<const EngGgufQ51*>(raw.data()) + (size_t)r * bpr + b;
                            __half dh, mh; memcpy(&dh, &bk->d, 2); memcpy(&mh, &bk->m, 2);
                            float sc = __half2float(dh), mn = __half2float(mh);
                            uint32_t qh = 0; memcpy(&qh, bk->qh, 4);
                            for (uint32_t j = 0; j < 16; ++j) {
                                uint32_t lo = (bk->qs[j] & 15u) | (((qh >> j) & 1u) << 4u);
                                uint32_t hi = (bk->qs[j] >> 4u) | (((qh >> (j + 16u)) & 1u) << 4u);
                                ef32[base + j]      = lo * sc + mn;
                                ef32[base + j + 16] = hi * sc + mn;
                            }
                        } else {
                            const EngGgufQ80* bk = reinterpret_cast<const EngGgufQ80*>(raw.data()) + (size_t)r * bpr + b;
                            __half dh; memcpy(&dh, &bk->d, 2); float sc = __half2float(dh);
                            for (uint32_t j = 0; j < 32; ++j) ef32[base + j] = bk->qs[j] * sc;
                        }
                    }
                }
            } else if (emb->dtype == "GGUF_Q2_K") {
                uint32_t bpr = H / 256u;
                for (uint32_t r = 0; r < e->info.vocab_size; ++r) {
                    for (uint32_t b = 0; b < bpr; ++b) {
                        const EngGgufQ2K* bk = reinterpret_cast<const EngGgufQ2K*>(raw.data()) + (size_t)r * bpr + b;
                        __half dh, dmh; memcpy(&dh, &bk->d, 2); memcpy(&dmh, &bk->dmin, 2);
                        float d = __half2float(dh), dmin = __half2float(dmh);
                        for (uint32_t g = 0; g < 2u; ++g) for (uint32_t s = 0; s < 4u; ++s) for (uint32_t l = 0; l < 32u; ++l) {
                            uint8_t scb = bk->scales[g * 8u + s * 2u + (l >> 4u)];
                            uint32_t q = (bk->qs[g * 32u + l] >> (2u * s)) & 3u;
                            ef32[(size_t)r * H + b * 256u + g * 128u + s * 32u + l] = d * (scb & 15u) * q - dmin * (scb >> 4u);
                        }
                    }
                }
            } else if (emb->dtype == "GGUF_Q3_K") {
                uint32_t bpr = H / 256u;
                for (uint32_t r = 0; r < e->info.vocab_size; ++r) {
                    for (uint32_t b = 0; b < bpr; ++b) {
                        const EngGgufQ3K* bk = reinterpret_cast<const EngGgufQ3K*>(raw.data()) + (size_t)r * bpr + b;
                        __half dh; memcpy(&dh, &bk->d, 2); float d = __half2float(dh);
                        for (uint32_t g = 0; g < 2u; ++g) for (uint32_t s = 0; s < 4u; ++s) for (uint32_t l = 0; l < 32u; ++l) {
                            uint32_t is = g * 8u + s * 2u + (l >> 4u);
                            uint32_t low4 = (is < 8u) ? (bk->scales[is] & 15u) : ((bk->scales[is - 8u] >> 4u) & 15u);
                            uint32_t hi2  = (bk->scales[8u + (is & 3u)] >> (2u * (is >> 2u))) & 3u;
                            int32_t sc = static_cast<int32_t>(low4 | (hi2 << 4u)) - 32;
                            int32_t q = static_cast<int32_t>(((bk->qs[g * 32u + l] >> (2u * s)) & 3u) | (((bk->hmask[l] >> (4u * g + s)) & 1u) << 2u)) - 4;
                            ef32[(size_t)r * H + b * 256u + g * 128u + s * 32u + l] = d * static_cast<float>(sc * q);
                        }
                    }
                }
            } else if (emb->dtype == "GGUF_Q6_K") {
                uint32_t bpr = e->info.hidden_size / 256u;
                for (uint32_t r = 0; r < e->info.vocab_size; ++r) {
                    for (uint32_t b = 0; b < bpr; ++b) {
                        const EngGgufQ6K* bk = reinterpret_cast<const EngGgufQ6K*>(raw.data()) + (size_t)r * bpr + b;
                        __half dh; memcpy(&dh, &bk->d, 2); float d = __half2float(dh);
                        for (uint32_t h = 0; h < 2u; ++h) {
                            const uint8_t* qlh = bk->ql + h * 64u; const uint8_t* qhh = bk->qh + h * 32u; const int8_t* sch = bk->scales + h * 8u;
                            for (uint32_t l = 0; l < 32u; ++l) {
                                uint32_t is = l >> 4u; uint8_t qhb = qhh[l];
                                int q1 = (int)((qlh[l] & 15u) | (((qhb >> 0u) & 3u) << 4u)) - 32;
                                int q2 = (int)((qlh[l + 32u] & 15u) | (((qhb >> 2u) & 3u) << 4u)) - 32;
                                int q3 = (int)((qlh[l] >> 4u) | (((qhb >> 4u) & 3u) << 4u)) - 32;
                                int q4 = (int)((qlh[l + 32u] >> 4u) | (((qhb >> 6u) & 3u) << 4u)) - 32;
                                size_t base = (size_t)r * e->info.hidden_size + b * 256u + h * 128u + l;
                                ef32[base +  0u] = d * sch[is + 0u] * q1;
                                ef32[base + 32u] = d * sch[is + 2u] * q2;
                                ef32[base + 64u] = d * sch[is + 4u] * q3;
                                ef32[base + 96u] = d * sch[is + 6u] * q4;
                            }
                        }
                    }
                }
            } else if (emb->dtype == "GGUF_Q5_K") {
                uint32_t bpr = e->info.hidden_size / 256u;
                for (uint32_t r = 0; r < e->info.vocab_size; ++r) {
                    for (uint32_t b = 0; b < bpr; ++b) {
                        const EngGgufQ5K* bk = reinterpret_cast<const EngGgufQ5K*>(raw.data()) + (size_t)r * bpr + b;
                        __half dh, dmh; memcpy(&dh, &bk->d, 2); memcpy(&dmh, &bk->dmin, 2);
                        float d = __half2float(dh), dmin = __half2float(dmh);
                        for (uint32_t grp = 0; grp < 4u; ++grp) {
                            uint32_t is0 = grp * 2u, is1 = grp * 2u + 1u;
                            uint8_t s0, m0, s1, m1;
                            if (is0 < 4u) { s0 = bk->scales[is0] & 63u; m0 = bk->scales[is0 + 4u] & 63u; }
                            else { s0 = (bk->scales[is0 + 4u] & 15u) | ((bk->scales[is0 - 4u] >> 6u) << 4u); m0 = (bk->scales[is0 + 4u] >> 4u) | ((bk->scales[is0] >> 6u) << 4u); }
                            if (is1 < 4u) { s1 = bk->scales[is1] & 63u; m1 = bk->scales[is1 + 4u] & 63u; }
                            else { s1 = (bk->scales[is1 + 4u] & 15u) | ((bk->scales[is1 - 4u] >> 6u) << 4u); m1 = (bk->scales[is1 + 4u] >> 4u) | ((bk->scales[is1] >> 6u) << 4u); }
                            for (uint32_t l = 0; l < 32u; ++l) {
                                uint8_t qb = bk->qs[grp * 32u + l];
                                uint8_t qhb = bk->qh[l];
                                uint32_t q0 = (qb & 15u) + (((qhb >> (grp * 2u)) & 1u) ? 16u : 0u);
                                uint32_t q1 = (qb >> 4u) + (((qhb >> (grp * 2u + 1u)) & 1u) ? 16u : 0u);
                                size_t base = (size_t)r * e->info.hidden_size + b * 256u + grp * 64u + l;
                                ef32[base]       = d * s0 * q0 - dmin * m0;
                                ef32[base + 32u] = d * s1 * q1 - dmin * m1;
                            }
                        }
                    }
                }
            } else if (emb->dtype.rfind("GGUF_EXT:", 0) == 0) {
                uint32_t gtype = static_cast<uint32_t>(atoi(emb->dtype.c_str() + 9));
                uint32_t qk32 = 0, b32 = 0;
                if (be_gguf_ext_geom(gtype, &qk32, &b32) && qk32 > 0) {
                    size_t rb = (static_cast<size_t>(H) / qk32) * b32;
                    for (uint32_t r = 0; r < e->info.vocab_size; ++r) {
                        be_dequant_gguf_ext_row(gtype, raw.data() + static_cast<size_t>(r) * rb, H, &ef32[static_cast<size_t>(r) * H]);
                    }
                }
            } else {
                uint32_t bpr = e->info.hidden_size / 256u;
                for (uint32_t r = 0; r < e->info.vocab_size; ++r) {
                    for (uint32_t b = 0; b < bpr; ++b) {
                        const EngGgufQ4K* bk = reinterpret_cast<const EngGgufQ4K*>(raw.data()) + (size_t)r * bpr + b;
                        __half dh, dmh; memcpy(&dh, &bk->d, 2); memcpy(&dmh, &bk->dmin, 2);
                        float d = __half2float(dh), dmin = __half2float(dmh);
                        for (uint32_t grp = 0; grp < 4u; ++grp) {
                            uint32_t is0 = grp * 2u, is1 = grp * 2u + 1u;
                            uint8_t s0, m0, s1, m1;
                            if (is0 < 4u) { s0 = bk->scales[is0] & 63u; m0 = bk->scales[is0 + 4u] & 63u; }
                            else { s0 = (bk->scales[is0 + 4u] & 15u) | ((bk->scales[is0 - 4u] >> 6u) << 4u); m0 = (bk->scales[is0 + 4u] >> 4u) | ((bk->scales[is0] >> 6u) << 4u); }
                            if (is1 < 4u) { s1 = bk->scales[is1] & 63u; m1 = bk->scales[is1 + 4u] & 63u; }
                            else { s1 = (bk->scales[is1 + 4u] & 15u) | ((bk->scales[is1 - 4u] >> 6u) << 4u); m1 = (bk->scales[is1 + 4u] >> 4u) | ((bk->scales[is1] >> 6u) << 4u); }
                            for (uint32_t l = 0; l < 32u; ++l) {
                                uint8_t qb = bk->qs[grp * 32u + l];
                                size_t base = (size_t)r * e->info.hidden_size + b * 256u + grp * 64u + l;
                                ef32[base]       = d * s0 * (qb & 15u) - dmin * m0;
                                ef32[base + 32u] = d * s1 * (qb >> 4u) - dmin * m1;
                            }
                        }
                    }
                }
            }
            std::vector<uint16_t> ebf16(ef32.size());
            for (size_t i = 0; i < ef32.size(); ++i) ebf16[i] = host_f32_to_bf16(ef32[i]);
            e->embed_tokens.kind = MAT_BF16; e->embed_tokens.N = e->info.vocab_size; e->embed_tokens.K = e->info.hidden_size;
            if (cudaMalloc(&e->embed_tokens.d_w, ebf16.size() * 2) != cudaSuccess || !e->embed_tokens.d_w) {
                e->embed_tokens.d_w = nullptr;
                throw OutOfMemory{"token_embd.weight"};
            }
            cudaMemcpy(e->embed_tokens.d_w, ebf16.data(), ebf16.size() * 2, cudaMemcpyHostToDevice);
            e->embed_tokens.bytes = ebf16.size() * 2; tot_bytes += e->embed_tokens.bytes;
        } else {
            load_matrix(ts, "token_embd", e->info.vocab_size, e->info.hidden_size, 0, 0, 1, 0, e->embed_tokens, tot_bytes, false);
        }
        if (!load_vec_f32(ts, "output_norm.weight", &e->d_final_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size)) {
            load_vec_f32(ts, "token_embd_norm.weight", &e->d_final_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size);
        }
        if (e->embed_tokens.kind == MAT_NONE) throw TensorLoadError{"token_embd.weight"};
        if (!e->d_final_norm) throw TensorLoadError{"output_norm.weight"};
        if (is_gguf_muse && !e->rmsnorm_unit_offset && e->d_final_norm) {
            if (const TensorEntry* on = ts.get("output_norm.weight")) {
                std::vector<uint8_t> rn;
                if (ts.read_tensor_host("output_norm.weight", rn) && !on->shape.empty()) {
                    const size_t cnt = static_cast<size_t>(on->shape[0]);
                    std::vector<float> vf(cnt);
                    double s = 0.0;
                    for (size_t i = 0; i < cnt; ++i) {
                        vf[i] = host_elem_to_f32(rn.data(), on->dtype, i);
                        s += static_cast<double>(vf[i]);
                    }
                    if ((s / static_cast<double>(cnt)) <= 0.50) {
                        for (size_t i = 0; i < cnt; ++i) vf[i] += 1.0f;
                        cudaMemcpy(e->d_final_norm, vf.data(), cnt * sizeof(float), cudaMemcpyHostToDevice);
                    }
                }
            }
        }
        if (ts.has("output.weight")) {
            const bool shard_lm = (e->opts.tp_world_size > 1u) && ((e->info.vocab_size % (16u * e->opts.tp_world_size)) == 0u);
            e->lm_head_sharded_b16 = shard_lm;
            load_matrix(ts, "output", e->info.vocab_size, e->info.hidden_size,
                        shard_lm ? 3u : 0u, shard_lm ? e->opts.tp_rank : 0u, shard_lm ? e->opts.tp_world_size : 1u,
                        0, e->lm_head, tot_bytes, false);
        } else {
            e->tie_embeddings = true;
        }

        /* Block-256 aligned TP sharding for GGUF FFN when I is 256-aligned but not (tp_ws * 256)-aligned (e.g. Muse 19968 @ TP=4!) */
        const bool uneven_ffn_b256 = (e->opts.tp_world_size > 1u) &&
            ((e->info.intermediate_size % 256u) == 0u) &&
            ((e->info.intermediate_size % (e->opts.tp_world_size * 256u)) != 0u);
        uint32_t ffn_r0 = 0u, ffn_n_loc = e->info.intermediate_size;
        if (uneven_ffn_b256) {
            const uint32_t tot_b = e->info.intermediate_size / 256u;
            const uint32_t b_lo  = (tot_b * e->opts.tp_rank) / e->opts.tp_world_size;
            const uint32_t b_hi  = (tot_b * (e->opts.tp_rank + 1u)) / e->opts.tp_world_size;
            ffn_r0 = b_lo * 256u;
            ffn_n_loc = (b_hi - b_lo) * 256u;
            e->inter_loc = ffn_n_loc;
        }

        const auto swa_pat_it = ts.gguf_u64_arr_kv.find(arch + ".attention.sliding_window_pattern");
        // Gemma 2 alternates. Gemma 3 uses five local layers then one global.
        const uint64_t width = ts.gguf_u64_kv[arch + ".attention.sliding_window"];
        const uint32_t period = arch == "gemma2" ? 2u : arch == "gemma3" ? 6u : 0u;
        const auto pattern = ts.gguf_u64_kv.find(arch + ".attention.sliding_window_pattern");
        const bool use_window = width > 0 && width <= UINT32_MAX && (period || arch == "mistral") &&
            (pattern == ts.gguf_u64_kv.end() || pattern->second == period);
        e->layers.resize(e->info.num_layers);
        for (uint32_t li = 0; li < e->info.num_layers; ++li) {
            CausalLayer& L = e->layers[li];
            if (use_window && (!period || (li + 1) % period != 0)) {
                L.is_sliding = true;
                L.window = static_cast<uint32_t>(width);
            }
            L.rope_theta = L.is_sliding ? local_theta : theta;
            L.rope_scale = arch == "gemma3" && L.is_sliding ? 1.0f : rope_scale; // Gemma 3 stretches only global layers.
            if (gguf_dyn_ntk && !(arch == "gemma3" && L.is_sliding) && L.rope_theta > 0.0f) {
                L.rope_is_dynamic_ntk = true;
                L.rope_dyn_factor     = gguf_dyn_factor;
                L.rope_orig_max_pos   = gguf_orig_ctx;
            }
            if (!inv_freq.empty()) upload_inv_freq(L, inv_freq);
            if (is_gguf_muse && swa_pat_it != ts.gguf_u64_arr_kv.end() && li < swa_pat_it->second.size()) {
                if (swa_pat_it->second[li] != 0ULL) {
                    L.is_sliding = true;
                    L.window = gguf_swa_win;
                } else {
                    L.is_sliding = false;
                    L.rope_theta = 0.0f; /* Muse-Glimmer full-attention layers use NoPE */
                }
            }
            std::string lp = "blk." + std::to_string(li);
            const uint32_t norm_h = e->info.hidden_size;
            load_vec_f32(ts, lp + ".attn_norm.weight", &L.d_in_norm, nullptr, &tot_bytes, 0, 0, norm_h);
            if (ts.has(lp + ".post_attention_norm.weight")) {
                // Converted Gemma norms already include the unit offset, also in the Q/K and final norms.
                if (is_gemma) e->rmsnorm_unit_offset = false;
                load_vec_f32(ts, lp + ".post_attention_norm.weight", &L.d_post_attn_norm, nullptr, &tot_bytes, 0, 0, norm_h);
                load_vec_f32(ts, lp + ".ffn_norm.weight",            &L.d_pre_ff_norm, nullptr, &tot_bytes, 0, 0, norm_h);
                load_vec_f32(ts, lp + ".post_ffw_norm.weight",       &L.d_post_ff_norm, nullptr, &tot_bytes, 0, 0, norm_h);
            } else {
                load_vec_f32(ts, lp + ".ffn_norm.weight",            &L.d_post_attn_norm, nullptr, &tot_bytes, 0, 0, norm_h);
            }

            if (ts.has(lp + ".shortconv.in_proj.weight")) {
                L.kind = LAYER_SHORTCONV;
                L.sc_k = gguf_sc_k;
                L.o_needs_allreduce = false;
                const uint32_t H = e->info.hidden_size;
                const uint32_t sc_slots = std::min<uint32_t>(std::max<uint32_t>(e->opts.max_batch_size, 1u), be_engine::kMaxSparkBatchSlots);
                L.sc_state_slots = sc_slots;
                load_matrix(ts, lp + ".shortconv.in_proj",  3u * H, H, 0, 0, 1, 0, L.sc_in_proj, tot_bytes);
                load_matrix(ts, lp + ".shortconv.out_proj", H, H, 0, 0, 1, 0, L.sc_out_proj, tot_bytes);
                load_vec_f32(ts, lp + ".shortconv.conv.weight", &L.d_sc_conv_w, nullptr, &tot_bytes);
                const size_t sc_bytes = static_cast<size_t>(sc_slots) * H * (L.sc_k - 1u) * 4;
                if (sc_bytes && (cudaMalloc(&L.d_sc_state, sc_bytes) != cudaSuccess || !L.d_sc_state)) {
                    L.d_sc_state = nullptr;
                    throw OutOfMemory{"model.conv_state"};
                }
                cudaMemset(L.d_sc_state, 0, sc_bytes);
            } else {
                const bool l_paired_qk = paired_qk && (!is_gguf_muse || L.rope_theta > 0.0f);
                load_vec_f32(ts, lp + ".attn_q_norm.weight", &L.d_q_norm, nullptr, &tot_bytes);
                load_vec_f32(ts, lp + ".attn_k_norm.weight", &L.d_k_norm, nullptr, &tot_bytes);
                load_shard(lp + ".attn_q", e->info.num_q_heads * e->info.head_dim, e->info.hidden_size, Rows, L.q_proj, true, 0u, {l_paired_qk ? e->info.num_q_heads : 0u, paired_bias});
                load_shard(lp + ".attn_k", e->info.num_kv_heads * e->info.head_dim, e->info.hidden_size, KvHeads, L.k_proj, true, 0u, {l_paired_qk ? e->info.num_kv_heads : 0u, paired_bias});
                load_shard(lp + ".attn_v", e->info.num_kv_heads * e->info.head_dim, e->info.hidden_size, KvHeads, L.v_proj);
                if (ts.has(lp + ".attn_gate.weight")) {
                    e->has_attn_gate = true;
                    load_shard(lp + ".attn_gate", e->info.num_q_heads * e->info.head_dim, e->info.hidden_size, Rows, L.agate_proj);
                }
                load_shard(lp + ".attn_output", e->info.hidden_size, e->info.num_q_heads * e->info.head_dim, Columns, L.o_proj);
            }

            if (e->info.num_experts > 0 && ts.has(lp + ".ffn_gate_inp.weight") && ts.has(lp + ".ffn_gate_exps.weight")) {
                L.is_moe = true;
                L.moe_inter_loc = gguf_moe_inter;
                L.down_needs_allreduce = false;
                load_matrix(ts, lp + ".ffn_gate_inp", e->info.num_experts, e->info.hidden_size, 0, 0, 1, 0, L.moe_router, tot_bytes, true);
                load_vec_f32(ts, lp + ".exp_probs_b.bias", &L.d_expert_bias, nullptr, &tot_bytes);
                L.moe_use_sigmoid = (gguf_gating_fn == 2u) || (L.d_expert_bias != nullptr) || is_gguf_lfm2;
                L.exp_gate.resize(e->info.num_experts);
                L.exp_up.resize(e->info.num_experts);
                L.exp_down.resize(e->info.num_experts);
                for (uint32_t ex = 0; ex < e->info.num_experts; ++ex) {
                    load_matrix(ts, lp + ".ffn_gate_exps", gguf_moe_inter, e->info.hidden_size, 0, 0, 1, 0, L.exp_gate[ex], tot_bytes, false, ex * gguf_moe_inter);
                    load_matrix(ts, lp + ".ffn_up_exps",   gguf_moe_inter, e->info.hidden_size, 0, 0, 1, 0, L.exp_up[ex],   tot_bytes, false, ex * gguf_moe_inter);
                    load_matrix(ts, lp + ".ffn_down_exps", e->info.hidden_size, gguf_moe_inter, 0, 0, 1, 0, L.exp_down[ex], tot_bytes, false, ex * e->info.hidden_size);
                }
                build_gpu_moe_tables(L, e->info.num_experts);
                if (!L.gpu_moe_gguf) e->can_graph_decode = false;
                if (ts.has(lp + ".ffn_gate_shexp.weight") && ts.has(lp + ".ffn_up_shexp.weight") && ts.has(lp + ".ffn_down_shexp.weight")) {
                    uint32_t sh_inter = gguf_moe_inter;
                    if (const TensorEntry* ste = ts.get(lp + ".ffn_gate_shexp.weight")) {
                        if (!ste->shape.empty() && ste->shape[0] > 0) sh_inter = static_cast<uint32_t>(ste->shape[0]);
                    }
                    L.has_shared_expert = true;
                    load_matrix(ts, lp + ".ffn_gate_shexp", sh_inter, e->info.hidden_size, 0, 0, 1, 0, L.shared_gate, tot_bytes, false);
                    load_matrix(ts, lp + ".ffn_up_shexp",   sh_inter, e->info.hidden_size, 0, 0, 1, 0, L.shared_up,   tot_bytes, false);
                    load_matrix(ts, lp + ".ffn_down_shexp", e->info.hidden_size, sh_inter, 0, 0, 1, 0, L.shared_down, tot_bytes, false);
                    if (ts.has(lp + ".ffn_gate_inp_shexp.weight")) {
                        load_matrix(ts, lp + ".ffn_gate_inp_shexp", 1u, e->info.hidden_size, 0, 0, 1, 0, L.shared_expert_gate, tot_bytes, true);
                    }
                }
            } else if (uneven_ffn_b256) {
                load_matrix(ts, lp + ".ffn_gate", ffn_n_loc, e->info.hidden_size, 0, 0, 1, 0, L.gate_proj, tot_bytes, true, ffn_r0);
                load_matrix(ts, lp + ".ffn_up",   ffn_n_loc, e->info.hidden_size, 0, 0, 1, 0, L.up_proj,   tot_bytes, true, ffn_r0);
                load_matrix(ts, lp + ".ffn_down", e->info.hidden_size, e->info.intermediate_size, 0, 0, 1, 0, L.down_proj, tot_bytes, true, 0u, {}, ffn_r0, ffn_n_loc);
            } else {
                load_shard(lp + ".ffn_gate", e->info.intermediate_size, e->info.hidden_size, Rows, L.gate_proj);
                load_shard(lp + ".ffn_up",   e->info.intermediate_size, e->info.hidden_size, Rows, L.up_proj);
                load_shard(lp + ".ffn_down", e->info.hidden_size, e->info.intermediate_size, Columns, L.down_proj);
            }
        }
            if (is_gemma)
                config_hash |= arch == "gemma2" && rope_scale != 1.0f ? 12u : 4u; // Do not reuse KV computed with the old norms, scores or rotations.
        } /* end non-frontier GGUF */
    } else {
        /* Safetensors directory (config.json or Mistral Megatron params.json) */
        std::string cfg_path = mpath + "/config.json";
        std::string cfg_txt;
        JVal root_cfg;
        bool is_params_json = false;
        if (!read_file_text(cfg_path, cfg_txt)) {
            const std::string params_path = mpath + "/params.json";
            if (read_file_text(params_path, cfg_txt)) {
                cfg_path = params_path;
                is_params_json = true;
            } else {
                fprintf(stderr, "Spark: cannot read %s\n", cfg_path.c_str());
                return BE_ERR_IO_FAILED;
            }
        }
        if (!parse_json(cfg_txt, root_cfg) || root_cfg.kind != JVal::JObj) {
            fprintf(stderr, "Spark: %s is not a valid JSON object\n", cfg_path.c_str());
            return BE_ERR_IO_FAILED;
        }
        const bool has_safetensors = ts.index_safetensors_dir(mpath);
        const JVal* peek_cfg = root_cfg.has("text_config") ? root_cfg.get("text_config") : &root_cfg;
        const std::string peek_mt = peek_cfg
            ? peek_cfg->get_str("model_type", root_cfg.get_str("model_type", ""))
            : root_cfg.get_str("model_type", "");
        const bool allow_pack_dir = (peek_mt == "deepseek_v41" || peek_mt == "deepseek_v41_text" || peek_mt == "deepseek_v41_vl");
        if (!has_safetensors && !allow_pack_dir) { return BE_ERR_IO_FAILED; }

        config_hash = be_ssd_fnv1a_64(cfg_txt.data(), cfg_txt.size());
        const JVal* cfg = root_cfg.has("text_config") ? root_cfg.get("text_config") : &root_cfg;
        auto bad_cfg_dim = [&](const char* field, int64_t val) {
            fprintf(stderr, "Spark: invalid %s (%lld) in %s\n", field, static_cast<long long>(val), cfg_path.c_str());
            return BE_ERR_INVALID_ARG;
        };
        std::string mt = cfg->get_str("model_type", root_cfg.get_str("model_type", is_params_json ? "mistral5" : "llama"));
        snprintf(e->info.arch_name, sizeof(e->info.arch_name), "%s", mt.c_str());
        const bool is_mistral5_cfg =
            (mt == "nemochonk" || mt == "mistral5" || mt == "mistral_5" ||
             root_cfg.get_str("model_type", "") == "nemochonk" ||
             root_cfg.get_str("model_type", "") == "mistral5" ||
             (cfg->has("hybrid_layer_pattern") &&
              (cfg->has("wide_residual") || cfg->has("residual") || cfg->has("dsa") ||
               cfg->has("expert_latent_dim") ||
               (cfg->has("moe") && cfg->get("moe") && cfg->get("moe")->has("expert_latent_dim")) ||
               is_params_json)));

        if (mt == "qwen4_moe" || mt == "qwen4_moe_text") {
            e->frontier_kind = 1u;
            e->can_graph_decode = false;
            e->qwen4_rt = new Qwen4Runtime();
            if (!e->qwen4_rt->load(e, ts, cfg, root_cfg, mpath, false, tot_bytes, kv_tot)) return BE_ERR_IO_FAILED;
        } else if (mt == "hy_v4_flash" || mt == "hy_v4_flash_text") {
            e->frontier_kind = 2u;
            e->can_graph_decode = false;
            e->hy41_rt = new Hy41Runtime();
            if (!e->hy41_rt->load(e, ts, cfg, root_cfg, mpath, false, tot_bytes, kv_tot)) return BE_ERR_IO_FAILED;
        } else if (mt == "bailing_moe_v3_vl" || mt == "bailing_moe_v3" || mt == "bailing_moe_v3_text" || mt == "bailing_hybrid") {
            e->frontier_kind = 3u;
            e->can_graph_decode = false;
            e->ling33_rt = new Ling33Runtime();
            if (!e->ling33_rt->load(e, ts, cfg, root_cfg, mpath, false, tot_bytes, kv_tot)) return BE_ERR_IO_FAILED;
        } else if (mt == "deepseek_v41" || mt == "deepseek_v41_text") {
            e->frontier_kind = 4u;
            e->can_graph_decode = false;
            e->ds41_rt = new Ds41Runtime();
            if (!e->ds41_rt->load(e, ts, cfg, root_cfg, mpath, false, tot_bytes, kv_tot)) return BE_ERR_IO_FAILED;
        } else if (mt == "glm_loop" || mt == "glm_loop_text") {
            e->frontier_kind = 5u;
            e->can_graph_decode = false;
            e->glm54_rt = new Glm54Runtime();
            if (!e->glm54_rt->load(e, ts, cfg, root_cfg, mpath, false, tot_bytes, kv_tot)) return BE_ERR_IO_FAILED;
        } else if (mt == "kimi_k31" || mt == "kimi_linear" || root_cfg.get_str("model_type", "") == "kimi_k31") {
            e->frontier_kind = 6u;
            e->can_graph_decode = false;
            e->kimi31_rt = new Kimi31Runtime();
            if (!e->kimi31_rt->load(e, ts, cfg, root_cfg, mpath, false, tot_bytes, kv_tot)) return BE_ERR_IO_FAILED;
        } else if (is_mistral5_cfg) {
            e->frontier_kind = 7u;
            e->can_graph_decode = false;
            e->mistral5_rt = new Mistral5Runtime();
            if (!e->mistral5_rt->load(e, ts, cfg, root_cfg, mpath, is_params_json, tot_bytes, kv_tot)) return BE_ERR_IO_FAILED;
        } else if (mt == "inkling2_loop" || mt == "inkling2_loop_text" || mt == "inkling2" ||
                   root_cfg.get_str("model_type", "") == "inkling2_loop") {
            e->frontier_kind = 8u;
            e->can_graph_decode = false;
            e->inkling2_rt = new Inkling2Runtime();
            if (!e->inkling2_rt->load(e, ts, cfg, root_cfg, mpath, tot_bytes, kv_tot)) return BE_ERR_IO_FAILED;
        } else if (mt == "bert") {
            e->is_bert = true;
            ts.find_left_out_files("");
            e->info.is_bert = 1;
            const int64_t b_layers = cfg->get_i64("num_hidden_layers", 12);
            const int64_t b_hidden = cfg->get_i64("hidden_size", 384);
            const int64_t b_inter  = cfg->get_i64("intermediate_size", 1536);
            const int64_t b_heads  = cfg->get_i64("num_attention_heads", 12);
            const int64_t b_vocab  = cfg->get_i64("vocab_size", 30522);
            if (b_layers <= 0) return bad_cfg_dim("num_hidden_layers", b_layers);
            if (b_hidden <= 0) return bad_cfg_dim("hidden_size", b_hidden);
            if (b_inter  <= 0) return bad_cfg_dim("intermediate_size", b_inter);
            if (b_heads  <= 0) return bad_cfg_dim("num_attention_heads", b_heads);
            if (b_vocab  <= 0) return bad_cfg_dim("vocab_size", b_vocab);
            const int64_t b_hd = b_hidden / b_heads;
            if (b_hd <= 0) return bad_cfg_dim("head_dim", b_hd);
            e->info.num_layers        = static_cast<uint32_t>(b_layers);
            e->info.hidden_size       = static_cast<uint32_t>(b_hidden);
            e->info.intermediate_size = static_cast<uint32_t>(b_inter);
            e->info.num_q_heads       = static_cast<uint32_t>(b_heads);
            e->info.num_kv_heads      = e->info.num_q_heads;
            e->info.head_dim          = static_cast<uint32_t>(b_hd);
            e->info.vocab_size        = static_cast<uint32_t>(b_vocab);
            e->rms_eps                = static_cast<float>(cfg->get_f64("layer_norm_eps", 1e-12));
            snprintf(e->info.quant_summary, sizeof(e->info.quant_summary), "F32");

            // The token and position limits come from the tables, so a wrong config cannot widen them.
            uint32_t word_len = 0, pos_len = 0;
            load_vec_f32(ts, "embeddings.word_embeddings.weight", &e->d_bert_word, &word_len, &tot_bytes);
            load_vec_f32(ts, "embeddings.position_embeddings.weight", &e->d_bert_pos, &pos_len, &tot_bytes);
            e->info.vocab_size = std::min(e->info.vocab_size, word_len / e->info.hidden_size);
            e->bert_max_pos = pos_len / e->info.hidden_size;
            load_vec_f32(ts, "embeddings.token_type_embeddings.weight", &e->d_bert_type, nullptr, &tot_bytes);
            load_vec_f32(ts, "embeddings.LayerNorm.weight", &e->d_bert_emb_ln_w, nullptr, &tot_bytes);
            load_vec_f32(ts, "embeddings.LayerNorm.bias",   &e->d_bert_emb_ln_b, nullptr, &tot_bytes);

            e->bert_layers.resize(e->info.num_layers);
            for (uint32_t li = 0; li < e->info.num_layers; ++li) {
                BertLayer& BL = e->bert_layers[li];
                std::string p = "encoder.layer." + std::to_string(li);
                uint32_t H = e->info.hidden_size, I = e->info.intermediate_size;
                load_matrix(ts, p + ".attention.self.query", H, H, 0, 0, 1, 0, BL.q, tot_bytes);
                load_matrix(ts, p + ".attention.self.key",   H, H, 0, 0, 1, 0, BL.k, tot_bytes);
                load_matrix(ts, p + ".attention.self.value", H, H, 0, 0, 1, 0, BL.v, tot_bytes);
                load_matrix(ts, p + ".attention.output.dense", H, H, 0, 0, 1, 0, BL.o, tot_bytes);
                load_vec_f32(ts, p + ".attention.output.LayerNorm.weight", &BL.d_attn_ln_w, nullptr, &tot_bytes);
                load_vec_f32(ts, p + ".attention.output.LayerNorm.bias",   &BL.d_attn_ln_b, nullptr, &tot_bytes);
                load_matrix(ts, p + ".intermediate.dense", I, H, 0, 0, 1, 0, BL.inter, tot_bytes);
                load_matrix(ts, p + ".output.dense",       H, I, 0, 0, 1, 0, BL.out_proj, tot_bytes);
                load_vec_f32(ts, p + ".output.LayerNorm.weight", &BL.d_out_ln_w, nullptr, &tot_bytes);
                load_vec_f32(ts, p + ".output.LayerNorm.bias",   &BL.d_out_ln_b, nullptr, &tot_bytes);
            }
        } else {
            /* Causal LLM (Llama, Qwen2/3, Qwen3-MoE, Qwen3.5 GDN, Gemma-2/3, Muse-Glimmer, LFM2/2.5) */
            const bool is_gemma3 = mt == "gemma3" || mt == "gemma3_text";
            e->post_norm_only = mt == "olmo2";
            if (e->post_norm_only) config_hash ^= 256u; // Ignore pre-norm snapshots.
            const int64_t c_layers = cfg->get_i64("num_hidden_layers", 1);
            const int64_t c_hidden = cfg->get_i64("hidden_size", 1024);
            if (c_layers <= 0) return bad_cfg_dim("num_hidden_layers", c_layers);
            if (c_hidden <= 0) return bad_cfg_dim("hidden_size", c_hidden);
            const int64_t c_inter  = cfg->get_i64("intermediate_size", c_hidden * 4);
            const int64_t c_qheads = cfg->get_i64("num_attention_heads", is_gemma3 ? 8 : 16);
            if (c_inter  <= 0) return bad_cfg_dim("intermediate_size", c_inter);
            if (c_qheads <= 0) return bad_cfg_dim("num_attention_heads", c_qheads);
            const int64_t c_kvheads = cfg->get_i64("num_key_value_heads", is_gemma3 ? 4 : c_qheads);
            if (c_kvheads <= 0) return bad_cfg_dim("num_key_value_heads", c_kvheads);
            const int64_t c_hdim = cfg->has_value("head_dim")
                ? cfg->get_i64("head_dim", 0)
                : (is_gemma3 ? 256 : (c_hidden / c_qheads));
            if (c_hdim <= 0) return bad_cfg_dim("head_dim", c_hdim);
            const int64_t c_vocab = cfg->get_i64("vocab_size", is_gemma3 ? 262208 : 32000);
            if (c_vocab <= 0) return bad_cfg_dim("vocab_size", c_vocab);

            e->info.num_layers        = static_cast<uint32_t>(c_layers);
            e->info.hidden_size       = static_cast<uint32_t>(c_hidden);
            e->info.intermediate_size = static_cast<uint32_t>(c_inter);
            e->info.num_q_heads       = static_cast<uint32_t>(c_qheads);
            e->info.num_kv_heads      = static_cast<uint32_t>(c_kvheads);
            e->info.head_dim          = static_cast<uint32_t>(c_hdim);
            e->info.vocab_size        = static_cast<uint32_t>(c_vocab);
            std::string generation_text;
            JVal generation;
            if (read_file_text(mpath + "/generation_config.json", generation_text) &&
                parse_json(generation_text, generation)) {
                e->eos_ids = read_eos_ids(generation, e->info.vocab_size);
            }
            if (e->eos_ids.empty()) e->eos_ids = read_eos_ids(*cfg, e->info.vocab_size);
            if (e->eos_ids.empty() && cfg != &root_cfg) e->eos_ids = read_eos_ids(root_cfg, e->info.vocab_size);

            e->info.num_experts       = static_cast<uint32_t>(cfg->get_i64("num_experts", cfg->get_i64("num_local_experts", 0)));
            e->info.top_k             = static_cast<uint32_t>(cfg->get_i64("num_experts_per_tok", 0));
            e->moe_norm_topk          = cfg->get_bool("norm_topk_prob", mt != "olmoe");
            e->num_loops              = static_cast<uint32_t>(std::max<int64_t>(1, cfg->get_i64("num_loops", 1)));
            e->skip_loop_final_norm   = cfg->get_bool("skip_loop_final_norm", false);
            const double layer_eps = cfg->get_f64("layer_norm_eps",
                cfg->get_f64("layer_norm_epsilon", cfg->get_f64("norm_epsilon", is_gemma3 ? 1e-6 : 1e-5)));
            e->rms_eps                = static_cast<float>(cfg->get_f64("rms_norm_eps", cfg->get_f64("norm_eps", layer_eps)));
            e->post_norm_eps          = static_cast<float>(cfg->get_f64("post_norm_eps", e->rms_eps));
            e->tie_embeddings         = cfg->get_bool("tie_word_embeddings", false);
            e->attn_scale_mult        = static_cast<float>(cfg->get_f64("qk_scale_factor", 1.0));
            e->attn_softcap           = static_cast<float>(cfg->get_f64("attn_logit_softcapping", 0.0));
            e->final_softcap          = static_cast<float>(cfg->get_f64("final_logit_softcapping", 0.0));
            e->output_mult            = static_cast<float>(cfg->get_f64("output_multiplier", 1.0));
            if (cfg->has("embedding_multiplier")) e->embed_scale = static_cast<float>(cfg->get_f64("embedding_multiplier", 1.0));
            if (cfg->has("attention_multiplier")) e->direct_attn_scale = static_cast<float>(cfg->get_f64("attention_multiplier", 0.0));
            if (cfg->has("logits_scaling")) {
                double ls = cfg->get_f64("logits_scaling", 1.0);
                if (ls > 0.0) e->output_mult = static_cast<float>(1.0 / ls);
            }
            if (const JVal* scale = cfg->get("logit_scale"); scale && scale->kind != JVal::JNull) {
                // Cohere scales the logits directly. Granite's logits_scaling is a divisor.
                if (cfg->has("output_multiplier") || cfg->has("logits_scaling")) {
                    fprintf(stderr, "Spark: ignoring logit_scale in favor of output_multiplier or logits_scaling\n");
                } else if ((mt == "cohere" || mt == "cohere2") && scale->kind == JVal::JNum) {
                    e->output_mult = static_cast<float>(scale->num);
                } else {
                    fprintf(stderr, "Spark: unsupported logit_scale for %s, leaving logits unscaled\n", mt.c_str());
                }
            }
            if (cfg->has("residual_multiplier")) e->residual_mult = static_cast<float>(cfg->get_f64("residual_multiplier", 1.0));

            bool is_muse  = (mt == "muse_glimmer" || mt == "muse_glimmer_text");
            bool is_gemma = (mt == "gemma2" || mt == "gemma3" || mt == "gemma3_text");
            bool is_lfm2  = (mt == "lfm2" || mt == "lfm2_moe");
            bool is_q35   = (mt == "qwen3_5" || mt == "qwen3_5_text" || mt == "qwen3_5_moe" || mt == "qwen3_5_moe_text");
            bool is_dsv2  = (mt == "deepseek_v2" || mt == "deepseek_v3");
            if (e->info.num_experts == 0 && cfg->has("n_routed_experts")) {
                e->info.num_experts = static_cast<uint32_t>(cfg->get_i64("n_routed_experts", 0));
            }
            // DeepSeek V3 always limits its choice to the best groups, V2 only when the config asks for it.
            if (mt == "deepseek_v3" || (mt == "deepseek_v2" && cfg->get_str("topk_method", "greedy") == "group_limited_greedy")) {
                const bool v3 = mt == "deepseek_v3";
                const int64_t groups = cfg->get_i64("n_group", v3 ? 8 : 1), keep = cfg->get_i64("topk_group", v3 ? 4 : 1);
                const int64_t experts = e->info.num_experts;
                if (experts > 0 && groups > 1 && keep < groups) {
                    if (groups > 32 || keep < 1 || experts > 512 || experts % groups || keep * (experts / groups) < e->info.top_k) {
                        fprintf(stderr, "Spark cannot pick %u of %lld experts from %lld of %lld groups\n",
                                e->info.top_k, (long long)experts, (long long)keep, (long long)groups);
                        return BE_ERR_UNAVAILABLE;
                    }
                    e->moe_groups = { static_cast<uint32_t>(groups), static_cast<uint32_t>(keep), v3 ? 1u : 0u };
                    config_hash ^= 64u; // Older snapshots picked experts from every group.
                }
            }
            const uint32_t num_dense_layers = static_cast<uint32_t>(
                cfg->get_i64("num_dense_layers", cfg->get_i64("first_k_dense_replace", 0)));
            const uint32_t n_shared_experts = static_cast<uint32_t>(cfg->get_i64("n_shared_experts", 0));
            e->routed_scaling_factor = static_cast<float>(cfg->get_f64("routed_scaling_factor", 1.0));
            const std::string scoring_func = cfg->get_str("scoring_func", "softmax");
            const bool use_expert_bias = cfg->get_bool("use_expert_bias", false) || (scoring_func == "sigmoid");
            if (is_dsv2 || cfg->has("kv_lora_rank")) {
                e->mla_q_lora   = static_cast<uint32_t>(cfg->get_i64("q_lora_rank", 0));
                e->mla_kv_lora  = static_cast<uint32_t>(cfg->get_i64("kv_lora_rank", 512));
                e->mla_nope_dim = static_cast<uint32_t>(cfg->get_i64("qk_nope_head_dim", 128));
                e->mla_pe_dim   = static_cast<uint32_t>(cfg->get_i64("qk_rope_head_dim", 64));
                e->mla_v_dim    = static_cast<uint32_t>(cfg->get_i64("v_head_dim", 128));
                e->info.head_dim = e->mla_nope_dim + e->mla_pe_dim;
                e->info.num_kv_heads = e->info.num_q_heads;
                e->rope_dim = e->mla_pe_dim;
            }
            uint32_t prism_had_blk = 512u;
            {
                std::string htxt; JVal hc;
                if (read_file_text(mpath + "/hadamard.json", htxt) && parse_json(htxt, hc)) {
                    uint32_t hb = static_cast<uint32_t>(hc.get_i64("prism.hadamard.block_size", hc.get_i64("block_size", 512)));
                    if (hb >= 64u && hb <= 1024u) prism_had_blk = hb;
                }
            }
            if (is_muse)  {
                e->embed_rmsnorm = true; e->has_sandwich_norm = true; e->has_attn_gate = true; e->has_qk_norm = true;
                e->rmsnorm_unit_offset = true;
                std::string jtxt; JVal jc;
                if (read_file_text(mpath + "/jang_config.json", jtxt) && parse_json(jtxt, jc)) {
                    if (const JVal* rt = jc.get("runtime")) {
                        std::string nc = rt->get_str("norm_convention");
                        if (nc.find("zero_centered") != std::string::npos) {
                            e->rmsnorm_unit_offset = true;
                        } else if (nc.find("shifted") != std::string::npos || nc.find("standard") != std::string::npos) {
                            e->rmsnorm_unit_offset = false;
                        }
                    }
                }
            }
            if (is_gemma) { e->embed_scale = sqrtf((float)e->info.hidden_size); e->rmsnorm_unit_offset = true; e->has_sandwich_norm = true; e->mlp_act = 1; }
            if (is_q35)   { e->rmsnorm_unit_offset = true; }
            if (cfg->has("partial_rotary_factor")) {
                e->rope_dim = static_cast<uint32_t>(llround(cfg->get_f64("partial_rotary_factor", 1.0) * e->info.head_dim));
            }
            if (is_gemma && cfg->has("query_pre_attn_scalar")) {
                double qpas = cfg->get_f64("query_pre_attn_scalar", e->info.head_dim);
                e->attn_scale_mult = sqrtf(static_cast<float>(e->info.head_dim) / static_cast<float>(qpas));
            }

            float base_theta = static_cast<float>(cfg->get_f64("rope_theta", is_gemma3 ? 1000000.0 : 10000.0));
            const JVal* rs_obj = cfg->get("rope_scaling");
            if (!rs_obj || rs_obj->kind != JVal::JObj) rs_obj = cfg->get("rope_parameters");
            if (const JVal* rp = cfg->get("rope_parameters")) {
                if (rp->has("rope_theta")) base_theta = static_cast<float>(rp->get_f64("rope_theta", base_theta));
                if (rp->has("partial_rotary_factor") && e->rope_dim == 0) {
                    e->rope_dim = static_cast<uint32_t>(llround(rp->get_f64("partial_rotary_factor", 1.0) * e->info.head_dim));
                }
            }
            if (mt == "glm4") {
                e->has_sandwich_norm = true;
                if (!e->rope_dim) e->rope_dim = e->info.head_dim / 2u;
                config_hash ^= 128u; // Older snapshots used different norms and rotary pairs.
            }
            const uint32_t eff_rdim = e->rope_dim ? e->rope_dim : e->info.head_dim;
            const uint32_t half_r = eff_rdim >> 1u;
            float base_rope_scale = 1.0f;
            float base_rope_mscale = 1.0f;
            bool base_rope_dyn_ntk = false;
            float base_rope_dyn_factor = 1.0f;
            uint32_t base_rope_orig_max_pos = 0u;
            std::vector<float> custom_inv_freq;
            if (rs_obj && rs_obj->kind == JVal::JObj) {
                auto rope_type = [](const JVal& obj) { return obj.get_str("rope_type", obj.get_str("type", "")); };
                const JVal* active_rs = rs_obj;
                std::string rtype = rope_type(*rs_obj);
                if (rtype.empty()) {
                    // rope_parameters may be keyed by attention type.
                    for (const auto& entry : rs_obj->obj) {
                        std::string type = rope_type(entry.second);
                        if (type == "dynamic" || type == "dynamic_ntk") {
                            rtype = type;
                            active_rs = &entry.second;
                            break;
                        }
                    }
                }
                if (rtype == "linear") {
                    base_rope_scale = static_cast<float>(active_rs->get_f64("factor", 1.0));
                } else if (rtype == "dynamic" || rtype == "dynamic_ntk") {
                    const double factor = active_rs->get_f64("factor", rs_obj->get_f64("factor", 1.0));
                    int64_t orig_pos = 4096;
                    if (active_rs->has_value("original_max_position_embeddings")) {
                        orig_pos = active_rs->get_i64("original_max_position_embeddings", 4096);
                    } else if (rs_obj->has_value("original_max_position_embeddings")) {
                        orig_pos = rs_obj->get_i64("original_max_position_embeddings", 4096);
                    } else if (cfg->has_value("original_max_position_embeddings")) {
                        orig_pos = cfg->get_i64("original_max_position_embeddings", 4096);
                    } else if (cfg->has_value("max_position_embeddings")) {
                        orig_pos = cfg->get_i64("max_position_embeddings", 4096);
                    } else {
                        fprintf(stderr, "Spark: dynamic RoPE scaling missing original_max_position_embeddings; defaulting base context to 4096.\n");
                    }
                    if (std::isfinite(factor) && factor > 1.0 && orig_pos > 0 && orig_pos <= UINT32_MAX) {
                        base_rope_dyn_ntk      = true;
                        base_rope_dyn_factor   = static_cast<float>(factor);
                        base_rope_orig_max_pos = static_cast<uint32_t>(orig_pos);
                        if (e->opts.max_seq_len > base_rope_orig_max_pos) {
                            e->can_graph_decode = false;
                        }
                    }
                    config_hash ^= 0x44594E4E544BULL;
                } else if (rtype == "llama3") {
                    double factor = rs_obj->get_f64("factor", 8.0);
                    double low_f  = rs_obj->get_f64("low_freq_factor", 1.0);
                    double high_f = rs_obj->get_f64("high_freq_factor", 4.0);
                    double orig   = rs_obj->get_f64("original_max_position_embeddings", 8192.0);
                    double low_wl = orig / low_f, high_wl = orig / high_f;
                    custom_inv_freq.resize(half_r);
                    for (uint32_t p = 0; p < half_r; ++p) {
                        double inv = std::pow(static_cast<double>(base_theta), -static_cast<double>(2u * p) / static_cast<double>(eff_rdim));
                        double wl = 2.0 * 3.14159265358979323846 / inv;
                        if (wl > low_wl) inv /= factor;
                        else if (wl >= high_wl && high_f != low_f) {
                            double smooth = (orig / wl - low_f) / (high_f - low_f);
                            inv = (1.0 - smooth) * (inv / factor) + smooth * inv;
                        }
                        custom_inv_freq[p] = static_cast<float>(inv);
                    }
                } else if (rtype == "longrope" || rtype == "su") {
                    double orig = rs_obj->has("original_max_position_embeddings")
                        ? rs_obj->get_f64("original_max_position_embeddings", 4096.0)
                        : cfg->get_f64("original_max_position_embeddings", 4096.0);
                    double maxp = cfg->get_f64("max_position_embeddings", orig);
                    double factor = rs_obj->has("factor") ? rs_obj->get_f64("factor", maxp / orig) : (maxp / orig);
                    if (rs_obj->has("attention_factor")) {
                        base_rope_mscale = static_cast<float>(rs_obj->get_f64("attention_factor", 1.0));
                    } else if (factor > 1.0 && orig > 1.0) {
                        base_rope_mscale = static_cast<float>(std::sqrt(1.0 + std::log(factor) / std::log(orig)));
                    }
                    const JVal* farr = (e->opts.max_seq_len > static_cast<uint32_t>(orig) && rs_obj->get("long_factor"))
                        ? rs_obj->get("long_factor") : rs_obj->get("short_factor");
                    if (farr && farr->kind == JVal::JArr && farr->arr.size() == half_r) {
                        custom_inv_freq.resize(half_r);
                        for (uint32_t p = 0; p < half_r; ++p) {
                            double inv = std::pow(static_cast<double>(base_theta), -static_cast<double>(2u * p) / static_cast<double>(eff_rdim));
                            custom_inv_freq[p] = static_cast<float>(inv / farr->arr[p].num);
                        }
                    }
                } else if (rtype == "yarn" || rtype == "deepseek_yarn") {
                    double factor = rs_obj->get_f64("factor", 40.0);
                    double orig   = rs_obj->get_f64("original_max_position_embeddings", 4096.0);
                    double bfast  = rs_obj->get_f64("beta_fast", 32.0);
                    double bslow  = rs_obj->get_f64("beta_slow", 1.0);
                    double msc    = rs_obj->get_f64("mscale", 1.0);
                    double msc_all = rs_obj->get_f64("mscale_all_dim", 0.0);
                    auto yarn_m = [](double s, double m) -> double {
                        return (s <= 1.0 || m == 0.0) ? 1.0 : (0.1 * m * std::log(s) + 1.0);
                    };
                    base_rope_mscale = static_cast<float>(yarn_m(factor, msc) / yarn_m(factor, msc_all));
                    if (msc_all > 0.0 && factor > 1.0) {
                        double sa = yarn_m(factor, msc_all);
                        e->direct_attn_scale = static_cast<float>((1.0 / std::sqrt(static_cast<double>(e->info.head_dim))) * sa * sa);
                    }
                    auto corr_dim = [&](double nrot) -> double {
                        return static_cast<double>(eff_rdim) * std::log(orig / (nrot * 2.0 * 3.14159265358979323846)) / (2.0 * std::log(static_cast<double>(base_theta)));
                    };
                    double low = std::max(std::floor(corr_dim(bfast)), 0.0);
                    double high = std::min(std::ceil(corr_dim(bslow)), static_cast<double>(eff_rdim - 1u));
                    if (high <= low) high = low + 0.001;
                    custom_inv_freq.resize(half_r);
                    for (uint32_t p = 0; p < half_r; ++p) {
                        double inv_extra = std::pow(static_cast<double>(base_theta), -static_cast<double>(2u * p) / static_cast<double>(eff_rdim));
                        double ramp = std::min(1.0, std::max(0.0, (static_cast<double>(p) - low) / (high - low)));
                        custom_inv_freq[p] = static_cast<float>(inv_extra * (1.0 - ramp) + (inv_extra / factor) * ramp);
                    }
                }
            }
            float local_theta = static_cast<float>(cfg->get_f64("rope_local_base_freq", 10000.0));
            const int64_t swa_win = cfg->get_i64("sliding_window", is_gemma3 ? 4096 : 0);

            /* Prefix detection (`language_model.model.` vs `model.language_model.` vs `model.`) */
            if (!has_any_matrix(ts, "language_model.model.embed_tokens") && !has_any_matrix(ts, "model.language_model.embed_tokens") &&
                !has_any_matrix(ts, "model.embed_tokens")) ts.find_left_out_files("");
            if (!e->tie_embeddings && !has_any_matrix(ts, "lm_head") && !has_any_matrix(ts, "language_model.lm_head") &&
                !has_any_matrix(ts, "model.language_model.lm_head")) {
                for (const char* head : { "lm_head.", "language_model.lm_head.", "model.language_model.lm_head." }) ts.find_unindexed(head);
            }
            std::string mpref = "model.";
            std::string hpref = "";
            if (has_any_matrix(ts, "language_model.model.embed_tokens")) {
                mpref = "language_model.model.";
                hpref = has_any_matrix(ts, "language_model.lm_head") ? "language_model." : "";
            } else if (has_any_matrix(ts, "model.language_model.embed_tokens")) {
                mpref = "model.language_model.";
                hpref = has_any_matrix(ts, "lm_head") ? "" : "model.language_model.";
            }

            ts.find_left_out_files(mpref);
            if (e->opts.load_vision) {
                ts.find_left_out_files("model.vision_tower.");
                ts.find_left_out_files("visual.");
                ts.find_left_out_files("model.visual.");
            }

            /* Honor actual checkpoint FFN width (guarded against bitsandbytes [N*K/2, 1] flattened weights!) */
            for (const char* probe_ff : { "layers.0.feed_forward.w1.weight", "layers.0.feed_forward.gate_proj.weight", "layers.0.mlp.gate_proj.weight" }) {
                if (const TensorEntry* fte = ts.get(mpref + probe_ff)) {
                    if (fte->shape.size() == 2 && fte->shape[0] > 0 && fte->shape[1] > 1 &&
                        !ts.has(mpref + std::string(probe_ff) + ".absmax")) {
                        e->info.intermediate_size = static_cast<uint32_t>(fte->shape[0]);
                        break;
                    }
                }
            }

            const uint32_t st_kv_ws   = std::min(e->opts.tp_world_size, e->info.num_kv_heads);
            e->q_heads_loc = e->info.num_q_heads / e->opts.tp_world_size;
            e->kv_heads_loc = e->info.num_kv_heads / st_kv_ws;
            e->inter_loc = e->info.intermediate_size / e->opts.tp_world_size;

            load_matrix(ts, mpref + "embed_tokens", e->info.vocab_size, e->info.hidden_size, 0, 0, 1, 0, e->embed_tokens, tot_bytes, false);
            if (!ts.has(mpref + "norm.weight") && !ts.has(mpref + "embedding_norm.weight")) ts.find_unindexed(mpref + "norm.weight");
            if (!load_vec_f32(ts, mpref + "norm.weight", &e->d_final_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size)) {
                load_vec_f32(ts, mpref + "embedding_norm.weight", &e->d_final_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size);
            }
            ts.require(e->embed_tokens.kind != MAT_NONE, "embed_tokens.");
            ts.require(e->d_final_norm != nullptr, mpref + "norm.weight");
            ts.require(e->d_final_norm != nullptr, mpref + "embedding_norm.weight");
            // Without an index nothing names what is missing.
            if (e->embed_tokens.kind == MAT_NONE) throw TensorLoadError{mpref + "embed_tokens.weight"};
            if (!e->d_final_norm) throw TensorLoadError{mpref + "norm.weight"};
            // The setting can stand outside text_config, and Gemma shares the embeddings without naming it.
            const bool has_tie_cfg = cfg->has_value("tie_word_embeddings") || root_cfg.has_value("tie_word_embeddings");
            const bool tied = cfg->get_bool("tie_word_embeddings", root_cfg.get_bool("tie_word_embeddings", is_gemma));
            ts.require(tied || has_any_matrix(ts, hpref + "lm_head"), "lm_head.");
            if (has_tie_cfg && !tied && !has_any_matrix(ts, hpref + "lm_head")) {
                throw TensorLoadError{hpref + "lm_head.weight"};
            }
            if (!tied && has_any_matrix(ts, hpref + "lm_head")) {
                const bool shard_lm = (e->opts.tp_world_size > 1u) &&
                    ((e->info.vocab_size % (16u * e->opts.tp_world_size)) == 0u) &&
                    !ts.has(hpref + "lm_head.trellis");
                e->lm_head_sharded_b16 = shard_lm;
                if (!load_matrix(ts, hpref + "lm_head", e->info.vocab_size, e->info.hidden_size,
                                 shard_lm ? 3u : 0u, shard_lm ? e->opts.tp_rank : 0u, shard_lm ? e->opts.tp_world_size : 1u,
                                 0, e->lm_head, tot_bytes, false)) {
                    throw TensorLoadError{hpref + "lm_head.weight"};
                }
                e->tie_embeddings = false;
            } else {
                e->tie_embeddings = true;
            }
            /* MLX-converted Qwen3.5 / Bonsai exports pre-shift RMSNorm weights to 1.0-centered (mean > 0.85),
             * whereas raw HuggingFace Qwen3.5 exports store 0.0-centered weights (mean <= 0.85). */
            if (is_q35 && ts.has(mpref + "layers.0.input_layernorm.weight")) {
                std::vector<uint8_t> rn;
                const TensorEntry* ne = ts.get(mpref + "layers.0.input_layernorm.weight");
                if (ne && ts.read_tensor_host(mpref + "layers.0.input_layernorm.weight", rn) && !ne->shape.empty()) {
                    size_t cnt = static_cast<size_t>(ne->shape[0]);
                    double s = 0.0;
                    for (size_t i = 0; i < cnt; ++i) s += static_cast<double>(host_elem_to_f32(rn.data(), ne->dtype, i));
                    e->rmsnorm_unit_offset = ((s / static_cast<double>(cnt)) <= 0.85);
                }
            }

            // SmolLM3 stores one enable bit per layer. Zero means no rotation.
            const JVal* rope_mask = mt == "smollm3" ? cfg->get("no_rope_layers") : nullptr;
            const int64_t nope_interval = mt == "smollm3" && (!rope_mask || rope_mask->kind == JVal::JNull)
                ? cfg->get_i64("no_rope_layer_interval", 0) : 0;
            if (rope_mask || nope_interval > 0) config_hash ^= 16u; // Exclude old all-rotary snapshots.
            const JVal* lt_arr = cfg->get("layer_types");
            const int64_t gemma2_window = mt == "gemma2" && (!lt_arr || lt_arr->kind == JVal::JNull)
                                        ? cfg->get_i64("sliding_window", 0) : 0;
            // Older Gemma 3 configs give the period of global attention instead of a layer list, or nothing.
            const int64_t gemma3_period = is_gemma3 && (!lt_arr || lt_arr->kind == JVal::JNull) &&
                swa_win > 0 && swa_win <= UINT32_MAX ? cfg->get_i64("sliding_window_pattern", 6) : 0;
            // Older snapshots used other windows, default values or rotations.
            if (is_gemma) config_hash ^= 8u;
            const JVal* lth_arr = cfg->get("layer_rope_theta");
            const uint32_t moe_inter = static_cast<uint32_t>(cfg->get_i64("moe_intermediate_size", e->info.intermediate_size));
            // Older Phi-3 snapshots used global attention throughout.
            if (mt == "phi3" && (!lt_arr || lt_arr->kind == JVal::JNull) && swa_win > 0 && swa_win <= UINT32_MAX) config_hash ^= 16u;

            e->layers.resize(e->info.num_layers);
            for (uint32_t li = 0; li < e->info.num_layers; ++li) {
                CausalLayer& L = e->layers[li];
                std::string lp = mpref + "layers." + std::to_string(li);
                std::string ltype = (lt_arr && li < lt_arr->arr.size()) ? lt_arr->arr[li].str : "full_attention";
                L.rope_theta = base_theta;
                L.rope_scale = base_rope_scale;
                L.rope_mscale = base_rope_mscale;
                L.rope_is_dynamic_ntk = base_rope_dyn_ntk;
                L.rope_dyn_factor = base_rope_dyn_factor;
                L.rope_orig_max_pos = base_rope_orig_max_pos;
                if (lth_arr && li < lth_arr->arr.size()) L.rope_theta = static_cast<float>(lth_arr->arr[li].num);
                if (ltype == "sliding_attention" || (gemma3_period > 1 && (li + 1) % gemma3_period != 0)) {
                    L.is_sliding = true; L.window = swa_win;
                    if (is_gemma3) {
                        L.rope_theta = local_theta;
                        L.rope_scale = 1.0f;
                        L.rope_is_dynamic_ntk = false;
                    } // Only global layers are stretched.
                } else if (ltype == "conv" || has_any_matrix(ts, lp + ".conv.in_proj")) {
                    L.kind = LAYER_SHORTCONV;
                } else if (ltype == "linear_attention" || has_any_matrix(ts, lp + ".linear_attn.in_proj_qkv")) {
                    L.kind = LAYER_GDN;
                } else if (e->mla_kv_lora > 0u && has_any_matrix(ts, lp + ".self_attn.kv_a_proj_with_mqa")) {
                    L.kind = LAYER_MLA;
                }
                const JVal* bit = rope_mask && li < rope_mask->arr.size() ? &rope_mask->arr[li] : nullptr;
                if ((bit && ((bit->kind == JVal::JNum && bit->num == 0) || (bit->kind == JVal::JBool && !bit->b))) ||
                    (nope_interval > 0 && (li + 1) % nope_interval == 0)) {
                    L.rope_theta = 0.0f; // Both the base and the optional table must be absent.
                    L.rope_is_dynamic_ntk = false;
                } else if ((L.kind == LAYER_ATTN || L.kind == LAYER_MLA) && !custom_inv_freq.empty() && !(is_gemma && L.is_sliding)) {
                    upload_inv_freq(L, custom_inv_freq);
                }

                if ((L.kind == LAYER_ATTN || L.kind == LAYER_MLA) && !valid_heads()) {
                    return BE_ERR_INVALID_ARG;
                }
                // Gemma 2 alternates from layer zero without changing rotary frequencies.
                if (gemma2_window > 0 && gemma2_window <= UINT32_MAX && li % 2u == 0 && L.kind == LAYER_ATTN) {
                    L.is_sliding = true;
                    L.window = static_cast<uint32_t>(gemma2_window);
                }

                if ((mt == "mistral" || mt == "mixtral" || mt == "phi3") && (!lt_arr || lt_arr->kind == JVal::JNull) &&
                    L.kind == LAYER_ATTN && swa_win > 0 && swa_win <= UINT32_MAX) {
                    L.is_sliding = true;
                    L.window = static_cast<uint32_t>(swa_win);
                }

                /* Norms */
                if (!ts.has(lp + ".operator_norm.weight") && !ts.has(lp + ".input_layernorm.weight")) ts.find_unindexed(lp + ".input_layernorm.weight");
                if (!ts.has(lp + ".ffn_norm.weight") && !ts.has(lp + ".post_attention_layernorm.weight")) ts.find_unindexed(lp + ".post_attention_layernorm.weight");
                if (!load_vec_f32(ts, lp + ".input_layernorm.weight", &L.d_in_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size)) {
                    load_vec_f32(ts, lp + ".operator_norm.weight", &L.d_in_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size);
                }
                if (!load_vec_f32(ts, lp + ".post_attention_layernorm.weight", &L.d_post_attn_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size)) {
                    load_vec_f32(ts, lp + ".ffn_norm.weight", &L.d_post_attn_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size);
                }
                load_vec_f32(ts, lp + ".pre_feedforward_layernorm.weight",  &L.d_pre_ff_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size);
                load_vec_f32(ts, lp + ".post_feedforward_layernorm.weight", &L.d_post_ff_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size);
                const bool no_in_norm = (mt == "olmo" || mt == "olmo2" || mt == "olmo3");
                const bool no_post_attn_norm = (mt == "olmo" || mt == "cohere" || mt == "cohere2" ||
                                                mt == "gpt_neox" || mt == "falcon" || mt == "phi");
                if (!no_in_norm && !L.d_in_norm) {
                    const std::string want = is_lfm2 ? (lp + ".operator_norm.weight") : (lp + ".input_layernorm.weight");
                    fprintf(stderr, "Spark: missing required layer norm %s\n", want.c_str());
                    throw TensorLoadError{want};
                }
                if (!no_post_attn_norm && !L.d_post_attn_norm) {
                    const std::string want = is_lfm2 ? (lp + ".ffn_norm.weight") : (lp + ".post_attention_layernorm.weight");
                    fprintf(stderr, "Spark: missing required layer norm %s\n", want.c_str());
                    throw TensorLoadError{want};
                }
                if (mt == "glm4") {
                    // post_attention_layernorm is the MLP input norm in this layout.
                    std::swap(L.d_pre_ff_norm, L.d_post_attn_norm);
                    const std::string attn_out = lp + ".post_self_attn_layernorm.weight", mlp_out = lp + ".post_mlp_layernorm.weight";
                    if (!load_vec_f32(ts, attn_out, &L.d_post_attn_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size)) throw TensorLoadError{attn_out};
                    if (!load_vec_f32(ts, mlp_out, &L.d_post_ff_norm, nullptr, &tot_bytes, 0, 0, e->info.hidden_size)) throw TensorLoadError{mlp_out};
                }

                uint32_t H = e->info.hidden_size, HD = e->info.head_dim;
                const uint32_t rec_slots = std::min<uint32_t>(std::max<uint32_t>(e->opts.max_batch_size, 1u), be_engine::kMaxSparkBatchSlots);
                if (L.kind == LAYER_SHORTCONV) {
                    L.sc_k = static_cast<uint32_t>(cfg->get_i64("conv_L_cache", 3));
                    L.sc_state_slots = rec_slots;
                    L.o_needs_allreduce = false;
                    load_matrix(ts, lp + ".conv.in_proj", 3u * H, H, 0, 0, 1, e->opts.weight_mode, L.sc_in_proj, tot_bytes);
                    load_matrix(ts, lp + ".conv.out_proj", H, H, 0, 0, 1, e->opts.weight_mode, L.sc_out_proj, tot_bytes);
                    load_vec_f32(ts, lp + ".conv.conv.weight", &L.d_sc_conv_w, nullptr, &tot_bytes);
                    const size_t sc_bytes = static_cast<size_t>(rec_slots) * H * (L.sc_k - 1u) * 4;
                    if (sc_bytes && (cudaMalloc(&L.d_sc_state, sc_bytes) != cudaSuccess || !L.d_sc_state)) {
                        L.d_sc_state = nullptr;
                        throw OutOfMemory{"model.conv_state"};
                    }
                    cudaMemset(L.d_sc_state, 0, sc_bytes);
                } else if (L.kind == LAYER_GDN) {
                    L.o_needs_allreduce = false;
                    L.gdn_state_slots = rec_slots;
                    L.gdn_hk = static_cast<uint32_t>(cfg->get_i64("linear_num_key_heads", 16));
                    L.gdn_hv = static_cast<uint32_t>(cfg->get_i64("linear_num_value_heads", 16));
                    L.gdn_dk = static_cast<uint32_t>(cfg->get_i64("linear_key_head_dim", 128));
                    L.gdn_dv = static_cast<uint32_t>(cfg->get_i64("linear_value_head_dim", 128));
                    L.gdn_conv_k = static_cast<uint32_t>(cfg->get_i64("linear_conv_kernel_dim", 4));
                    uint32_t conv_dim = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
                    uint32_t v_dim = L.gdn_hv * L.gdn_dv;
                    std::string gp = lp + ".linear_attn";
                    load_matrix(ts, gp + ".in_proj_qkv", conv_dim, H, 0, 0, 1, e->opts.weight_mode, L.gdn_qkv, tot_bytes);
                    load_matrix(ts, gp + ".in_proj_z",   v_dim,    H, 0, 0, 1, e->opts.weight_mode, L.gdn_z, tot_bytes);
                    load_matrix(ts, gp + ".in_proj_a",   L.gdn_hv, H, 0, 0, 1, e->opts.weight_mode, L.gdn_a, tot_bytes);
                    load_matrix(ts, gp + ".in_proj_b",   L.gdn_hv, H, 0, 0, 1, e->opts.weight_mode, L.gdn_b, tot_bytes);
                    load_matrix(ts, gp + ".out_proj",    H,    v_dim, 0, 0, 1, e->opts.weight_mode, L.gdn_out, tot_bytes);
                    load_vec_f32(ts, gp + ".conv1d.weight", &L.d_gdn_conv_w, nullptr, &tot_bytes);
                    load_vec_f32(ts, gp + ".A_log",         &L.d_gdn_a_log, nullptr, &tot_bytes);
                    load_vec_f32(ts, gp + ".dt_bias",       &L.d_gdn_dt_bias, nullptr, &tot_bytes);
                    load_vec_f32(ts, gp + ".norm.weight",   &L.d_gdn_norm_w, nullptr, &tot_bytes);
                    const size_t gc_bytes = static_cast<size_t>(rec_slots) * conv_dim * (L.gdn_conv_k - 1u) * 4;
                    const size_t gs_bytes = static_cast<size_t>(rec_slots) * L.gdn_hv * L.gdn_dk * L.gdn_dv * 4;
                    if ((gc_bytes && (cudaMalloc(&L.d_gdn_conv_st, gc_bytes) != cudaSuccess || !L.d_gdn_conv_st)) ||
                        (gs_bytes && (cudaMalloc(&L.d_gdn_ssm_st, gs_bytes) != cudaSuccess || !L.d_gdn_ssm_st))) {
                        throw OutOfMemory{"model.gdn_state"};
                    }
                    cudaMemset(L.d_gdn_conv_st, 0, gc_bytes);
                    cudaMemset(L.d_gdn_ssm_st, 0, gs_bytes);
                } else if (L.kind == LAYER_MLA) {
                    std::string ap = lp + ".self_attn";
                    uint32_t q_dim = e->info.num_q_heads * HD;
                    if (e->mla_q_lora > 0u && has_any_matrix(ts, ap + ".q_a_proj")) {
                        load_matrix(ts, ap + ".q_a_proj", e->mla_q_lora, H, 0, 0, 1, e->opts.weight_mode, L.q_a_proj, tot_bytes);
                        load_vec_f32(ts, ap + ".q_a_layernorm.weight", &L.d_q_a_norm, nullptr, &tot_bytes);
                        load_shard(ap + ".q_b_proj", q_dim, e->mla_q_lora, Rows, L.q_b_proj);
                    } else {
                        load_shard(ap + ".q_proj", q_dim, H, Rows, L.q_proj);
                    }
                    load_matrix(ts, ap + ".kv_a_proj_with_mqa", e->mla_kv_lora + e->mla_pe_dim, H, 0, 0, 1, e->opts.weight_mode, L.kv_a_proj, tot_bytes);
                    load_vec_f32(ts, ap + ".kv_a_layernorm.weight", &L.d_kv_a_norm, nullptr, &tot_bytes);
                    load_shard(ap + ".kv_b_proj", e->info.num_q_heads * (e->mla_nope_dim + e->mla_v_dim), e->mla_kv_lora, Rows, L.kv_b_proj);
                    load_shard(ap + ".o_proj", H, e->info.num_q_heads * e->mla_v_dim, Columns, L.o_proj);
                } else {
                    std::string ap = lp + ".self_attn";
                    uint32_t qn_len = 0, kn_len = 0;
                    load_vec_f32(ts, ap + ".q_norm.weight", &L.d_q_norm, &qn_len, &tot_bytes);
                    load_vec_f32(ts, ap + ".k_norm.weight", &L.d_k_norm, &kn_len, &tot_bytes);
                    if (!L.d_q_norm) load_vec_f32(ts, ap + ".q_layernorm.weight", &L.d_q_norm, &qn_len, &tot_bytes);
                    if (!L.d_k_norm) load_vec_f32(ts, ap + ".k_layernorm.weight", &L.d_k_norm, &kn_len, &tot_bytes);
                    const bool full_qk = e->post_norm_only && qn_len == e->info.num_q_heads * HD &&
                                         kn_len == e->info.num_kv_heads * HD;
                    L.qk_norm_full_row = full_qk || (qn_len > HD && qn_len == e->info.num_q_heads * HD);
                    if (ws > 1 && L.qk_norm_full_row && !full_qk) {
                        fprintf(stderr, "Spark TP%u cannot split %s full-row Q/K normalization across heads\n",
                                ws, ap.c_str());
                        return BE_ERR_UNAVAILABLE;
                    }
                    uint32_t q_out_full = e->info.num_q_heads * HD;
                    uint32_t kv_out_full = e->info.num_kv_heads * HD;
                    if (has_any_matrix(ts, ap + ".qkv_proj")) {
                        /* Fused Phi-3 / Phi-4-mini self_attn.qkv_proj [q_dim + 2*kv_dim, H] */
                        load_shard(ap + ".qkv_proj", q_out_full,  H, Rows, L.q_proj, true, 0u);
                        load_shard(ap + ".qkv_proj", kv_out_full, H, KvHeads, L.k_proj, true, q_out_full);
                        load_shard(ap + ".qkv_proj", kv_out_full, H, KvHeads, L.v_proj, true, q_out_full + kv_out_full);
                    } else {
                        if (const TensorEntry* qte = ts.get(ap + ".q_proj.weight")) {
                            if (!qte->shape.empty() && qte->shape[0] == static_cast<uint64_t>(q_out_full) * 2ULL) {
                                L.fused_q_gate = true;
                                q_out_full *= 2u;
                            }
                        } else if (const TensorEntry* qqte = ts.get(ap + ".q_proj.scales")) {
                            if (!qqte->shape.empty() && qqte->shape.back() == static_cast<uint64_t>(q_out_full) * 2ULL && ts.has(ap + ".q_proj.qweight")) {
                                L.fused_q_gate = true;
                                q_out_full *= 2u;
                            }
                        }
                        GgufPairedRows q_pairs = {}, k_pairs = {};
                        if (mt == "glm4") {
                            // GLM-4-0414 rotates adjacent channels. Reorder plain Q and K rows so the
                            // fused kernels can pair halves. Packed rows stay in place and use the slower path.
                            auto plain = [&](const char* name) {
                                const TensorEntry* t = ts.get(ap + name);
                                return t && (t->dtype == "BF16" || t->dtype == "F16" || t->dtype == "F32");
                            };
                            L.interleaved_rope = !plain(".q_proj.weight") || !plain(".k_proj.weight");
                            if (!L.interleaved_rope) {
                                q_pairs = {e->info.num_q_heads, true, e->rope_dim};
                                k_pairs = {e->info.num_kv_heads, true, e->rope_dim};
                            }
                        }
                        load_shard(ap + ".q_proj", q_out_full,  H, Rows, L.q_proj, true, 0u, q_pairs);
                        load_shard(ap + ".k_proj", kv_out_full, H, KvHeads, L.k_proj, true, 0u, k_pairs);
                        load_shard(ap + ".v_proj", kv_out_full, H, KvHeads, L.v_proj);
                    }
                    if (e->has_attn_gate && has_any_matrix(ts, ap + ".gate_proj")) {
                        load_shard(ap + ".gate_proj", e->info.num_q_heads * HD, H, Rows, L.agate_proj);
                    }
                    std::string oname = !has_any_matrix(ts, ap + ".o_proj") && has_any_matrix(ts, ap + ".out_proj")
                                        ? (ap + ".out_proj") : (ap + ".o_proj");
                    load_shard(oname, H, e->info.num_q_heads * HD, Columns, L.o_proj);
                }

                /* MLP or Sparse MoE */
                std::string mp = (has_any_matrix(ts, lp + ".feed_forward.w1") ||
                                  has_any_matrix(ts, lp + ".feed_forward.gate_proj") ||
                                  has_any_matrix(ts, lp + ".feed_forward.gate"))
                                 ? (lp + ".feed_forward") : (lp + ".mlp");
                // Mixtral files keep the expert block under its original name. An old copy of it doesn't replace .mlp.
                if (mt == "mixtral" && !has_any_matrix(ts, mp + ".gate") && has_any_matrix(ts, lp + ".block_sparse_moe.gate")) mp = lp + ".block_sparse_moe";
                const bool layer_is_moe = (e->info.num_experts > 0) && (li >= num_dense_layers) &&
                                          has_any_matrix(ts, mp + ".gate") &&
                                          (has_any_matrix(ts, mp + ".experts.0.gate_proj") ||
                                           has_any_matrix(ts, mp + ".experts.0.w1") ||
                                           has_any_matrix(ts, mp + ".switch_mlp.gate_proj"));
                if (layer_is_moe) {
                    L.is_moe = true;
                    load_matrix(ts, mp + ".gate", e->info.num_experts, H, 0, 0, 1, 0, L.moe_router, tot_bytes, true);
                    /* Normalize quantized/F16 router -> BF16 so k_eng_moe_fused_router_topk runs in 1 launch! */
                    if (L.moe_router.kind == MAT_JANG_AFFINE) {
                        __nv_bfloat16* d_rbf = nullptr;
                        size_t tot_r = static_cast<size_t>(e->info.num_experts) * H;
                        if (cudaMalloc(&d_rbf, tot_r * 2) != cudaSuccess || !d_rbf) {
                            throw OutOfMemory{mp + ".gate"};
                        }
                        k_eng_dequant_affine_to_bf16<<<static_cast<unsigned>((tot_r + 255) / 256), 256>>>(
                            reinterpret_cast<const uint32_t*>(L.moe_router.d_w),
                            reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_s),
                            reinterpret_cast<const __nv_bfloat16*>(L.moe_router.d_b),
                            d_rbf, e->info.num_experts, H, L.moe_router.bits, L.moe_router.gs, L.moe_router.wpr);
                        cudaDeviceSynchronize();
                        float* keep_bias = L.moe_router.d_bias;
                        L.moe_router.d_bias = nullptr;
                        L.moe_router.free_gpu();
                        L.moe_router.kind = MAT_BF16; L.moe_router.N = e->info.num_experts; L.moe_router.K = H;
                        L.moe_router.d_w = d_rbf; L.moe_router.d_bias = keep_bias; L.moe_router.bytes = tot_r * 2;
                    } else if (L.moe_router.kind == MAT_F16) {
                        std::vector<uint16_t> hf16(static_cast<size_t>(e->info.num_experts) * H);
                        cudaMemcpy(hf16.data(), L.moe_router.d_w, hf16.size() * 2, cudaMemcpyDeviceToHost);
                        for (size_t i = 0; i < hf16.size(); ++i) hf16[i] = host_f32_to_bf16(host_elem_to_f32(reinterpret_cast<const uint8_t*>(hf16.data()), "F16", i));
                        cudaMemcpy(L.moe_router.d_w, hf16.data(), hf16.size() * 2, cudaMemcpyHostToDevice);
                        L.moe_router.kind = MAT_BF16;
                    }
                    if (!load_vec_f32(ts, mp + ".expert_bias", &L.d_expert_bias, nullptr, &tot_bytes)) {
                        if (!load_vec_f32(ts, mp + ".gate.expert_bias", &L.d_expert_bias, nullptr, &tot_bytes)) {
                            load_vec_f32(ts, mp + ".gate.e_score_correction_bias", &L.d_expert_bias, nullptr, &tot_bytes);
                        }
                    }
                    L.moe_use_sigmoid = use_expert_bias || (L.d_expert_bias != nullptr) || is_lfm2;

                    const std::string sh_pref = has_any_matrix(ts, mp + ".shared_experts.gate_proj")
                        ? (mp + ".shared_experts")
                        : (has_any_matrix(ts, mp + ".shared_expert.gate_proj") ? (mp + ".shared_expert") : std::string());
                    if (!sh_pref.empty()) {
                        uint32_t sh_inter = (n_shared_experts > 0u) ? (moe_inter * n_shared_experts) : moe_inter;
                        if (const TensorEntry* ste = ts.get(sh_pref + ".gate_proj.weight")) {
                            if (!ste->shape.empty() && ste->shape[0] > 0) sh_inter = static_cast<uint32_t>(ste->shape[0]);
                        }
                        L.has_shared_expert = true;
                        load_shard(sh_pref + ".gate_proj", sh_inter, H, Rows, L.shared_gate, false);
                        load_shard(sh_pref + ".up_proj",   sh_inter, H, Rows, L.shared_up, false);
                        load_shard(sh_pref + ".down_proj", H, sh_inter, Columns, L.shared_down, false);
                        const std::string sg_pref = has_any_matrix(ts, mp + ".shared_expert_gate")
                            ? (mp + ".shared_expert_gate")
                            : (has_any_matrix(ts, mp + ".shared_experts_gate") ? (mp + ".shared_experts_gate") : std::string());
                        if (!sg_pref.empty()) {
                            load_matrix(ts, sg_pref, 1u, H, 0, 0, 1, 0, L.shared_expert_gate, tot_bytes, true);
                        }
                    }

                    /* Helper to load a 3D stacked MLX/JANG switch_mlp projection [E, N, words] directly into contiguous 3D GPU arrays */
                    auto load_switch_proj_3d = [&](const std::string& spref, uint32_t exp_N, uint32_t exp_K, Split split,
                                                   uint32_t** out_q, uint16_t** out_s, uint16_t** out_b,
                                                   uint32_t& o_bits, uint32_t& o_gs, uint32_t& o_wpr) -> bool {
                        const TensorEntry* pw = ts.get(spref + ".weight");
                        const TensorEntry* ps = ts.get(spref + ".scales");
                        const TensorEntry* pb = ts.get(spref + ".biases");
                        if (!pw || pw->dtype != "U32" || pw->shape.size() != 3) throw TensorLoadError{spref + ".weight"};
                        if (!ps || ps->shape.size() != 3 || !ps->shape[2] || !exp_K) throw TensorLoadError{spref + ".scales"};
                        if (!pb) throw TensorLoadError{spref + ".biases"};
                        uint32_t E = static_cast<uint32_t>(pw->shape[0]);
                        uint32_t wpr = static_cast<uint32_t>(pw->shape[2]);
                        uint32_t gpr = static_cast<uint32_t>(ps->shape[2]);
                        o_bits = (wpr * 32u) / exp_K;
                        o_gs   = exp_K / gpr;
                        if (ws > 1u && (moe_inter % ws || E != e->info.num_experts ||
                            (split == Columns && (wpr % ws || gpr % ws)))) return false;
                        o_wpr = (split == Columns) ? (wpr / ws) : wpr;
                        std::vector<uint8_t> rw, rs, rb;
                        if (!ts.read_tensor_host(spref + ".weight", rw) ||
                            !ts.read_tensor_host(spref + ".scales", rs) ||
                            !ts.read_tensor_host(spref + ".biases", rb)) return false;
                        // Gate/up split each expert's rows. Down splits every row's packed
                        // words and matching scale/bias groups. Compact in place before upload.
                        if (ws > 1u) {
                            auto compact = [&](std::vector<uint8_t>& data, size_t stride) {
                                size_t chunks = E;
                                if (split == Columns) chunks *= exp_N;
                                else stride *= exp_N;
                                if (data.size() != chunks * stride) return false;
                                size_t local = stride / ws;
                                for (size_t i = 0; i < chunks; ++i)
                                    memmove(data.data() + i * local, data.data() + i * stride + e->opts.tp_rank * local, local);
                                data.resize(chunks * local);
                                return true;
                            };
                            if (!compact(rw, wpr * 4) || !compact(rs, gpr * (ps->dtype == "F32" ? 4 : 2)) ||
                                !compact(rb, gpr * (pb->dtype == "F32" ? 4 : 2))) return false;
                        }
                        size_t sg_cnt = static_cast<size_t>(E) * exp_N * gpr / ws;
                        std::vector<uint16_t> hs(sg_cnt), hb(sg_cnt);
                        if (ps->dtype == "BF16" && pb->dtype == "BF16") {
                            memcpy(hs.data(), rs.data(), sg_cnt * 2);
                            memcpy(hb.data(), rb.data(), sg_cnt * 2);
                        } else {
                            for (size_t i = 0; i < sg_cnt; ++i) {
                                hs[i] = host_f32_to_bf16(host_elem_to_f32(rs.data(), ps->dtype, i));
                                hb[i] = host_f32_to_bf16(host_elem_to_f32(rb.data(), pb->dtype, i));
                            }
                        }
                        if (cudaMalloc(out_q, rw.size()) != cudaSuccess || !*out_q ||
                            cudaMalloc(out_s, sg_cnt * 2) != cudaSuccess || !*out_s ||
                            cudaMalloc(out_b, sg_cnt * 2) != cudaSuccess || !*out_b) {
                            throw OutOfMemory{spref};
                        }
                        cudaMemcpy(*out_q, rw.data(), rw.size(),  cudaMemcpyHostToDevice);
                        cudaMemcpy(*out_s, hs.data(), sg_cnt * 2, cudaMemcpyHostToDevice);
                        cudaMemcpy(*out_b, hb.data(), sg_cnt * 2, cudaMemcpyHostToDevice);
                        tot_bytes += rw.size() + sg_cnt * 4;
                        return true;
                    };

                    if (ts.has(mp + ".switch_mlp.gate_proj.weight") && ts.has(mp + ".switch_mlp.gate_proj.scales")) {
                        uint32_t b_u = 0, g_u = 0, w_u = 0, b_d = 0, g_d = 0;
                        if (load_switch_proj_3d(mp + ".switch_mlp.gate_proj", moe_inter, H, Rows, &L.d_moe_gate_q, &L.d_moe_gate_s, &L.d_moe_gate_b, L.moe_bits, L.moe_gs, L.moe_gu_wpr) &&
                            load_switch_proj_3d(mp + ".switch_mlp.up_proj",   moe_inter, H, Rows, &L.d_moe_up_q,   &L.d_moe_up_s,   &L.d_moe_up_b,   b_u, g_u, w_u) &&
                            load_switch_proj_3d(mp + ".switch_mlp.down_proj", H, moe_inter, Columns, &L.d_moe_down_q, &L.d_moe_down_s, &L.d_moe_down_b, b_d, g_d, L.moe_dn_wpr)) {
                            // The expert kernels take one bit width and group size for all three projections.
                            if (b_u != L.moe_bits || b_d != L.moe_bits || g_u != L.moe_gs || g_d != L.moe_gs) {
                                fprintf(stderr, "Spark: %s.switch_mlp mixes bits/groups (gate %u/%u, up %u/%u, down %u/%u), which is not supported\n",
                                        mp.c_str(), L.moe_bits, L.moe_gs, b_u, g_u, b_d, g_d);
                                return BE_ERR_IO_FAILED;
                            }
                            L.moe_exp_kind = MAT_JANG_AFFINE;
                            L.moe_inter_loc = moe_inter / ws;
                        } else {
                            fprintf(stderr, "Spark TP%u cannot split %s.switch_mlp width %u: check packed words and groups\n",
                                    ws, mp.c_str(), moe_inter);
                            return BE_ERR_IO_FAILED;
                        }
                    } else {
                        L.exp_gate.resize(e->info.num_experts);
                        L.exp_up.resize(e->info.num_experts);
                        L.exp_down.resize(e->info.num_experts);
                        const bool use_w123 = has_any_matrix(ts, mp + ".experts.0.w1");
                        for (uint32_t ex = 0; ex < e->info.num_experts; ++ex) {
                            std::string ep = mp + ".experts." + std::to_string(ex);
                            load_shard(ep + (use_w123 ? ".w1" : ".gate_proj"), moe_inter, H, Rows, L.exp_gate[ex], false);
                            load_shard(ep + (use_w123 ? ".w3" : ".up_proj"),   moe_inter, H, Rows, L.exp_up[ex], false);
                            load_shard(ep + (use_w123 ? ".w2" : ".down_proj"), H, moe_inter, Columns, L.exp_down[ex], false);
                        }
                        bool uniform = true;
                        MatKind ek = L.exp_gate[0].kind;
                        for (uint32_t ex = 0; ex < e->info.num_experts; ++ex) {
                            // The packed kernels take one bit width and group size for
                            // all three projections. A local INT8 down row may use smaller groups.
                            for (const auto* w : {&L.exp_gate[ex], &L.exp_up[ex], &L.exp_down[ex]}) {
                                if (w->kind != ek || (ek == MAT_JANG_AFFINE &&
                                    (w->bits != L.exp_gate[0].bits || w->gs != L.exp_gate[0].gs))) uniform = false;
                            }
                        }
                        if (uniform && (ek == MAT_BF16 || ek == MAT_BF12)) {
                            std::vector<void*> hg(e->info.num_experts), hu(e->info.num_experts), hd(e->info.num_experts);
                            for (uint32_t ex = 0; ex < e->info.num_experts; ++ex) {
                                hg[ex] = L.exp_gate[ex].d_w; hu[ex] = L.exp_up[ex].d_w; hd[ex] = L.exp_down[ex].d_w;
                            }
                            L.moe_exp_kind = ek;
                            L.moe_inter_loc = L.exp_gate[0].N;
                            if (cudaMalloc(&L.d_exp_gate_w, e->info.num_experts * sizeof(void*)) != cudaSuccess || !L.d_exp_gate_w ||
                                cudaMalloc(&L.d_exp_up_w,   e->info.num_experts * sizeof(void*)) != cudaSuccess || !L.d_exp_up_w ||
                                cudaMalloc(&L.d_exp_down_w, e->info.num_experts * sizeof(void*)) != cudaSuccess || !L.d_exp_down_w) {
                                throw OutOfMemory{mp};
                            }
                            cudaMemcpy(L.d_exp_gate_w, hg.data(), e->info.num_experts * sizeof(void*), cudaMemcpyHostToDevice);
                            cudaMemcpy(L.d_exp_up_w,   hu.data(), e->info.num_experts * sizeof(void*), cudaMemcpyHostToDevice);
                            cudaMemcpy(L.d_exp_down_w, hd.data(), e->info.num_experts * sizeof(void*), cudaMemcpyHostToDevice);
                        } else if (uniform && ek == MAT_JANG_AFFINE) {
                            /* Pack per-expert Affine buffers into 1 contiguous 3D GPU array & free individual allocations! */
                            uint32_t E = e->info.num_experts;
                            uint32_t ei_loc = L.exp_gate[0].N, h_loc = L.exp_down[0].N;
                            L.moe_exp_kind = MAT_JANG_AFFINE;
                            L.moe_inter_loc = ei_loc;
                            L.moe_bits = L.exp_gate[0].bits;
                            L.moe_gs   = L.exp_gate[0].gs;
                            L.moe_gu_wpr = L.exp_gate[0].wpr;
                            L.moe_dn_wpr = L.exp_down[0].wpr;
                            size_t gu_wb = static_cast<size_t>(ei_loc) * L.moe_gu_wpr * 4;
                            size_t gu_sb = static_cast<size_t>(ei_loc) * (L.exp_gate[0].K / L.moe_gs) * 2;
                            size_t dn_wb = static_cast<size_t>(h_loc)  * L.moe_dn_wpr * 4;
                            size_t dn_sb = static_cast<size_t>(h_loc)  * (L.exp_down[0].K / L.moe_gs) * 2;
                            if (cudaMalloc(&L.d_moe_gate_q, E * gu_wb) != cudaSuccess || !L.d_moe_gate_q ||
                                cudaMalloc(&L.d_moe_gate_s, E * gu_sb) != cudaSuccess || !L.d_moe_gate_s ||
                                cudaMalloc(&L.d_moe_gate_b, E * gu_sb) != cudaSuccess || !L.d_moe_gate_b ||
                                cudaMalloc(&L.d_moe_up_q,   E * gu_wb) != cudaSuccess || !L.d_moe_up_q ||
                                cudaMalloc(&L.d_moe_up_s,   E * gu_sb) != cudaSuccess || !L.d_moe_up_s ||
                                cudaMalloc(&L.d_moe_up_b,   E * gu_sb) != cudaSuccess || !L.d_moe_up_b ||
                                cudaMalloc(&L.d_moe_down_q, E * dn_wb) != cudaSuccess || !L.d_moe_down_q ||
                                cudaMalloc(&L.d_moe_down_s, E * dn_sb) != cudaSuccess || !L.d_moe_down_s ||
                                cudaMalloc(&L.d_moe_down_b, E * dn_sb) != cudaSuccess || !L.d_moe_down_b) {
                                throw OutOfMemory{mp};
                            }
                            for (uint32_t ex = 0; ex < E; ++ex) {
                                cudaMemcpy(reinterpret_cast<uint8_t*>(L.d_moe_gate_q) + ex * gu_wb, L.exp_gate[ex].d_w, gu_wb, cudaMemcpyDeviceToDevice);
                                cudaMemcpy(reinterpret_cast<uint8_t*>(L.d_moe_gate_s) + ex * gu_sb, L.exp_gate[ex].d_s, gu_sb, cudaMemcpyDeviceToDevice);
                                cudaMemcpy(reinterpret_cast<uint8_t*>(L.d_moe_gate_b) + ex * gu_sb, L.exp_gate[ex].d_b, gu_sb, cudaMemcpyDeviceToDevice);
                                cudaMemcpy(reinterpret_cast<uint8_t*>(L.d_moe_up_q)   + ex * gu_wb, L.exp_up[ex].d_w,   gu_wb, cudaMemcpyDeviceToDevice);
                                cudaMemcpy(reinterpret_cast<uint8_t*>(L.d_moe_up_s)   + ex * gu_sb, L.exp_up[ex].d_s,   gu_sb, cudaMemcpyDeviceToDevice);
                                cudaMemcpy(reinterpret_cast<uint8_t*>(L.d_moe_up_b)   + ex * gu_sb, L.exp_up[ex].d_b,   gu_sb, cudaMemcpyDeviceToDevice);
                                cudaMemcpy(reinterpret_cast<uint8_t*>(L.d_moe_down_q) + ex * dn_wb, L.exp_down[ex].d_w, dn_wb, cudaMemcpyDeviceToDevice);
                                cudaMemcpy(reinterpret_cast<uint8_t*>(L.d_moe_down_s) + ex * dn_sb, L.exp_down[ex].d_s, dn_sb, cudaMemcpyDeviceToDevice);
                                cudaMemcpy(reinterpret_cast<uint8_t*>(L.d_moe_down_b) + ex * dn_sb, L.exp_down[ex].d_b, dn_sb, cudaMemcpyDeviceToDevice);
                                L.exp_gate[ex].free_gpu(); L.exp_up[ex].free_gpu(); L.exp_down[ex].free_gpu();
                            }
                            L.exp_gate.clear(); L.exp_up.clear(); L.exp_down.clear();
                        } else {
                            build_gpu_moe_tables(L, e->info.num_experts);
                            if (!L.gpu_moe_gguf) e->can_graph_decode = false;
                        }
                    }
                } else if (has_any_matrix(ts, mp + ".gate_up_proj")) {
                    /* Fused Phi-3 / Phi-4-mini mlp.gate_up_proj [2*I, H] */
                    load_shard(mp + ".gate_up_proj", e->info.intermediate_size, H, Rows, L.gate_proj, false, 0u);
                    load_shard(mp + ".gate_up_proj", e->info.intermediate_size, H, Rows, L.up_proj, false, e->info.intermediate_size);
                    load_shard(mp + ".down_proj",    H, e->info.intermediate_size, Columns, L.down_proj, false);
                } else {
                    std::string gn = has_any_matrix(ts, mp + ".w1") ? (mp + ".w1") : (mp + ".gate_proj");
                    std::string un = has_any_matrix(ts, mp + ".w3") ? (mp + ".w3") : (mp + ".up_proj");
                    std::string dn = has_any_matrix(ts, mp + ".w2") ? (mp + ".w2") : (mp + ".down_proj");
                    load_shard(gn, e->info.intermediate_size, H, Rows, L.gate_proj, false);
                    load_shard(un, e->info.intermediate_size, H, Rows, L.up_proj, false);
                    load_shard(dn, H, e->info.intermediate_size, Columns, L.down_proj, false);
                }
            }

            /* Propagate Prism Hadamard block size from hadamard.json across all loaded matrices */
            const uint64_t settings[] = { config_hash, prism_had_blk, e->rmsnorm_unit_offset };
            config_hash = be_ssd_fnv1a_64(settings, sizeof(settings));
            auto fix_had = [&](BeMatrix& m) { if (m.d_signs) m.had_block = prism_had_blk; };
            fix_had(e->embed_tokens); fix_had(e->lm_head);
            for (auto& L : e->layers) {
                fix_had(L.q_proj); fix_had(L.k_proj); fix_had(L.v_proj); fix_had(L.o_proj); fix_had(L.agate_proj);
                fix_had(L.q_a_proj); fix_had(L.q_b_proj); fix_had(L.kv_a_proj); fix_had(L.kv_b_proj);
                fix_had(L.gdn_qkv); fix_had(L.gdn_z); fix_had(L.gdn_a); fix_had(L.gdn_b); fix_had(L.gdn_out);
                fix_had(L.sc_in_proj); fix_had(L.sc_out_proj);
                fix_had(L.gate_proj); fix_had(L.up_proj); fix_had(L.down_proj);
                fix_had(L.shared_gate); fix_had(L.shared_up); fix_had(L.shared_down);
            }

            /* Summarize quant format from layers */
            if (!e->layers.empty()) {
                const CausalLayer& L0 = e->layers.back();
                MatKind k = L0.is_moe ? L0.moe_exp_kind : L0.gate_proj.kind;
                uint32_t b0 = L0.is_moe ? L0.moe_bits : L0.gate_proj.bits;
                uint32_t g0 = L0.is_moe ? L0.moe_gs   : L0.gate_proj.gs;
                if (k == MAT_JANGH2) snprintf(e->info.quant_summary, 64, "JANGH (H32 %u-bit)", b0);
                else if (k == MAT_JANGT) snprintf(e->info.quant_summary, 64, "JANGT (H128 %.1f-bit)", 0.5 * b0);
                else if (k == MAT_MXFP8) snprintf(e->info.quant_summary, 64, "MXFP8 (E4M3 UE8M0 g32)");
                else if (k == MAT_JANG_AFFINE) snprintf(e->info.quant_summary, 64, "%sAffine (%ub g%u)", L0.gate_proj.d_signs ? "PrismHadamard-" : "", b0, g0);
                else if (k == MAT_FP4_MICRO) snprintf(e->info.quant_summary, 64, "%s (E2M1 g%u)", b0 ? "NVFP4" : "MXFP4", g0);
                else if (k == MAT_NF4) snprintf(e->info.quant_summary, 64, "NF4 (bnb g%u)", g0);
                else if (k == MAT_BLOCK_FP8) snprintf(e->info.quant_summary, 64, "Block-FP8 (%ux%u E4M3)", b0, g0);
                else if (k == MAT_BF12) snprintf(e->info.quant_summary, 64, "Lossless-BF12 (1.5B/p)");
                else if (k == MAT_BF16) snprintf(e->info.quant_summary, 64, "BF16");
                else if (k == MAT_F16)  snprintf(e->info.quant_summary, 64, "F16");
                else snprintf(e->info.quant_summary, 64, "F32");
            }
        }

        /* Universal Vision Tower Loader: supports `model.vision_tower.layers.*` (Muse-Glimmer / SigLIP),
         * `visual.blocks.*` (Qwen2.5-VL / Qwen3-VL / Hy4.1 ViT), and `model.visual.blocks.*` across
         * fused `attn.qkv` or separate `attn.{q,k,v}_proj`, RMSNorm or LayerNorm (optional `.bias`),
         * and `mlp.{fc1,fc2}` / `mlp.{linear_fc1,linear_fc2}` / SwiGLU `mlp.{gate_proj,up_proj,down_proj}`. */
        if (e->opts.load_vision && !e->is_bert && e->vis_layers.empty()) {
            ts.find_left_out_files("model.vision_tower.");
            ts.find_left_out_files("visual.");
            ts.find_left_out_files("model.visual.");

            static const char* const kVisPrefixes[] = {
                "model.vision_tower.layers.",
                "visual.blocks.",
                "model.visual.blocks.",
            };
            std::string vis_pfx;
            for (const char* cand : kVisPrefixes) {
                const std::string p0 = std::string(cand) + "0";
                if (ts.has(p0 + ".norm1.weight") &&
                    (has_any_matrix(ts, p0 + ".attn.qkv") || has_any_matrix(ts, p0 + ".attn.q_proj"))) {
                    vis_pfx = cand;
                    break;
                }
            }
            if (!vis_pfx.empty()) {
                auto probe_vis_rows = [&](const std::string& mp) -> uint32_t {
                    static const char* const kSfx[] = {
                        ".weight", ".tq2_packed", ".jt_packed", ".weight_packed", "._weight_qdata", ".bias"
                    };
                    for (const char* sfx : kSfx) {
                        if (const TensorEntry* te = ts.get(mp + sfx)) {
                            if (std::string(sfx) == ".tq2_packed" && te->shape.size() == 3 && te->shape[0] == 1 && te->shape[1] > 0) {
                                return static_cast<uint32_t>(te->shape[1]);
                            }
                            if (!te->shape.empty() && te->shape[0] > 0) {
                                return static_cast<uint32_t>(te->shape[0]);
                            }
                        }
                    }
                    if (const TensorEntry* psc = ts.get(mp + ".scales")) {
                        if (ts.has(mp + ".qweight") && psc->shape.size() == 2 && psc->shape[1] > 0) {
                            return static_cast<uint32_t>(psc->shape[1]);
                        }
                    }
                    return 0u;
                };

                const std::string p0 = vis_pfx + "0";
                const TensorEntry* n1 = ts.get(p0 + ".norm1.weight");
                const JVal* vcfg = (root_cfg.has("vision_config") && root_cfg.get("vision_config")->kind == JVal::JObj)
                                 ? root_cfg.get("vision_config") : nullptr;
                uint32_t vh = (n1 && !n1->shape.empty()) ? static_cast<uint32_t>(n1->shape[0]) : 0u;
                uint32_t vi = 0u;
                if (has_any_matrix(ts, p0 + ".mlp.gate_proj"))        vi = probe_vis_rows(p0 + ".mlp.gate_proj");
                else if (has_any_matrix(ts, p0 + ".mlp.linear_fc1"))  vi = probe_vis_rows(p0 + ".mlp.linear_fc1");
                else if (has_any_matrix(ts, p0 + ".mlp.fc1"))         vi = probe_vis_rows(p0 + ".mlp.fc1");
                if (vi == 0u && vcfg) vi = static_cast<uint32_t>(vcfg->get_i64("intermediate_size", 0));

                if (vh > 0u && vi > 0u) {
                    uint32_t vheads = 0u, vhd = 0u;
                    if (vcfg) {
                        const int64_t ch = vcfg->get_i64("num_heads", vcfg->get_i64("num_attention_heads", 0));
                        if (ch > 0 && (vh % static_cast<uint32_t>(ch)) == 0u && (vh / static_cast<uint32_t>(ch)) <= 256u) {
                            vheads = static_cast<uint32_t>(ch);
                            vhd    = vh / vheads;
                        }
                    }
                    if (vheads == 0u) {
                        if (vh >= 64u && (vh % 64u) == 0u)      { vhd = 64u; vheads = vh / 64u; }
                        else if (vh >= 32u && (vh % 32u) == 0u) { vhd = 32u; vheads = vh / 32u; }
                        else if (vh <= 256u)                    { vhd = vh;  vheads = 1u; }
                        else {
                            vhd = 16u;
                            while (vhd > 1u && (vh % vhd) != 0u) --vhd;
                            vheads = vh / vhd;
                        }
                    }
                    float veps = 1e-6f;
                    if (vcfg) {
                        veps = static_cast<float>(vcfg->get_f64("layer_norm_eps",
                               vcfg->get_f64("rms_norm_eps", vcfg->get_f64("norm_eps", 1e-6))));
                    }

                    uint32_t n_vis = 0u;
                    while (ts.has(vis_pfx + std::to_string(n_vis) + ".norm1.weight")) ++n_vis;
                    std::vector<VisionLayer> loaded_vis(n_vis);
                    bool vis_ok = (n_vis > 0u);
                    for (uint32_t vl = 0u; vis_ok && vl < n_vis; ++vl) {
                        VisionLayer& V = loaded_vis[vl];
                        const std::string vp = vis_pfx + std::to_string(vl);
                        vis_ok &= load_vec_f32(ts, vp + ".norm1.weight", &V.d_n1_w, nullptr, &tot_bytes);
                        if (ts.has(vp + ".norm1.bias")) {
                            vis_ok &= load_vec_f32(ts, vp + ".norm1.bias", &V.d_n1_b, nullptr, &tot_bytes);
                            V.n1_is_rms = false;
                        } else {
                            V.n1_is_rms = true;
                        }
                        vis_ok &= load_vec_f32(ts, vp + ".norm2.weight", &V.d_n2_w, nullptr, &tot_bytes);
                        if (ts.has(vp + ".norm2.bias")) {
                            vis_ok &= load_vec_f32(ts, vp + ".norm2.bias", &V.d_n2_b, nullptr, &tot_bytes);
                            V.n2_is_rms = false;
                        } else {
                            V.n2_is_rms = true;
                        }

                        if (has_any_matrix(ts, vp + ".attn.qkv")) {
                            vis_ok &= load_matrix(ts, vp + ".attn.qkv", vh, vh, 0, 0, 1, 0, V.q, tot_bytes, true, 0u);
                            vis_ok &= load_matrix(ts, vp + ".attn.qkv", vh, vh, 0, 0, 1, 0, V.k, tot_bytes, true, vh);
                            vis_ok &= load_matrix(ts, vp + ".attn.qkv", vh, vh, 0, 0, 1, 0, V.v, tot_bytes, true, 2u * vh);
                        } else {
                            vis_ok &= load_matrix(ts, vp + ".attn.q_proj", vh, vh, 0, 0, 1, 0, V.q, tot_bytes);
                            vis_ok &= load_matrix(ts, vp + ".attn.k_proj", vh, vh, 0, 0, 1, 0, V.k, tot_bytes);
                            vis_ok &= load_matrix(ts, vp + ".attn.v_proj", vh, vh, 0, 0, 1, 0, V.v, tot_bytes);
                        }
                        const std::string ap_out = has_any_matrix(ts, vp + ".attn.proj") ? (vp + ".attn.proj")
                                                 : (has_any_matrix(ts, vp + ".attn.o_proj") ? (vp + ".attn.o_proj") : (vp + ".attn.out_proj"));
                        vis_ok &= load_matrix(ts, ap_out, vh, vh, 0, 0, 1, 0, V.proj, tot_bytes);

                        if (has_any_matrix(ts, vp + ".mlp.gate_proj") &&
                            has_any_matrix(ts, vp + ".mlp.up_proj") &&
                            has_any_matrix(ts, vp + ".mlp.down_proj")) {
                            V.is_swiglu = true;
                            vis_ok &= load_matrix(ts, vp + ".mlp.gate_proj", vi, vh, 0, 0, 1, 0, V.fc1, tot_bytes);
                            vis_ok &= load_matrix(ts, vp + ".mlp.up_proj",   vi, vh, 0, 0, 1, 0, V.up,  tot_bytes);
                            vis_ok &= load_matrix(ts, vp + ".mlp.down_proj", vh, vi, 0, 0, 1, 0, V.fc2, tot_bytes);
                        } else if (has_any_matrix(ts, vp + ".mlp.linear_fc1") &&
                                   has_any_matrix(ts, vp + ".mlp.linear_fc2")) {
                            V.is_swiglu = false;
                            vis_ok &= load_matrix(ts, vp + ".mlp.linear_fc1", vi, vh, 0, 0, 1, 0, V.fc1, tot_bytes);
                            vis_ok &= load_matrix(ts, vp + ".mlp.linear_fc2", vh, vi, 0, 0, 1, 0, V.fc2, tot_bytes);
                        } else {
                            V.is_swiglu = false;
                            vis_ok &= load_matrix(ts, vp + ".mlp.fc1", vi, vh, 0, 0, 1, 0, V.fc1, tot_bytes);
                            vis_ok &= load_matrix(ts, vp + ".mlp.fc2", vh, vi, 0, 0, 1, 0, V.fc2, tot_bytes);
                        }
                    }
                    if (vis_ok) {
                        e->vis_hidden   = vh;
                        e->vis_inter    = vi;
                        e->vis_heads    = vheads;
                        e->vis_hd       = vhd;
                        e->vis_norm_eps = veps;
                        e->vis_layers   = std::move(loaded_vis);
                        e->info.has_vision = n_vis;
                    } else {
                        for (auto& V : loaded_vis) {
                            V.q.free_gpu(); V.k.free_gpu(); V.v.free_gpu(); V.proj.free_gpu();
                            V.fc1.free_gpu(); V.up.free_gpu(); V.fc2.free_gpu();
                            if (V.d_n1_w) cudaFree(V.d_n1_w);
                            if (V.d_n1_b) cudaFree(V.d_n1_b);
                            if (V.d_n2_w) cudaFree(V.d_n2_w);
                            if (V.d_n2_b) cudaFree(V.d_n2_b);
                        }
                    }
                }
            }
        }
    }

    if (be_engine_max_batch_slots(e) < e->opts.max_batch_size && e->frontier_kind != 0u) {
        fprintf(stderr, "[serve] %s uses %u active decode slot (requested max_batch=%u); concurrent requests queue cleanly\n",
                e->info.arch_name, be_engine_max_batch_slots(e), e->opts.max_batch_size);
    }

    // The 8-bit and 4-bit caches scale groups of 32 values, so they cannot hold the rest of any other head width.
    if (!e->is_bert && e->frontier_kind == 0u && (e->info.head_dim & 31u) && e->opts.kv_mode != BE_KV_BF16) {
        fprintf(stderr, "Spark: BF16 cache for heads of %u values, the smaller caches need a multiple of 32\n", e->info.head_dim);
        e->opts.kv_mode = BE_KV_BF16;
    }

    /* Allocate KV Cache for all causal attention layers */
    if (!e->is_bert && e->frontier_kind == 0u) {
        const size_t slots = e->opts.max_batch_size;
        const size_t seq = e->opts.max_seq_len;
        const size_t kvh = e->kv_heads_loc;
        const size_t hd = e->info.head_dim;
        const size_t gph = hd >> 5u;
        const size_t nloops = std::max(e->num_loops, 1u);
        for (auto& L : e->layers) {
            if (L.kind != LAYER_ATTN && L.kind != LAYER_MLA) continue;
            size_t elems = nloops * slots * seq * kvh * hd;
            size_t grps  = nloops * slots * seq * kvh * gph;
            if (e->opts.kv_mode == BE_KV_FP8_DEFAULT) {
                cudaMalloc(&L.d_k_cache, elems); cudaMalloc(&L.d_v_cache, elems);
                cudaMalloc(&L.d_k_scale, grps * 4); cudaMalloc(&L.d_v_scale, grps * 4);
                cudaMemset(L.d_k_cache, 0, elems); cudaMemset(L.d_v_cache, 0, elems);
                cudaMemset(L.d_k_scale, 0, grps * 4); cudaMemset(L.d_v_scale, 0, grps * 4);
                L.kv_layer_bytes = 2 * (elems + grps * 4);
            } else if (e->opts.kv_mode == BE_KV_BF16) {
                cudaMalloc(&L.d_k_cache, elems * 2); cudaMalloc(&L.d_v_cache, elems * 2);
                cudaMemset(L.d_k_cache, 0, elems * 2); cudaMemset(L.d_v_cache, 0, elems * 2);
                L.kv_layer_bytes = 4 * elems;
            } else {
                cudaMalloc(&L.d_k_cache, grps * 16); cudaMalloc(&L.d_v_cache, grps * 16);
                cudaMalloc(&L.d_k_scale, grps * 4); cudaMalloc(&L.d_v_scale, grps * 4);
                cudaMemset(L.d_k_cache, 0, grps * 16); cudaMemset(L.d_v_cache, 0, grps * 16);
                cudaMemset(L.d_k_scale, 0, grps * 4); cudaMemset(L.d_v_scale, 0, grps * 4);
                L.kv_layer_bytes = 2 * (grps * 16 + grps * 4);
            }
            if (L.kv_layer_bytes &&
                (!L.d_k_cache || !L.d_v_cache ||
                 (e->opts.kv_mode != BE_KV_BF16 && (!L.d_k_scale || !L.d_v_scale))))
                throw OutOfMemory{"a context of " + std::to_string(seq) + " tokens"};
            kv_tot += L.kv_layer_bytes;
        }
    }

    /* Allocate Zero-Copy M_PAD=8 Scratch Buffers */
    auto alloc_scratch = [](auto** p, size_t bytes) {
        if (bytes == 0) return;
        if (cudaMalloc(p, bytes) != cudaSuccess || !*p) {
            *p = nullptr;
            throw OutOfMemory{"scratch buffers"};
        }
    };
    auto alloc_host_pin = [](auto** p, size_t bytes) {
        if (bytes == 0) return;
        if (cudaHostAlloc(p, bytes, cudaHostAllocDefault) != cudaSuccess || !*p) {
            *p = nullptr;
            throw OutOfMemory{"scratch buffers"};
        }
    };
    uint32_t max_moe_act = 0;
    for (const auto& L : e->layers) {
        if (L.is_moe) max_moe_act = std::max(max_moe_act, std::max(e->info.top_k, 1u) * L.moe_inter_loc);
        if (L.has_shared_expert) max_moe_act = std::max(max_moe_act, L.shared_gate.N);
    }
    uint32_t max_mla = (e->mla_kv_lora > 0u)
        ? std::max(e->mla_kv_lora + e->mla_pe_dim, e->q_heads_loc * (e->mla_nope_dim + e->mla_v_dim)) : 0u;
    uint32_t max_h = std::max(e->info.hidden_size, e->vis_hidden);
    uint32_t max_q = std::max(std::max(e->q_heads_loc * e->info.head_dim * 2u, 3u * max_h), std::max(e->vis_hidden, max_mla));
    uint32_t max_i = (e->frontier_kind >= 4u)
        ? std::max(std::max(e->inter_loc, std::max(max_h, e->vis_inter)), max_moe_act)
        : std::max(std::max(e->inter_loc, e->info.intermediate_size), std::max(std::max(e->vis_inter, max_q), max_moe_act));
    if (e->frontier_kind != 4u && !std::getenv("BE_PREFILL_CHUNK") && e->max_m > 2048u) {
        /* Advisory UMA scratch headroom check: keep 4096..8192 chunks when memory fits,
         * and gracefully trim only if host MemAvailable is tight relative to scratch size! */
        const uint64_t avail_b = read_memavailable_kb() * 1024ULL;
        const uint64_t est_scratch_b = static_cast<uint64_t>(e->max_m) *
            (static_cast<uint64_t>(max_i) * 16ULL + static_cast<uint64_t>(max_h) * 24ULL);
        const uint32_t cap_m = (avail_b > 0ULL && avail_b < est_scratch_b + (6ULL << 30))
            ? 2048u : ((e->frontier_kind >= 5u) ? 4096u : e->max_m);
        if (e->max_m > cap_m) e->max_m = cap_m;
    }
    uint32_t alloc_m = (std::max(e->max_m, 17u) + 15u) & ~15u;
    const uint32_t alloc_m_aux = (e->frontier_kind == 4u && e->lm_head.kind == MAT_BF16) ? 16u : alloc_m;
    e->alloc_m_rows = alloc_m;
    alloc_scratch(&e->d_tok_in, alloc_m * 4);
    alloc_scratch(&e->d_pos_dev, 4);
    alloc_scratch(&e->d_argmax, be_engine::kMaxSparkBatchSlots * 4);
    alloc_scratch(&e->d_argmax_pairs, be_engine::kMaxSparkBatchSlots * sizeof(uint64_t));
    alloc_scratch(&e->d_x,     static_cast<size_t>(alloc_m) * max_h * 4);
    alloc_scratch(&e->d_norm,  static_cast<size_t>(alloc_m) * max_h * 4);
    if (e->frontier_kind < 4u || !e->vis_layers.empty()) {
        alloc_scratch(&e->d_x_bf16, static_cast<size_t>(alloc_m) * max_h * 2);
        alloc_scratch(&e->d_q,     static_cast<size_t>(alloc_m) * max_q * 4);
        alloc_scratch(&e->d_k,     static_cast<size_t>(alloc_m) * max_q * 4);
        alloc_scratch(&e->d_v,     static_cast<size_t>(alloc_m) * max_q * 4);
        alloc_scratch(&e->d_agate, static_cast<size_t>(alloc_m) * max_q * 4);
        alloc_scratch(&e->d_attn,  static_cast<size_t>(alloc_m) * max_q * 4);
    }
    alloc_scratch(&e->d_o,     static_cast<size_t>(alloc_m_aux) * max_h * 4);
    alloc_scratch(&e->d_gate,  static_cast<size_t>(alloc_m_aux) * max_i * 4);
    alloc_scratch(&e->d_up,    static_cast<size_t>(alloc_m_aux) * max_i * 4);
    alloc_scratch(&e->d_act,   static_cast<size_t>(alloc_m_aux) * max_i * 4);
    alloc_scratch(&e->d_down,  static_cast<size_t>(alloc_m_aux) * max_h * 4);
    alloc_scratch(&e->d_xhad,  static_cast<size_t>(alloc_m_aux) * std::max<uint32_t>(std::max(max_h, max_i), 5u * max_h / std::max(1u, e->opts.tp_world_size)) * 4);
    /* Unified M=1..16 DP4A Q8-g64 & GGUF Q8-g32 scratch (< 2 MiB, covers H, inter_loc, and DFlash2 5*H tap fc!) */
    e->xq8_max_k    = std::max<uint32_t>(std::max(max_h, max_i), 6u * max_h);
    e->act_q8_max_k = std::max<uint32_t>(max_h, max_i);
    {
        const uint32_t xg = bloodengine::spark::dp4a::dp4a_q8_g64_groups(e->xq8_max_k);
        const uint32_t ag = bloodengine::spark::dp4a::dp4a_q8_g64_groups(e->act_q8_max_k);
        alloc_scratch(&e->d_xq8,     16ULL * static_cast<size_t>(xg) * 64ULL);
        alloc_scratch(&e->d_xsc,     16ULL * static_cast<size_t>(xg) * 2ULL * sizeof(float));
        alloc_scratch(&e->d_xsum,    16ULL * static_cast<size_t>(xg) * 2ULL * sizeof(float));
        alloc_scratch(&e->d_act_q8,  16ULL * static_cast<size_t>(ag) * 64ULL);
        alloc_scratch(&e->d_act_sc,  16ULL * static_cast<size_t>(ag) * 2ULL * sizeof(float));
        alloc_scratch(&e->d_act_sum, 16ULL * static_cast<size_t>(ag) * 2ULL * sizeof(float));
    }
    {
        uint32_t max_exl3_npad = 0u;
        auto chk_exl3 = [&](const BeMatrix& m) {
            if (m.kind == MAT_EXL3 && m.exl3_n_pad > max_exl3_npad) max_exl3_npad = m.exl3_n_pad;
        };
        chk_exl3(e->lm_head);
        for (const auto& L : e->layers) {
            chk_exl3(L.q_proj); chk_exl3(L.k_proj); chk_exl3(L.v_proj); chk_exl3(L.agate_proj);
            chk_exl3(L.o_proj); chk_exl3(L.gate_proj); chk_exl3(L.up_proj); chk_exl3(L.down_proj);
        }
        for (const auto& V : e->vis_layers) {
            chk_exl3(V.q); chk_exl3(V.k); chk_exl3(V.v); chk_exl3(V.proj); chk_exl3(V.fc1); chk_exl3(V.up); chk_exl3(V.fc2);
        }
        if (e->frontier_kind == 1u && max_exl3_npad < 8192u) max_exl3_npad = 8192u;
        if (max_exl3_npad > 0u) {
            e->exl3_yh_cap = 16ULL * static_cast<size_t>(max_exl3_npad);
            alloc_scratch(&e->d_exl3_yh, e->exl3_yh_cap * sizeof(float));
        }
    }
    alloc_host_pin(&e->h_tok_pin, be_engine::kMaxSparkBatchSlots * sizeof(int32_t));
    alloc_host_pin(&e->h_pos_pin, 4u  * sizeof(int32_t));
    alloc_host_pin(&e->h_out_pin, be_engine::kMaxSparkBatchSlots * sizeof(int32_t));
    {
        const size_t init_batch_cap = std::max<size_t>(256ULL, static_cast<size_t>(be_engine::kMaxSparkBatchSlots));
        alloc_host_pin(&e->h_batch_tok_pin, init_batch_cap * sizeof(int32_t));
        e->batch_tok_pin_cap = init_batch_cap;
        alloc_scratch(&e->d_batch_tok_in, init_batch_cap * sizeof(int32_t));
        e->d_batch_tok_cap = init_batch_cap;
        alloc_host_pin(&e->h_batch_out_pin, static_cast<size_t>(be_engine::kMaxSparkBatchSlots) * sizeof(int32_t));
        if (e->lm_head_sharded_b16 && e->opts.tp_world_size > 1u && e->info.vocab_size > 0u) {
            alloc_scratch(&e->d_logits_full_tp, static_cast<size_t>(e->info.vocab_size) * sizeof(float));
            e->logits_full_tp_cap = e->info.vocab_size;
        }
    }
    alloc_scratch(&e->d_iq_grids, sizeof(BeIqGrids));
    cudaMemcpy(e->d_iq_grids, &kBeHostIqGrids, sizeof(BeIqGrids), cudaMemcpyHostToDevice);
#ifdef BE_HAS_CUBLASLT
    alloc_scratch(&e->d_lt_ws, 4ULL << 20);
#endif
    {
        std::vector<float> h_unit(256u, e->rmsnorm_unit_offset ? 0.0f : 1.0f);
        alloc_scratch(&e->d_unit_norm, 256u * sizeof(float));
        cudaMemcpy(e->d_unit_norm, h_unit.data(), 256u * sizeof(float), cudaMemcpyHostToDevice);
    }
#ifdef BE_HAS_CUBLASLT
    if (!e->is_bert && e->info.head_dim <= 256u && e->q_heads_loc > 0u) {
        uint32_t pre_splits = spark_plan_sdpa_splits(e->info.head_dim, e->opts.max_seq_len, 0u);
        for (const auto& L : e->layers) {
            if (L.kind == LAYER_ATTN) {
                pre_splits = std::max(pre_splits, spark_plan_sdpa_splits(e->info.head_dim, e->opts.max_seq_len, L.is_sliding ? L.window : 0u));
            }
        }
        pre_splits = std::min<uint32_t>(pre_splits, kSparkMaxSdpaSplits);
        (void)e->fp8_pf.ensure_split_buf(16ULL * e->q_heads_loc * pre_splits * (2u + e->info.head_dim));
    }
#endif
    alloc_scratch(&e->d_logits, 32ULL * static_cast<size_t>(std::max(e->info.vocab_size, 1u)) * 4);
    if (e->info.num_experts > 0) {
        alloc_scratch(&e->d_moe_logits, static_cast<size_t>(alloc_m) * e->info.num_experts * 4);
        alloc_scratch(&e->d_moe_ids,    static_cast<size_t>(alloc_m) * std::max<uint32_t>(e->info.top_k, 32u) * 4);
        alloc_scratch(&e->d_moe_w,      static_cast<size_t>(alloc_m) * std::max<uint32_t>(e->info.top_k, 32u) * 4);
    }
    /* cuBLASLt BF16 prefill scratch (up to 64M elements = 128 MB max weight tile) */
    size_t max_w_elems = static_cast<size_t>(max_i) * max_h;
    if (max_w_elems > (64ULL << 20)) max_w_elems = 64ULL << 20;
    e->bf16_x_cap = static_cast<size_t>(alloc_m) * std::max(max_h, max_i);
    e->bf16_w_cap = max_w_elems;
    alloc_scratch(&e->d_bf16_x, e->bf16_x_cap * 2);
    alloc_scratch(&e->d_bf16_w, max_w_elems * 2);

    /* Build 0-ULP 8-Band Cauchy-Schwarz Certified Shortlist LM Head (held under BeFastPageGuard!).
     * Auto-enabled for large dense BF16 LM heads (3.3x faster); for quantized Affine LM heads,
     * exact INT8 DP4A is already bandwidth-optimal without shadow VRAM (force via BE_CERT_HEAD=1). */
    if (!e->is_bert && e->output_mult > 0.0f) {
        const char* ch_env = std::getenv("BE_CERT_HEAD");
        const bool ch_off   = (ch_env && ch_env[0] == '0');
        const bool ch_force = (ch_env && ch_env[0] == '1');
        if (!ch_off) {
            const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
            if (!head.d_bias && !head.d_signs && head.N >= 32768u && (head.K & 31u) == 0u) {
                if (head.kind == MAT_BF16) {
                    if (e->cert_head.build_bf16(
                            reinterpret_cast<const __nv_bfloat16*>(head.d_w), head.N, head.K, e->stream) == cudaSuccess) {
                        cudaStreamSynchronize(e->stream);
                        e->cert_head_ready = true;
                    }
                } else if (head.kind == MAT_JANG_AFFINE &&
                           head.d_s != nullptr && head.d_b != nullptr &&
                           (head.bits == 4u || head.bits == 6u || head.bits == 8u) &&
                           head.gs >= 32u && (head.gs & (head.gs - 1u)) == 0u) {
                    const uint64_t avail_b = read_memavailable_kb() * 1024ULL;
                    const bool auto_aff =
                        (head.bits == 8u && (avail_b == 0ULL || avail_b >= (4ULL << 30))) ||
                        (head.bits == 6u && (avail_b == 0ULL || avail_b >= ((e->frontier_kind == 3u) ? (4ULL << 30) : (6ULL << 30))));
                    if (ch_force || auto_aff) {
                        if (e->cert_head.build_affine(
                                reinterpret_cast<const uint32_t*>(head.d_w),
                                reinterpret_cast<const __nv_bfloat16*>(head.d_s),
                                reinterpret_cast<const __nv_bfloat16*>(head.d_b),
                                head.N, head.K, head.bits, head.gs, head.wpr, e->stream) == cudaSuccess) {
                            cudaStreamSynchronize(e->stream);
                            e->cert_head_ready = true;
                        }
                    }
                }
            }
        }
    }

    /* Auto-detect or explicitly load native 5-layer DFlash2 drafter (TP=1/2/3/4, HD=128, held under BeFastPageGuard!) */
    if (e->frontier_kind == 0u) {
        try {
            (void)df2_load(e, mpath, is_gguf, tot_bytes);
        } catch (const TensorLoadError& error) {
            fprintf(stderr, "Spark: skipping optional draft with unreadable tensor %s\n", error.name.c_str());
            e->df2.destroy();
        }
    }

#ifdef BE_HAS_CUBLASLT
    /* Precompute per-row FP8 E4M3 scales for all Affine matrices (zero Pass-1 scan during Cold Prefill!) */
    for (auto& L : e->layers) {
        using bloodengine::spark::prefill::SparkFp8PrefillEngine;
        SparkFp8PrefillEngine::precompute_affine_sw(L.q_proj, e->stream);
        SparkFp8PrefillEngine::precompute_affine_sw(L.k_proj, e->stream);
        SparkFp8PrefillEngine::precompute_affine_sw(L.v_proj, e->stream);
        SparkFp8PrefillEngine::precompute_affine_sw(L.agate_proj, e->stream);
        SparkFp8PrefillEngine::precompute_affine_sw(L.o_proj, e->stream);
        SparkFp8PrefillEngine::precompute_affine_sw(L.gate_proj, e->stream);
        SparkFp8PrefillEngine::precompute_affine_sw(L.up_proj, e->stream);
        SparkFp8PrefillEngine::precompute_affine_sw(L.down_proj, e->stream);
        SparkFp8PrefillEngine::precompute_affine_sw(L.shared_gate, e->stream);
        SparkFp8PrefillEngine::precompute_affine_sw(L.shared_up, e->stream);
        SparkFp8PrefillEngine::precompute_affine_sw(L.shared_down, e->stream);
    }
    if (e->df2.loaded) {
        using bloodengine::spark::prefill::SparkFp8PrefillEngine;
        SparkFp8PrefillEngine::precompute_affine_sw(e->df2.fc, e->stream);
        for (auto& DL : e->df2.layers) {
            SparkFp8PrefillEngine::precompute_affine_sw(DL.q_proj, e->stream);
            SparkFp8PrefillEngine::precompute_affine_sw(DL.k_proj, e->stream);
            SparkFp8PrefillEngine::precompute_affine_sw(DL.v_proj, e->stream);
            SparkFp8PrefillEngine::precompute_affine_sw(DL.o_proj, e->stream);
            SparkFp8PrefillEngine::precompute_affine_sw(DL.gate_proj, e->stream);
            SparkFp8PrefillEngine::precompute_affine_sw(DL.up_proj, e->stream);
            SparkFp8PrefillEngine::precompute_affine_sw(DL.down_proj, e->stream);
        }
    }
    /* Pre-allocate FP8 prefill workspace (on fast GB10 UMA pages!) and pre-tune canonical cuBLASLt shapes at load
     * so the very first Cold Prefill pays 0 ms autotune/cudaMalloc overhead! */
    if (!e->is_bert && !e->layers.empty() && e->max_m >= 64u) {
        const char* pw_env = std::getenv("BE_NO_PREWARM");
        if (!pw_env || pw_env[0] == '0') {
            const uint32_t M_pw = (e->max_m + 15u) & ~15u;
            const CausalLayer& L0 = e->layers[0];
            auto pw_mat = [&](const BeMatrix& m) {
                if (e->fp8_pf.matrix_fp8_eligible(m)) {
                    e->fp8_pf.prewarm_shape(M_pw, m.N, m.K, e->stream);
                }
            };
            if (L0.kind == LAYER_ATTN) {
                pw_mat(L0.q_proj);
                pw_mat(L0.k_proj);
                pw_mat(L0.v_proj);
                if (L0.agate_proj.kind != MAT_NONE) pw_mat(L0.agate_proj);
                if (w26d_fused_qkva_pf_enabled() &&
                    e->fp8_pf.matrix_fp8_eligible(L0.q_proj) && e->fp8_pf.matrix_fp8_eligible(L0.k_proj) &&
                    e->fp8_pf.matrix_fp8_eligible(L0.v_proj)) {
                    const bool l0_sep_ag = !L0.fused_q_gate && e->has_attn_gate && L0.agate_proj.kind != MAT_NONE &&
                                           e->fp8_pf.matrix_fp8_eligible(L0.agate_proj);
                    const uint32_t qkva_n = L0.q_proj.N + L0.k_proj.N + L0.v_proj.N + (l0_sep_ag ? L0.agate_proj.N : 0u);
                    if (bloodengine::spark::prefill::SparkFp8PrefillEngine::choose_tile_n(qkva_n, L0.q_proj.K) >= qkva_n) {
                        e->fp8_pf.prewarm_shape(M_pw, qkva_n, L0.q_proj.K, e->stream);
                    }
                }
                pw_mat(L0.o_proj);
            }
            if (!L0.is_moe) {
                pw_mat(L0.gate_proj);
                pw_mat(L0.up_proj);
                pw_mat(L0.down_proj);
            }
            if (e->df2.loaded) {
                const uint32_t df_m = std::min(M_pw, (e->df2.commit_chunk + 15u) & ~15u);
                if (df_m >= 64u && e->fp8_pf.matrix_fp8_eligible(e->df2.fc)) {
                    e->fp8_pf.prewarm_shape(df_m, e->df2.fc.N, e->df2.fc.K, e->stream);
                }
            }
            cudaStreamSynchronize(e->stream);
        }
    }
#endif

#if defined(__CUDACC__)
    /* Pre-allocate 2-Phase TC WY-64 GDN prefill scratch under BeFastPageGuard (0 ms cold-prefill cudaMalloc). */
    if (!e->is_bert && !e->layers.empty()) {
        uint32_t max_gdn_hv = 0u, max_gdn_dv = 0u;
        for (const auto& L : e->layers) {
            if (L.kind == LAYER_GDN && L.gdn_hk > 0u && L.gdn_hv > 0u && (L.gdn_hv % L.gdn_hk) == 0u &&
                L.gdn_dk > 0u && L.gdn_dk <= 128u && L.gdn_dv > 0u && L.gdn_dv <= 128u) {
                max_gdn_hv = std::max(max_gdn_hv, L.gdn_hv);
                max_gdn_dv = std::max(max_gdn_dv, L.gdn_dv);
            }
        }
        if (max_gdn_hv > 0u && max_gdn_dv > 0u) {
            (void)e->gdn_wy64_sc.ensure(e->max_m, max_gdn_hv, max_gdn_dv);
        }
    }
#endif

#ifdef BE_HAS_BLACKWELL
    if (!e->is_bert) {
        e->bw_ctx = be_bw_ctx_create(-1);
        if (e->bw_ctx) {
            (void)be_bw_probe_device(-1, &e->bw_caps);
            uint32_t max_gdn_hk = 0u, max_gdn_hv = 0u, max_gdn_dk = 0u, max_gdn_dv = 0u, max_moe_i = 0u;
            for (const auto& L : e->layers) {
                if (L.kind == LAYER_GDN) {
                    max_gdn_hk = std::max(max_gdn_hk, L.gdn_hk);
                    max_gdn_hv = std::max(max_gdn_hv, L.gdn_hv);
                    max_gdn_dk = std::max(max_gdn_dk, L.gdn_dk);
                    max_gdn_dv = std::max(max_gdn_dv, L.gdn_dv);
                }
                if (L.is_moe) max_moe_i = std::max(max_moe_i, L.moe_inter_loc);
            }
            (void)be_bw_ctx_prewarm(
                e->bw_ctx, e->max_m, e->info.hidden_size, e->q_heads_loc, e->info.head_dim,
                max_gdn_hk, max_gdn_hv, max_gdn_dk, max_gdn_dv,
                e->info.num_experts, e->info.top_k, max_moe_i);

            /* Pack uniform BF16 SwiGLU MoE experts into contiguous [E, 2*inter, H] / [E, H, inter]
             * and release scattered buffers (zero net extra VRAM) for Blackwell Plan8 & tcgen05 MoE! */
            const uint32_t H = e->info.hidden_size;
            const uint32_t E = e->info.num_experts;
            for (auto& L : e->layers) {
                if (!L.is_moe || e->mlp_act != 0u || L.moe_exp_kind != MAT_BF16 ||
                    !L.d_exp_gate_w || !L.d_exp_up_w || !L.d_exp_down_w ||
                    L.exp_gate.size() != E || L.moe_inter_loc == 0u) {
                    continue;
                }
                bool pack_ok = true;
                for (uint32_t ex = 0u; ex < E; ++ex) {
                    if (L.exp_gate[ex].d_bias || L.exp_up[ex].d_bias || L.exp_down[ex].d_bias ||
                        L.exp_gate[ex].d_signs || L.exp_up[ex].d_signs || L.exp_down[ex].d_signs) {
                        pack_ok = false;
                        break;
                    }
                }
                if (!pack_ok) continue;
                const size_t exp_elems = static_cast<size_t>(L.moe_inter_loc) * H;
                const size_t gu_bytes  = static_cast<size_t>(E) * 2ull * exp_elems * 2ull;
                const size_t dn_bytes  = static_cast<size_t>(E) * exp_elems * 2ull;
                void *d_gu = nullptr, *d_dn = nullptr;
                if (cudaMalloc(&d_gu, gu_bytes) == cudaSuccess && cudaMalloc(&d_dn, dn_bytes) == cudaSuccess) {
                    if (be_bw_moe_bf16_pack_experts(
                            e->stream, L.d_exp_gate_w, L.d_exp_up_w, L.d_exp_down_w,
                            d_gu, d_dn, E, H, L.moe_inter_loc) == BE_OK &&
                        cudaStreamSynchronize(e->stream) == cudaSuccess) {
                        std::vector<void*> hg(E), hu(E), hd(E);
                        auto* gu_b = static_cast<uint8_t*>(d_gu);
                        auto* dn_b = static_cast<uint8_t*>(d_dn);
                        for (uint32_t ex = 0u; ex < E; ++ex) {
                            cudaFree(L.exp_gate[ex].d_w);
                            cudaFree(L.exp_up[ex].d_w);
                            cudaFree(L.exp_down[ex].d_w);
                            hg[ex] = L.exp_gate[ex].d_w = gu_b + (static_cast<size_t>(ex) * 2ull) * exp_elems * 2ull;
                            hu[ex] = L.exp_up[ex].d_w   = gu_b + (static_cast<size_t>(ex) * 2ull + 1ull) * exp_elems * 2ull;
                            hd[ex] = L.exp_down[ex].d_w = dn_b + static_cast<size_t>(ex) * exp_elems * 2ull;
                        }
                        cudaMemcpy(L.d_exp_gate_w, hg.data(), E * sizeof(void*), cudaMemcpyHostToDevice);
                        cudaMemcpy(L.d_exp_up_w,   hu.data(), E * sizeof(void*), cudaMemcpyHostToDevice);
                        cudaMemcpy(L.d_exp_down_w, hd.data(), E * sizeof(void*), cudaMemcpyHostToDevice);
                        L.d_bw_moe_gu = d_gu;
                        L.d_bw_moe_dn = d_dn;
                        L.bw_moe_owns_packed = true;
                    } else {
                        cudaFree(d_gu);
                        cudaFree(d_dn);
                    }
                } else {
                    if (d_gu) cudaFree(d_gu);
                    if (d_dn) cudaFree(d_dn);
                }
            }
        }
    }
#endif

    /* Live Strata 3-Tier NVMe Expert Offload (`BE_EXPERT_OFFLOAD=ssd`, `BE_EXPERT_VRAM_MB`, `BE_EXPERT_LOOKAHEAD`):
     * Packs uniform BF16 or JANG_AFFINE MoE experts into a 4K-aligned Direct-I/O NVMe slab file, releases
     * full-model GPU expert allocations, and initializes `SparkStrataGpuPool` (`ram_tier_bytes == 0` on GB10 UMA). */
    if (!e->is_bert && e->frontier_kind == 0u && e->info.num_experts > 0u && !e->layers.empty()) {
        const char* eo_env = std::getenv("BE_EXPERT_OFFLOAD");
        const bool want_strata = eo_env && (std::strcmp(eo_env, "ssd") == 0 || std::strcmp(eo_env, "SSD") == 0 ||
                                            std::strcmp(eo_env, "1") == 0 || std::strcmp(eo_env, "true") == 0);
        if (want_strata) {
            using namespace bloodengine::spark::strata_gpu;
            const uint32_t E = e->info.num_experts;
            const uint32_t H = e->info.hidden_size;
            uint32_t max_exp_slab = 0u;
            uint64_t total_exp_b  = 0ULL;
            uint32_t eligible_moe = 0u;

            for (const auto& L : e->layers) {
                if (!L.is_moe || L.moe_inter_loc == 0u) continue;
                if (L.moe_exp_kind == MAT_BF16 && L.exp_gate.size() == E) {
                    const uint32_t gu_b = be_strata_align_up_u32(L.moe_inter_loc * H * 2u, 16u);
                    const uint32_t dn_b = be_strata_align_up_u32(H * L.moe_inter_loc * 2u, 16u);
                    const uint32_t slab = be_strata_align_up_u32(2u * gu_b + dn_b, BE_STRATA_PAGE_ALIGN);
                    max_exp_slab = std::max(max_exp_slab, slab);
                    total_exp_b += static_cast<uint64_t>(E) * slab;
                    ++eligible_moe;
                } else if (L.moe_exp_kind == MAT_JANG_AFFINE && L.d_moe_gate_q && L.d_moe_up_q && L.d_moe_down_q && L.moe_gs > 0u) {
                    const uint32_t ei_loc = L.moe_inter_loc;
                    const uint32_t h_loc  = H;
                    const uint32_t gu_wb  = be_strata_align_up_u32(ei_loc * L.moe_gu_wpr * 4u, 16u);
                    const uint32_t gu_sb  = be_strata_align_up_u32(ei_loc * (H / L.moe_gs) * 2u, 16u);
                    const uint32_t dn_wb  = be_strata_align_up_u32(h_loc * L.moe_dn_wpr * 4u, 16u);
                    const uint32_t dn_sb  = be_strata_align_up_u32(h_loc * (ei_loc / L.moe_gs) * 2u, 16u);
                    const uint32_t slab   = be_strata_align_up_u32(2u * (gu_wb + 2u * gu_sb) + (dn_wb + 2u * dn_sb), BE_STRATA_PAGE_ALIGN);
                    max_exp_slab = std::max(max_exp_slab, slab);
                    total_exp_b += static_cast<uint64_t>(E) * slab;
                    ++eligible_moe;
                }
            }

            if (eligible_moe > 0u && max_exp_slab > 0u) {
                const char* dir_env = std::getenv("BE_EXPERT_SSD_DIR");
                const std::string sdir = (dir_env && dir_env[0]) ? std::string(dir_env) : std::string("/tmp");
                static std::atomic<uint64_t> g_strata_seq{0u};
                const uint64_t sid = ++g_strata_seq;
                const std::string spath = sdir + "/be_strata_moe_" + std::to_string(static_cast<unsigned long long>(::getpid())) +
                                          "_" + std::to_string(static_cast<unsigned long long>(sid)) + ".slab";
                int wfd = ::open(spath.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
                if (wfd >= 0) {
                    void* slab_buf = nullptr;
                    if (posix_memalign(&slab_buf, BE_STRATA_PAGE_ALIGN, max_exp_slab) == 0 && slab_buf) {
                        uint64_t cur_file_off = 0ULL;
                        bool write_ok = true;
                        struct PendingReg {
                            uint32_t li, ex;
                            SparkStrataQuantCodec codec;
                            uint64_t off;
                            uint32_t len;
                        };
                        std::vector<PendingReg> regs;
                        regs.reserve(static_cast<size_t>(eligible_moe) * E);

                        for (uint32_t li = 0u; write_ok && li < e->layers.size(); ++li) {
                            auto& L = e->layers[li];
                            if (!L.is_moe || L.moe_inter_loc == 0u) continue;
                            if (L.moe_exp_kind == MAT_BF16 && L.exp_gate.size() == E) {
                                const size_t raw_gu = static_cast<size_t>(L.moe_inter_loc) * H * 2u;
                                const size_t raw_dn = static_cast<size_t>(H) * L.moe_inter_loc * 2u;
                                const uint32_t off_g  = 0u;
                                const uint32_t off_u  = be_strata_align_up_u32(static_cast<uint32_t>(raw_gu), 16u);
                                const uint32_t off_d  = off_u + be_strata_align_up_u32(static_cast<uint32_t>(raw_gu), 16u);
                                const uint32_t slab_b = be_strata_align_up_u32(off_d + static_cast<uint32_t>(raw_dn), BE_STRATA_PAGE_ALIGN);
                                for (uint32_t ex = 0u; write_ok && ex < E; ++ex) {
                                    std::memset(slab_buf, 0, slab_b);
                                    cudaMemcpy(static_cast<uint8_t*>(slab_buf) + off_g, L.exp_gate[ex].d_w, raw_gu, cudaMemcpyDeviceToHost);
                                    cudaMemcpy(static_cast<uint8_t*>(slab_buf) + off_u, L.exp_up[ex].d_w,   raw_gu, cudaMemcpyDeviceToHost);
                                    cudaMemcpy(static_cast<uint8_t*>(slab_buf) + off_d, L.exp_down[ex].d_w, raw_dn, cudaMemcpyDeviceToHost);
                                    size_t wr = 0u;
                                    while (wr < slab_b) {
                                        ssize_t n = ::pwrite(wfd, static_cast<const uint8_t*>(slab_buf) + wr, slab_b - wr, static_cast<off_t>(cur_file_off + wr));
                                        if (n <= 0) { write_ok = false; break; }
                                        wr += static_cast<size_t>(n);
                                    }
                                    regs.push_back(PendingReg{li, ex, SparkStrataQuantCodec::BF16, cur_file_off, slab_b});
                                    cur_file_off += slab_b;
                                }
                                if (write_ok) {
                                    L.strata_gate_off = off_g;
                                    L.strata_up_off   = off_u;
                                    L.strata_down_off = off_d;
                                    L.strata_offloaded = true;
                                }
                            } else if (L.moe_exp_kind == MAT_JANG_AFFINE && L.d_moe_gate_q && L.d_moe_up_q && L.d_moe_down_q && L.moe_gs > 0u) {
                                const uint32_t ei_loc = L.moe_inter_loc;
                                const size_t raw_gu_w = static_cast<size_t>(ei_loc) * L.moe_gu_wpr * 4u;
                                const size_t raw_gu_s = static_cast<size_t>(ei_loc) * (H / L.moe_gs) * 2u;
                                const size_t raw_dn_w = static_cast<size_t>(H) * L.moe_dn_wpr * 4u;
                                const size_t raw_dn_s = static_cast<size_t>(H) * (ei_loc / L.moe_gs) * 2u;
                                const uint32_t off_gq = 0u;
                                const uint32_t off_gs = off_gq + be_strata_align_up_u32(static_cast<uint32_t>(raw_gu_w), 16u);
                                const uint32_t off_gb = off_gs + be_strata_align_up_u32(static_cast<uint32_t>(raw_gu_s), 16u);
                                const uint32_t off_uq = off_gb + be_strata_align_up_u32(static_cast<uint32_t>(raw_gu_s), 16u);
                                const uint32_t off_us = off_uq + be_strata_align_up_u32(static_cast<uint32_t>(raw_gu_w), 16u);
                                const uint32_t off_ub = off_us + be_strata_align_up_u32(static_cast<uint32_t>(raw_gu_s), 16u);
                                const uint32_t off_dq = off_ub + be_strata_align_up_u32(static_cast<uint32_t>(raw_gu_s), 16u);
                                const uint32_t off_ds = off_dq + be_strata_align_up_u32(static_cast<uint32_t>(raw_dn_w), 16u);
                                const uint32_t off_db = off_ds + be_strata_align_up_u32(static_cast<uint32_t>(raw_dn_s), 16u);
                                const uint32_t slab_b = be_strata_align_up_u32(off_db + static_cast<uint32_t>(raw_dn_s), BE_STRATA_PAGE_ALIGN);
                                for (uint32_t ex = 0u; write_ok && ex < E; ++ex) {
                                    std::memset(slab_buf, 0, slab_b);
                                    uint8_t* dst = static_cast<uint8_t*>(slab_buf);
                                    cudaMemcpy(dst + off_gq, reinterpret_cast<const uint8_t*>(L.d_moe_gate_q) + ex * raw_gu_w, raw_gu_w, cudaMemcpyDeviceToHost);
                                    cudaMemcpy(dst + off_gs, reinterpret_cast<const uint8_t*>(L.d_moe_gate_s) + ex * raw_gu_s, raw_gu_s, cudaMemcpyDeviceToHost);
                                    cudaMemcpy(dst + off_gb, reinterpret_cast<const uint8_t*>(L.d_moe_gate_b) + ex * raw_gu_s, raw_gu_s, cudaMemcpyDeviceToHost);
                                    cudaMemcpy(dst + off_uq, reinterpret_cast<const uint8_t*>(L.d_moe_up_q)   + ex * raw_gu_w, raw_gu_w, cudaMemcpyDeviceToHost);
                                    cudaMemcpy(dst + off_us, reinterpret_cast<const uint8_t*>(L.d_moe_up_s)   + ex * raw_gu_s, raw_gu_s, cudaMemcpyDeviceToHost);
                                    cudaMemcpy(dst + off_ub, reinterpret_cast<const uint8_t*>(L.d_moe_up_b)   + ex * raw_gu_s, raw_gu_s, cudaMemcpyDeviceToHost);
                                    cudaMemcpy(dst + off_dq, reinterpret_cast<const uint8_t*>(L.d_moe_down_q) + ex * raw_dn_w, raw_dn_w, cudaMemcpyDeviceToHost);
                                    cudaMemcpy(dst + off_ds, reinterpret_cast<const uint8_t*>(L.d_moe_down_s) + ex * raw_dn_s, raw_dn_s, cudaMemcpyDeviceToHost);
                                    cudaMemcpy(dst + off_db, reinterpret_cast<const uint8_t*>(L.d_moe_down_b) + ex * raw_dn_s, raw_dn_s, cudaMemcpyDeviceToHost);
                                    size_t wr = 0u;
                                    while (wr < slab_b) {
                                        ssize_t n = ::pwrite(wfd, dst + wr, slab_b - wr, static_cast<off_t>(cur_file_off + wr));
                                        if (n <= 0) { write_ok = false; break; }
                                        wr += static_cast<size_t>(n);
                                    }
                                    regs.push_back(PendingReg{li, ex, SparkStrataQuantCodec::JANG_AFFINE, cur_file_off, slab_b});
                                    cur_file_off += slab_b;
                                }
                                if (write_ok) {
                                    L.strata_gate_off = off_gq; L.strata_gate_s_off = off_gs; L.strata_gate_b_off = off_gb;
                                    L.strata_up_off   = off_uq; L.strata_up_s_off   = off_us; L.strata_up_b_off   = off_ub;
                                    L.strata_down_off = off_dq; L.strata_down_s_off = off_ds; L.strata_down_b_off = off_db;
                                    L.strata_offloaded = true;
                                }
                            }
                        }
                        ::fsync(wfd);
#if defined(__linux__)
                        if (cur_file_off > 0ULL) (void)posix_fadvise(wfd, 0, static_cast<off_t>(cur_file_off), POSIX_FADV_DONTNEED);
#endif
                        ::close(wfd);
                        wfd = -1;
                        free(slab_buf);

                        if (write_ok && !regs.empty()) {
                            uint64_t vram_budget = total_exp_b / 2ULL;
                            if (const char* vb_env = std::getenv("BE_EXPERT_VRAM_MB"); vb_env && vb_env[0]) {
                                const long mb = std::strtol(vb_env, nullptr, 10);
                                vram_budget = (mb > 0) ? (static_cast<uint64_t>(mb) << 20u) : 0ULL;
                            }
                            bool lookahead_on = true;
                            if (const char* la_env = std::getenv("BE_EXPERT_LOOKAHEAD"); la_env && la_env[0]) {
                                lookahead_on = (std::strcmp(la_env, "0") != 0 && std::strcmp(la_env, "off") != 0);
                            }
                            SparkStrataGpuConfig scfg{};
                            scfg.num_layers            = static_cast<uint32_t>(e->layers.size());
                            scfg.experts_per_layer     = E;
                            scfg.top_k                 = std::max<uint32_t>(e->info.top_k, 1u);
                            scfg.max_batch_tokens      = std::max<uint32_t>(e->max_m, 16u);
                            scfg.max_expert_bytes      = max_exp_slab;
                            scfg.total_expert_bytes    = total_exp_b;
                            scfg.vram_budget_bytes     = vram_budget;
                            scfg.is_uma                = true;
                            scfg.allow_ram_on_uma      = false;
                            scfg.global_shared_pool    = true;
                            scfg.enable_async_prefetch = lookahead_on;
                            scfg.enable_pdl            = true;

                            auto pool = std::make_unique<SparkStrataGpuPool>();
                            if (pool->init(scfg) == 0) {
                                const int32_t fidx = pool->register_shard_file(spath.c_str());
                                bool reg_ok = (fidx >= 0);
                                for (const auto& r : regs) {
                                    if (!reg_ok) break;
                                    BeStrataExpertDesc ed{};
                                    ed.layer_idx  = r.li;
                                    ed.expert_idx = r.ex;
                                    reg_ok = ed.add_extent(
                                                 static_cast<uint32_t>(fidx), r.off, r.len,
                                                 BeStrataTensorRole::CONTIGUOUS_BLOB,
                                                 spark_codec_to_strata_codec(r.codec)) &&
                                             pool->register_expert(ed);
                                }
                                if (reg_ok) {
                                    /* Release full-VRAM MoE expert buffers so only SparkStrataGpuPool stays resident! */
                                    for (auto& L : e->layers) {
                                        if (!L.strata_offloaded) continue;
#ifdef BE_HAS_BLACKWELL
                                        if (L.bw_moe_owns_packed) {
                                            for (auto& m : L.exp_gate) m.d_w = nullptr;
                                            for (auto& m : L.exp_up)   m.d_w = nullptr;
                                            for (auto& m : L.exp_down) m.d_w = nullptr;
                                            if (L.d_bw_moe_gu) { cudaFree(L.d_bw_moe_gu); L.d_bw_moe_gu = nullptr; }
                                            if (L.d_bw_moe_dn) { cudaFree(L.d_bw_moe_dn); L.d_bw_moe_dn = nullptr; }
                                            L.bw_moe_owns_packed = false;
                                        }
#endif
                                        for (auto& m : L.exp_gate) m.free_gpu();
                                        for (auto& m : L.exp_up)   m.free_gpu();
                                        for (auto& m : L.exp_down) m.free_gpu();
                                        L.exp_gate.clear(); L.exp_up.clear(); L.exp_down.clear();
                                        if (L.d_exp_gate_w) { cudaFree(L.d_exp_gate_w); L.d_exp_gate_w = nullptr; }
                                        if (L.d_exp_up_w)   { cudaFree(L.d_exp_up_w);   L.d_exp_up_w   = nullptr; }
                                        if (L.d_exp_down_w) { cudaFree(L.d_exp_down_w); L.d_exp_down_w = nullptr; }
                                        if (L.d_moe_gate_q) { cudaFree(L.d_moe_gate_q); L.d_moe_gate_q = nullptr; }
                                        if (L.d_moe_gate_s) { cudaFree(L.d_moe_gate_s); L.d_moe_gate_s = nullptr; }
                                        if (L.d_moe_gate_b) { cudaFree(L.d_moe_gate_b); L.d_moe_gate_b = nullptr; }
                                        if (L.d_moe_up_q)   { cudaFree(L.d_moe_up_q);   L.d_moe_up_q   = nullptr; }
                                        if (L.d_moe_up_s)   { cudaFree(L.d_moe_up_s);   L.d_moe_up_s   = nullptr; }
                                        if (L.d_moe_up_b)   { cudaFree(L.d_moe_up_b);   L.d_moe_up_b   = nullptr; }
                                        if (L.d_moe_down_q) { cudaFree(L.d_moe_down_q); L.d_moe_down_q = nullptr; }
                                        if (L.d_moe_down_s) { cudaFree(L.d_moe_down_s); L.d_moe_down_s = nullptr; }
                                        if (L.d_moe_down_b) { cudaFree(L.d_moe_down_b); L.d_moe_down_b = nullptr; }
                                    }
                                    e->strata_pool = std::move(pool);
                                    e->strata_offload_active = true;
                                    e->strata_swap_path = spath;
                                    e->strata_swap_temp = true;
                                    e->strata_prefill_hist.assign(static_cast<size_t>(e->layers.size()) * E, 0u);
                                    e->can_graph_decode = false;
                                } else {
                                    for (auto& L : e->layers) L.strata_offloaded = false;
                                    ::unlink(spath.c_str());
                                }
                            } else {
                                for (auto& L : e->layers) L.strata_offloaded = false;
                                ::unlink(spath.c_str());
                            }
                        } else {
                            for (auto& L : e->layers) L.strata_offloaded = false;
                            ::unlink(spath.c_str());
                        }
                    } else {
                        ::close(wfd);
                        ::unlink(spath.c_str());
                    }
                }
            }
        }
    }

    /* Bind SSD prefix snapshots to the loaded checkpoint, quant/KV mode, and TP split without rereading weights.
     * Supports dense, MoE, looped, hybrid (`ShortConv` / `GDN`), and all 6 frontier runtimes (`frontier_kind 1..6`).
     * Under kernel-stripped `host_loader.py` (`!__CUDACC__`), recurrent/frontier GPU kernels are stubbed out. */
#if defined(__CUDACC__)
    bool cacheable = !e->is_bert && (!e->layers.empty() || e->frontier_kind != 0u) && !ts.dio.fds.empty();
#else
    bool cacheable = !e->is_bert && !e->layers.empty() && e->frontier_kind == 0u &&
                     std::all_of(e->layers.begin(), e->layers.end(),
                                 [](const auto& L) { return L.kind == LAYER_ATTN || L.kind == LAYER_MLA; }) &&
                     !ts.dio.fds.empty();
#endif
    // Older Qwen4 snapshots counted 64-token blocks. Reject them even
    // when a short prompt happens to give both layouts the same size.
    const uint64_t layout = e->frontier_kind == 1u ? 4ULL : 3ULL;
    const uint64_t identity[] = { layout, config_hash, e->opts.weight_mode, e->opts.kv_mode,
        e->opts.tp_world_size, e->opts.tp_rank, e->kv_heads_loc, e->info.head_dim,
        e->info.num_layers, e->num_loops, e->frontier_kind };
    uint64_t model = be_ssd_fnv1a_64(identity, sizeof(identity));
#if defined(__CUDACC__)
    /* Salt effective DS4.1 4-bit dense copy state (post OOM/TP fallback) so W4 and native MXFP8
     * prefix snapshots never cross-restore, while preserving existing non-W4 prefix keys unchanged. */
    if (e->frontier_kind == 4u && e->ds41_rt != nullptr && e->ds41_rt->d_dense_w4 != nullptr) {
        model ^= 0x5734445334315734ULL; /* "W4DS41W4" */
    }
    /* The same for Hy4.1 when it writes with its 8-bit qkvl and o_proj (an env switch and free memory decide). */
    if (e->frontier_kind == 2u && e->hy41_rt != nullptr && e->hy41_rt->has_short_row_aff8()) {
        model ^= 0x4138485934314138ULL; /* "A8HY41A8" */
    }
    if (e->frontier_kind == 4u && e->ds41_rt != nullptr && e->ds41_rt->d_ctrl_i8_slab != nullptr) {
        model ^= 0x4938445334314938ULL; /* "I8DS41I8" */
    }
#endif
    for (const auto& entry : ts.dio.fds) {
        const auto& file = entry.second;
        struct stat st{};
        if (!file.version || fstat(file.fd, &st) || file.version != DioSliceCache::file_version(st))
            cacheable = false;
        const uint64_t part[] = { be_ssd_fnv1a_64(entry.first.data(), entry.first.size()), file.version };
        model ^= be_ssd_fnv1a_64(part, sizeof(part));
    }
    if (cacheable) e->prefix_model = model;
    ts.dio.drop_page_cache_and_close();

    if (e->prefix_model && (e->opts.tp_world_size == 1 || e->roce) && opts->ssd_cache_dir && opts->ssd_cache_dir[0]) {
        uint64_t b_bytes = static_cast<uint64_t>(opts->ssd_cache_mb ? opts->ssd_cache_mb : 512u) << 20;
        if (be_ssd_cache_init(&e->ssd_cache, opts->ssd_cache_dir, b_bytes, 256u, opts->use_direct_io) == 0) {
            e->has_ssd_cache = true;
            e->ssd_flusher.attach(&e->ssd_cache);
        }
    }

    /* Align all TP ranks after weight load & prewarm so first-prompt TTFT excludes cross-rank load skew. */
    if (e->opts.tp_world_size > 1u && e->roce) {
        uint8_t ready_msg[64]{};
        memcpy(ready_msg, "BE_LOAD_READY_V1", 16);
        int all_ready = 0;
        if (be_roce_agree_ctrl_64b(e->roce, ready_msg, &all_ready) != BE_OK || !all_ready) {
            return BE_ERR_COMM_FAILED;
        }
    }

    uint64_t cached_after = read_cached_kb();
    auto t1 = std::chrono::steady_clock::now();
    e->info.tp_world_size = e->opts.tp_world_size;
    e->info.weight_bytes = tot_bytes;
    e->info.kv_bytes = kv_tot;
    e->info.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    e->info.page_cache_delta_mb = (cached_after > cached_before)
        ? (static_cast<double>(cached_after - cached_before) / 1024.0) : 0.0;

    if (out_info) *out_info = e->info;
    *out_eng = owner.release();
    return BE_OK;
} catch (const OutOfMemory& error) {
    fprintf(stderr, "Spark: not enough memory for %s\n", error.name.c_str());
    return BE_ERR_ALLOC_FAILED;
} catch (const TensorLoadError& error) {
    fprintf(stderr, "Spark: missing or unreadable tensor %s\n", error.name.c_str());
    return BE_ERR_IO_FAILED;
}

extern "C" void be_engine_free(be_engine_t *e) {
    if (!e) return;
    if (e->graph_ready) { cudaGraphExecDestroy(e->decode_exec); cudaGraphDestroy(e->decode_graph); }
    e->embed_tokens.free_gpu(); e->lm_head.free_gpu();
    if (e->d_final_norm) cudaFree(e->d_final_norm);
    for (auto& L : e->layers) {
        if (L.d_in_norm) cudaFree(L.d_in_norm);
        if (L.d_post_attn_norm) cudaFree(L.d_post_attn_norm);
        if (L.d_pre_ff_norm) cudaFree(L.d_pre_ff_norm);
        if (L.d_post_ff_norm) cudaFree(L.d_post_ff_norm);
        if (L.d_q_norm) cudaFree(L.d_q_norm);
        if (L.d_k_norm) cudaFree(L.d_k_norm);
        if (L.d_q_a_norm) cudaFree(L.d_q_a_norm);
        if (L.d_kv_a_norm) cudaFree(L.d_kv_a_norm);
        L.q_proj.free_gpu(); L.k_proj.free_gpu(); L.v_proj.free_gpu(); L.o_proj.free_gpu(); L.agate_proj.free_gpu();
        L.q_a_proj.free_gpu(); L.q_b_proj.free_gpu(); L.kv_a_proj.free_gpu(); L.kv_b_proj.free_gpu();
        L.shared_gate.free_gpu(); L.shared_up.free_gpu(); L.shared_down.free_gpu(); L.shared_expert_gate.free_gpu();
        L.sc_in_proj.free_gpu(); L.sc_out_proj.free_gpu();
        if (L.d_sc_conv_w) cudaFree(L.d_sc_conv_w); if (L.d_sc_state) cudaFree(L.d_sc_state);
        L.gdn_qkv.free_gpu(); L.gdn_z.free_gpu(); L.gdn_a.free_gpu(); L.gdn_b.free_gpu(); L.gdn_out.free_gpu();
        if (L.d_gdn_conv_w) cudaFree(L.d_gdn_conv_w); if (L.d_gdn_a_log) cudaFree(L.d_gdn_a_log);
        if (L.d_gdn_dt_bias) cudaFree(L.d_gdn_dt_bias); if (L.d_gdn_norm_w) cudaFree(L.d_gdn_norm_w);
        if (L.d_gdn_conv_st) cudaFree(L.d_gdn_conv_st); if (L.d_gdn_ssm_st) cudaFree(L.d_gdn_ssm_st);
        L.gate_proj.free_gpu(); L.up_proj.free_gpu(); L.down_proj.free_gpu(); L.moe_router.free_gpu();
#ifdef BE_HAS_BLACKWELL
        if (L.bw_moe_owns_packed) {
            for (auto& m : L.exp_gate) m.d_w = nullptr;
            for (auto& m : L.exp_up)   m.d_w = nullptr;
            for (auto& m : L.exp_down) m.d_w = nullptr;
            if (L.d_bw_moe_gu) cudaFree(L.d_bw_moe_gu);
            if (L.d_bw_moe_dn) cudaFree(L.d_bw_moe_dn);
            L.d_bw_moe_gu = nullptr; L.d_bw_moe_dn = nullptr;
            L.bw_moe_owns_packed = false;
        }
#endif
        for (auto& m : L.exp_gate) m.free_gpu();
        for (auto& m : L.exp_up)   m.free_gpu();
        for (auto& m : L.exp_down) m.free_gpu();
        if (L.d_rope_inv_freq) cudaFree(L.d_rope_inv_freq);
        if (L.d_expert_bias) cudaFree(L.d_expert_bias);
        if (L.d_exp_gate_w) cudaFree(L.d_exp_gate_w);
        if (L.d_exp_up_w)   cudaFree(L.d_exp_up_w);
        if (L.d_exp_down_w) cudaFree(L.d_exp_down_w);
        if (L.d_exp_gate_fmt) cudaFree(L.d_exp_gate_fmt);
        if (L.d_exp_up_fmt)   cudaFree(L.d_exp_up_fmt);
        if (L.d_exp_down_fmt) cudaFree(L.d_exp_down_fmt);
        if (L.d_moe_gate_q) cudaFree(L.d_moe_gate_q); if (L.d_moe_gate_s) cudaFree(L.d_moe_gate_s); if (L.d_moe_gate_b) cudaFree(L.d_moe_gate_b);
        if (L.d_moe_up_q)   cudaFree(L.d_moe_up_q);   if (L.d_moe_up_s)   cudaFree(L.d_moe_up_s);   if (L.d_moe_up_b)   cudaFree(L.d_moe_up_b);
        if (L.d_moe_down_q) cudaFree(L.d_moe_down_q); if (L.d_moe_down_s) cudaFree(L.d_moe_down_s); if (L.d_moe_down_b) cudaFree(L.d_moe_down_b);
        if (L.d_k_cache) cudaFree(L.d_k_cache); if (L.d_v_cache) cudaFree(L.d_v_cache);
        if (L.d_k_scale) cudaFree(L.d_k_scale); if (L.d_v_scale) cudaFree(L.d_v_scale);
    }
    if (e->d_bert_word) cudaFree(e->d_bert_word); if (e->d_bert_pos) cudaFree(e->d_bert_pos);
    if (e->d_bert_type) cudaFree(e->d_bert_type);
    if (e->d_bert_emb_ln_w) cudaFree(e->d_bert_emb_ln_w); if (e->d_bert_emb_ln_b) cudaFree(e->d_bert_emb_ln_b);
    for (auto& BL : e->bert_layers) {
        BL.q.free_gpu(); BL.k.free_gpu(); BL.v.free_gpu(); BL.o.free_gpu(); BL.inter.free_gpu(); BL.out_proj.free_gpu();
        if (BL.d_attn_ln_w) cudaFree(BL.d_attn_ln_w); if (BL.d_attn_ln_b) cudaFree(BL.d_attn_ln_b);
        if (BL.d_out_ln_w) cudaFree(BL.d_out_ln_w); if (BL.d_out_ln_b) cudaFree(BL.d_out_ln_b);
    }
    for (auto& V : e->vis_layers) {
        V.q.free_gpu(); V.k.free_gpu(); V.v.free_gpu(); V.proj.free_gpu(); V.fc1.free_gpu(); V.up.free_gpu(); V.fc2.free_gpu();
        if (V.d_n1_w) cudaFree(V.d_n1_w); if (V.d_n1_b) cudaFree(V.d_n1_b);
        if (V.d_n2_w) cudaFree(V.d_n2_w); if (V.d_n2_b) cudaFree(V.d_n2_b);
    }
    cudaFree(e->d_tok_in); cudaFree(e->d_pos_dev); cudaFree(e->d_argmax);
    if (e->d_argmax_pairs) cudaFree(e->d_argmax_pairs);
    cudaFree(e->d_x); if (e->d_x_bf16) cudaFree(e->d_x_bf16); cudaFree(e->d_norm); cudaFree(e->d_q); cudaFree(e->d_k); cudaFree(e->d_v);
    cudaFree(e->d_agate); cudaFree(e->d_attn); cudaFree(e->d_o);
    cudaFree(e->d_gate); cudaFree(e->d_up); cudaFree(e->d_act); cudaFree(e->d_down);
    if (e->d_xhad) cudaFree(e->d_xhad);
    if (e->d_exl3_yh) cudaFree(e->d_exl3_yh);
    if (e->d_xq8) cudaFree(e->d_xq8);
    if (e->d_xsc) cudaFree(e->d_xsc);
    if (e->d_xsum) cudaFree(e->d_xsum);
    if (e->d_act_q8) cudaFree(e->d_act_q8);
    if (e->d_act_sc) cudaFree(e->d_act_sc);
    if (e->d_act_sum) cudaFree(e->d_act_sum);
    if (e->d_unit_norm) cudaFree(e->d_unit_norm);
    if (e->d_iq_grids) cudaFree(e->d_iq_grids);
    if (e->d_moe_grp_x) cudaFree(e->d_moe_grp_x);
    if (e->d_moe_grp_logits) cudaFree(e->d_moe_grp_logits);
    if (e->d_moe_grp_ids) cudaFree(e->d_moe_grp_ids);
    if (e->d_moe_grp_wts) cudaFree(e->d_moe_grp_wts);
    if (e->d_moe_grp_toks) cudaFree(e->d_moe_grp_toks);
    if (e->d_moe_grp_ewts) cudaFree(e->d_moe_grp_ewts);
    if (e->d_moe_act_tmp) cudaFree(e->d_moe_act_tmp);
    cudaFree(e->d_logits);
    if (e->d_moe_logits) cudaFree(e->d_moe_logits);
    if (e->d_moe_ids) cudaFree(e->d_moe_ids);
    if (e->d_moe_w) cudaFree(e->d_moe_w);
    cudaFree(e->d_bf16_x); cudaFree(e->d_bf16_w);
#ifdef BE_HAS_CUBLASLT
    e->fp8_pf.destroy();
    if (e->d_lt_ws) cudaFree(e->d_lt_ws);
    if (e->lt_handle) cublasLtDestroy(e->lt_handle);
#endif
#ifdef BE_HAS_BLACKWELL
    if (e->bw_ctx) { be_bw_ctx_destroy(e->bw_ctx); e->bw_ctx = nullptr; }
#endif
    e->ssd_flusher.stop_and_drain();
    if (e->has_ssd_cache) be_ssd_cache_free(&e->ssd_cache);
    for (int w = 0; w <= 16; ++w) {
        if (e->verify_graph_ready[w]) {
            cudaGraphExecDestroy(e->verify_execs[w]);
            cudaGraphDestroy(e->verify_graphs[w]);
            e->verify_graph_ready[w] = false;
        }
    }
    for (uint32_t s = 0u; s < be_engine::kMaxSlotGraphs; ++s) {
        if (e->slot_logits_graph_ready[s]) {
            cudaGraphExecDestroy(e->slot_logits_execs[s]);
            cudaGraphDestroy(e->slot_logits_graphs[s]);
            e->slot_logits_graph_ready[s] = false;
        }
        if (e->slot_greedy_graph_ready[s]) {
            cudaGraphExecDestroy(e->slot_greedy_execs[s]);
            cudaGraphDestroy(e->slot_greedy_graphs[s]);
            e->slot_greedy_graph_ready[s] = false;
        }
    }
    if (e->d_step_rec_snap) {
        cudaFree(e->d_step_rec_snap);
        e->d_step_rec_snap = nullptr;
        e->step_rec_snap_bytes = 0u;
    }
    if (e->h_tok_pin) cudaFreeHost(e->h_tok_pin);
    if (e->h_pos_pin) cudaFreeHost(e->h_pos_pin);
    if (e->h_out_pin) cudaFreeHost(e->h_out_pin);
    if (e->h_batch_tok_pin) { cudaFreeHost(e->h_batch_tok_pin); e->h_batch_tok_pin = nullptr; }
    if (e->h_batch_out_pin) { cudaFreeHost(e->h_batch_out_pin); e->h_batch_out_pin = nullptr; }
    if (e->d_batch_tok_in)  { cudaFree(e->d_batch_tok_in);      e->d_batch_tok_in  = nullptr; }
    if (e->d_logits_full_tp){ cudaFree(e->d_logits_full_tp);    e->d_logits_full_tp = nullptr; }
    if (e->h_strata_ids_pin){ cudaFreeHost(e->h_strata_ids_pin);e->h_strata_ids_pin = nullptr; }
    if (e->strata_pool)     { e->strata_pool->close(); e->strata_pool.reset(); }
    if (e->strata_swap_temp && !e->strata_swap_path.empty()) {
        ::unlink(e->strata_swap_path.c_str());
        e->strata_swap_path.clear();
        e->strata_swap_temp = false;
    }
#if defined(__CUDACC__)
    e->gpu_sampler.destroy();
    e->fast_sampler.destroy();
    e->cert_sampler.destroy();
    e->leviathan_mtp.destroy();
    e->gdn_wy64_sc.free_all();
#endif
    e->cert_head.destroy();
    e->df2.destroy();
    if (e->qwen4_rt)  { e->qwen4_rt->free_gpu();  delete e->qwen4_rt;  e->qwen4_rt  = nullptr; }
    if (e->hy41_rt)   { e->hy41_rt->free_gpu();   delete e->hy41_rt;   e->hy41_rt   = nullptr; }
    if (e->ling33_rt) { e->ling33_rt->free_gpu(); delete e->ling33_rt; e->ling33_rt = nullptr; }
    if (e->ds41_rt)   { e->ds41_rt->free_gpu();   delete e->ds41_rt;   e->ds41_rt   = nullptr; }
    if (e->glm54_rt)  { e->glm54_rt->free_gpu();  delete e->glm54_rt;  e->glm54_rt  = nullptr; }
    if (e->kimi31_rt)   { e->kimi31_rt->free_gpu();   delete e->kimi31_rt;   e->kimi31_rt   = nullptr; }
    if (e->mistral5_rt) { e->mistral5_rt->free_gpu(); delete e->mistral5_rt; e->mistral5_rt = nullptr; }
    if (e->inkling2_rt) { e->inkling2_rt->free_gpu(); delete e->inkling2_rt; e->inkling2_rt = nullptr; }
    if (e->roce) be_roce_close(e->roce);
    e->prof_destroy();
    cudaStreamDestroy(e->stream);
    delete e;
}

static inline uint32_t spark_frontier_max_batch_slots(const be_engine* e) noexcept {
    if (!e) return 0u;
    switch (e->frontier_kind) {
        case 0u:
            return be_engine::kMaxSparkBatchSlots;
        case 2u:
            if (e->hy41_rt && e->hy41_rt->loaded && e->hy41_rt->supports_multi_slot()) {
                return 16u;
            }
            return 1u;
        default:
            return 1u;
    }
}

extern "C" uint32_t be_engine_max_batch_slots(const be_engine_t *e) {
    if (!e) return 0u;
    const uint32_t cap = spark_frontier_max_batch_slots(e);
    return std::min<uint32_t>(std::max<uint32_t>(e->opts.max_batch_size, 1u), cap);
}

extern "C" int32_t be_engine_reset_state(be_engine_t *e) {
    if (!e) return BE_ERR_INVALID_ARG;
    for (auto& L : e->layers) {
        const uint32_t sc_s  = std::max<uint32_t>(L.sc_state_slots, 1u);
        const uint32_t gdn_s = std::max<uint32_t>(L.gdn_state_slots, 1u);
        if (L.d_sc_state && L.sc_k > 1u) {
            cudaMemsetAsync(L.d_sc_state, 0, static_cast<size_t>(sc_s) * e->info.hidden_size * (L.sc_k - 1u) * 4, e->stream);
        }
        if (L.d_gdn_conv_st && L.gdn_conv_k > 1u) {
            uint32_t cd = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
            cudaMemsetAsync(L.d_gdn_conv_st, 0, static_cast<size_t>(gdn_s) * cd * (L.gdn_conv_k - 1u) * 4, e->stream);
        }
        if (L.d_gdn_ssm_st) {
            cudaMemsetAsync(L.d_gdn_ssm_st, 0, static_cast<size_t>(gdn_s) * L.gdn_hv * L.gdn_dk * L.gdn_dv * 4, e->stream);
        }
    }
    if (e->df2.loaded) {
        e->df2.reset_kv();
        e->df2.reset_active_vocab();
    }
    if (e->qwen4_rt)  e->qwen4_rt->reset_state(e);
    if (e->hy41_rt)   e->hy41_rt->reset_state(e);
    if (e->ling33_rt) e->ling33_rt->reset_state(e);
    if (e->ds41_rt)   e->ds41_rt->reset_state(e);
    if (e->glm54_rt)  e->glm54_rt->reset_state(e);
    if (e->kimi31_rt)   e->kimi31_rt->reset_state(e);
    if (e->mistral5_rt) e->mistral5_rt->reset_state(e);
    if (e->inkling2_rt) e->inkling2_rt->reset_state(e);
    std::memset(e->slot_recurrent_pos, 0, sizeof(e->slot_recurrent_pos));
    e->df2_restored_pos = 0u;
    e->step_rec_snap_failed = false;
    e->step_frontier_checked = false;
    e->step_history.clear();
    cudaStreamSynchronize(e->stream);
    return BE_OK;
}

extern "C" int32_t be_engine_reset_slot_state(be_engine_t *e, uint32_t slot_idx) {
    if (!e || slot_idx >= be_engine_max_batch_slots(e)) {
        return BE_ERR_INVALID_ARG;
    }
    if (e->frontier_kind == 2u && e->hy41_rt && e->hy41_rt->supports_multi_slot() && e->opts.max_batch_size > 1u) {
        e->hy41_rt->reset_slot_state(slot_idx);
        e->slot_recurrent_pos[slot_idx] = 0u;
        return BE_OK;
    }
    if (e->opts.max_batch_size <= 1u || e->frontier_kind != 0u) {
        return be_engine_reset_state(e);
    }
    for (auto& L : e->layers) {
        if (L.d_sc_state && L.sc_k > 1u && slot_idx < L.sc_state_slots) {
            const size_t elems = static_cast<size_t>(e->info.hidden_size) * (L.sc_k - 1u);
            cudaMemsetAsync(L.d_sc_state + static_cast<size_t>(slot_idx) * elems, 0, elems * sizeof(float), e->stream);
        }
        if (L.d_gdn_conv_st && L.gdn_conv_k > 1u && slot_idx < L.gdn_state_slots) {
            const uint32_t cd = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
            const size_t elems = static_cast<size_t>(cd) * (L.gdn_conv_k - 1u);
            cudaMemsetAsync(L.d_gdn_conv_st + static_cast<size_t>(slot_idx) * elems, 0, elems * sizeof(float), e->stream);
        }
        if (L.d_gdn_ssm_st && slot_idx < L.gdn_state_slots) {
            const size_t elems = static_cast<size_t>(L.gdn_hv) * L.gdn_dk * L.gdn_dv;
            cudaMemsetAsync(L.d_gdn_ssm_st + static_cast<size_t>(slot_idx) * elems, 0, elems * sizeof(float), e->stream);
        }
    }
    e->slot_recurrent_pos[slot_idx] = 0u;
    if (slot_idx == 0u) {
        if (e->df2.loaded) {
            e->df2.reset_kv();
            e->df2.reset_active_vocab();
        }
        e->df2_restored_pos = 0u;
        e->step_history.clear();
    }
    cudaStreamSynchronize(e->stream);
    return BE_OK;
}

extern "C" void be_engine_set_cancel_callback(be_engine_t *e, be_cancel_cb_t cb, void *ctx) {
    if (!e) return;
    e->cancel_cb  = cb;
    e->cancel_ctx = ctx;
}

extern "C" uint64_t be_engine_slot_kv_bytes_for_tokens(const be_engine_t *e, uint32_t seq_len) {
    if (!e || e->opts.max_batch_size == 0u || e->opts.max_seq_len == 0u) return 0ULL;
    const uint32_t clamped = std::min<uint32_t>(seq_len, e->opts.max_seq_len);
    return (e->info.kv_bytes / e->opts.max_batch_size / e->opts.max_seq_len) * static_cast<uint64_t>(clamped);
}

extern "C" int32_t be_engine_get_strata_telemetry(const be_engine_t *e, be_strata_telemetry_v2_t *out_tel) {
    if (!e || !out_tel) return BE_ERR_INVALID_ARG;
    std::memset(out_tel, 0, sizeof(*out_tel));
#if defined(__CUDACC__)
    if (e->frontier_kind == 6u && e->kimi31_rt && e->kimi31_rt->fill_strata_telemetry(out_tel)) {
        return BE_OK;
    }
#endif
    if (!e->strata_offload_active || !e->strata_pool) return BE_OK;
    const auto st = e->strata_pool->telemetry();
    out_tel->vram_pool_bytes      = st.vram_pool_bytes;
    out_tel->staging_ring_bytes   = st.staging_ring_bytes;
    out_tel->ram_tier_bytes       = st.ram_tier_bytes;
    out_tel->lookups              = st.lookups;
    out_tel->vram_hits            = st.vram_hits;
    out_tel->prefetch_hits        = st.prefetch_hits;
    out_tel->nvme_misses          = st.nvme_misses;
    out_tel->nvme_read_bytes      = st.nvme_read_bytes;
    out_tel->l1_prefetches_enq    = st.l1_prefetches_enq;
    out_tel->l2_prefetches_enq    = st.l2_prefetches_enq;
    out_tel->prefill_warmed_slots = std::max<uint64_t>(st.prefill_warmed_slots, e->strata_prefill_warmed_total);
    out_tel->num_vram_slots       = st.num_vram_slots;
    out_tel->offload_active       = 1u;
    out_tel->read_amp             = st.read_amp;
    return BE_OK;
}

/* BERT / BGE Embedding Encoder */
extern "C" int32_t be_engine_embed(
    be_engine_t *e, const int32_t *token_ids, uint32_t seq_len,
    float *out_embed, uint32_t *out_dim, double *out_ms)
{
    if (!e || !e->is_bert || !token_ids || seq_len == 0 || seq_len > e->max_m || seq_len > e->opts.max_seq_len || seq_len > e->bert_max_pos || !out_embed) return BE_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < seq_len; ++i) {
        if (token_ids[i] < 0 || static_cast<uint32_t>(token_ids[i]) >= e->info.vocab_size) return BE_ERR_INVALID_ARG;
    }
    const uint32_t H = e->info.hidden_size, I = e->info.intermediate_size;
    const uint32_t nh = e->info.num_q_heads, hd = e->info.head_dim;

    auto t0 = std::chrono::steady_clock::now();
    cudaMemcpyAsync(e->d_tok_in, token_ids, seq_len * 4, cudaMemcpyHostToDevice, e->stream);
    k_eng_bert_embed<<<dim3((H + 255) / 256, seq_len), 256, 0, e->stream>>>(
        e->d_bert_word, e->d_bert_pos, e->d_bert_type, e->d_tok_in, e->d_x, seq_len, H);
    k_eng_layernorm_rows<<<seq_len, 256, 0, e->stream>>>(
        e->d_x, e->d_bert_emb_ln_w, e->d_bert_emb_ln_b, e->d_x, seq_len, H, e->rms_eps);

    for (auto& BL : e->bert_layers) {
        run_linear(e, BL.q, e->d_x, e->d_q, seq_len);
        run_linear(e, BL.k, e->d_x, e->d_k, seq_len);
        run_linear(e, BL.v, e->d_x, e->d_v, seq_len);
        k_spark_bidir_attn_f32<<<dim3(seq_len, nh), 32, 0, e->stream>>>(
            BidirAttnDesc{ e->d_q, e->d_k, e->d_v, e->d_attn, seq_len, nh, hd, 1.0f / sqrtf((float)hd) });
        run_linear(e, BL.o, e->d_attn, e->d_o, seq_len);
        k_eng_add_f32<<<static_cast<unsigned>((static_cast<size_t>(seq_len) * H + 255) / 256), 256, 0, e->stream>>>(e->d_o, e->d_x, static_cast<size_t>(seq_len) * H);
        k_eng_layernorm_rows<<<seq_len, 256, 0, e->stream>>>(e->d_o, BL.d_attn_ln_w, BL.d_attn_ln_b, e->d_x, seq_len, H, e->rms_eps);

        run_linear(e, BL.inter, e->d_x, e->d_gate, seq_len);
        k_eng_mlp_act_f32<<<static_cast<unsigned>((static_cast<size_t>(seq_len) * I + 255) / 256), 256, 0, e->stream>>>(e->d_gate, nullptr, e->d_act, static_cast<size_t>(seq_len) * I, 3u, 0.0f);
        run_linear(e, BL.out_proj, e->d_act, e->d_down, seq_len);
        k_eng_add_f32<<<static_cast<unsigned>((static_cast<size_t>(seq_len) * H + 255) / 256), 256, 0, e->stream>>>(e->d_down, e->d_x, static_cast<size_t>(seq_len) * H);
        k_eng_layernorm_rows<<<seq_len, 256, 0, e->stream>>>(e->d_down, BL.d_out_ln_w, BL.d_out_ln_b, e->d_x, seq_len, H, e->rms_eps);
    }

    cudaStreamSynchronize(e->stream);
    cudaMemcpy(out_embed, e->d_x, H * 4, cudaMemcpyDeviceToHost); /* CLS token (pos 0) */
    double norm = 0.0;
    for (uint32_t i = 0; i < H; ++i) norm += (double)out_embed[i] * (double)out_embed[i];
    norm = sqrt(norm);
    if (norm > 0.0) for (uint32_t i = 0; i < H; ++i) out_embed[i] = static_cast<float>((double)out_embed[i] / norm);
    auto t1 = std::chrono::steady_clock::now();
    if (out_dim) *out_dim = H;
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return BE_OK;
}

extern "C" int32_t be_engine_vision_forward(
    be_engine_t *e, const float *patch_feats, uint32_t num_patches,
    float *out_feats, uint32_t *out_dim, double *out_ms)
{
    if (!e || e->vis_layers.empty() || !patch_feats || num_patches == 0 || num_patches > e->max_m || !out_feats) return BE_ERR_INVALID_ARG;
    e->roce_fault = false;
    const uint32_t H = e->vis_hidden, I = e->vis_inter, nh = e->vis_heads, hd = e->vis_hd;
    const float eps = e->vis_norm_eps;
    auto t0 = std::chrono::steady_clock::now();
    if (!e->roce || e->opts.tp_world_size <= 1u || e->opts.tp_rank == 0u) {
        cudaMemcpyAsync(e->d_x, patch_feats, static_cast<size_t>(num_patches) * H * 4, cudaMemcpyHostToDevice, e->stream);
        for (auto& V : e->vis_layers) {
            if (V.n1_is_rms) {
                k_eng_rmsnorm_rows<<<num_patches, 256, 0, e->stream>>>(e->d_x, V.d_n1_w, e->d_norm, num_patches, H, eps, 0u);
            } else {
                k_eng_layernorm_rows<<<num_patches, 256, 0, e->stream>>>(e->d_x, V.d_n1_w, V.d_n1_b, e->d_norm, num_patches, H, eps);
            }
#ifdef BE_HAS_CUBLASLT
            e->fp8_pf.invalidate_x_cache();
#endif
            run_linear(e, V.q, e->d_norm, e->d_q, num_patches);
            run_linear(e, V.k, e->d_norm, e->d_k, num_patches);
            run_linear(e, V.v, e->d_norm, e->d_v, num_patches);
            k_spark_bidir_attn_f32<<<dim3(num_patches, nh), 32, 0, e->stream>>>(
                BidirAttnDesc{ e->d_q, e->d_k, e->d_v, e->d_attn, num_patches, nh, hd, 1.0f / sqrtf((float)hd) });
#ifdef BE_HAS_CUBLASLT
            e->fp8_pf.invalidate_x_cache();
#endif
            run_linear(e, V.proj, e->d_attn, e->d_o, num_patches);
            k_eng_add_f32<<<static_cast<unsigned>((static_cast<size_t>(num_patches) * H + 255) / 256), 256, 0, e->stream>>>(e->d_x, e->d_o, static_cast<size_t>(num_patches) * H);

            if (V.n2_is_rms) {
                k_eng_rmsnorm_rows<<<num_patches, 256, 0, e->stream>>>(e->d_x, V.d_n2_w, e->d_norm, num_patches, H, eps, 0u);
            } else {
                k_eng_layernorm_rows<<<num_patches, 256, 0, e->stream>>>(e->d_x, V.d_n2_w, V.d_n2_b, e->d_norm, num_patches, H, eps);
            }
#ifdef BE_HAS_CUBLASLT
            e->fp8_pf.invalidate_x_cache();
#endif
            if (V.is_swiglu) {
                run_linear(e, V.fc1, e->d_norm, e->d_gate, num_patches);
                run_linear(e, V.up,  e->d_norm, e->d_up,   num_patches);
                k_eng_mlp_act_f32<<<static_cast<unsigned>((static_cast<size_t>(num_patches) * I + 255) / 256), 256, 0, e->stream>>>(e->d_gate, e->d_up, e->d_act, static_cast<size_t>(num_patches) * I, 0u, 0.0f);
            } else {
                run_linear(e, V.fc1, e->d_norm, e->d_gate, num_patches);
                k_eng_mlp_act_f32<<<static_cast<unsigned>((static_cast<size_t>(num_patches) * I + 255) / 256), 256, 0, e->stream>>>(e->d_gate, nullptr, e->d_act, static_cast<size_t>(num_patches) * I, 3u, 0.0f);
            }
#ifdef BE_HAS_CUBLASLT
            e->fp8_pf.invalidate_x_cache();
#endif
            run_linear(e, V.fc2, e->d_act, e->d_down, num_patches);
            k_eng_add_f32<<<static_cast<unsigned>((static_cast<size_t>(num_patches) * H + 255) / 256), 256, 0, e->stream>>>(e->d_x, e->d_down, static_cast<size_t>(num_patches) * H);
        }
    }
    if (e->roce && e->opts.tp_world_size > 1u) {
        check_roce_rc(e, be_roce_broadcast_bytes(
            e->roce, e->d_x, static_cast<size_t>(num_patches) * H * sizeof(float), 0u, e->stream), "vision_bcast");
    }
    cudaStreamSynchronize(e->stream);
    if (!check_roce_synced(e, "vision_sync")) return BE_ERR_COMM_FAILED;
    cudaMemcpyAsync(out_feats, e->d_x, static_cast<size_t>(num_patches) * H * 4, cudaMemcpyDeviceToHost, e->stream);
    cudaStreamSynchronize(e->stream);
    auto t1 = std::chrono::steady_clock::now();
    if (out_dim) *out_dim = H;
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return BE_OK;
}

extern "C" int32_t be_engine_forward_logits(
    be_engine_t *e, const int32_t *token_ids, uint32_t seq_len, uint32_t start_pos, float *out_logits_f32)
{
    if (!e || e->is_bert || !token_ids || seq_len == 0 || seq_len > e->max_m ||
        start_pos >= e->opts.max_seq_len || seq_len > e->opts.max_seq_len - start_pos || !out_logits_f32) {
        return BE_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0; i < seq_len; ++i) {
        if (token_ids[i] < 0 || static_cast<uint32_t>(token_ids[i]) >= e->info.vocab_size) return BE_ERR_INVALID_ARG;
    }
    e->roce_fault = false;
    if (!check_roce_synced(e, "forward_logits_entry")) return BE_ERR_COMM_FAILED;
    cudaMemcpyAsync(e->d_tok_in, token_ids, seq_len * 4, cudaMemcpyHostToDevice, e->stream);
    // The short list finds the best token without computing the other logits.
    const bool short_list = e->cert_head_ready;
    e->cert_head_ready = false;
    e->need_all_logits = true;
    const bool ran = forward_causal_internal(e, e->d_tok_in, seq_len, start_pos, nullptr, 0u, true, false, token_ids);
    e->cert_head_ready = short_list;
    e->need_all_logits = false;
    if (!ran || e->roce_fault) return BE_ERR_COMM_FAILED;
    cudaStreamSynchronize(e->stream);
    if (!check_roce_synced(e, "forward_logits_sync")) return BE_ERR_COMM_FAILED;
    if (e->lm_head_sharded_b16 && e->opts.tp_world_size > 1u) {
        // Each rank has every tp_world_size-th block of 16 logits. Put them in place and add the ranks up.
        std::vector<float> part(e->lm_head.N), all(e->info.vocab_size, 0.0f);
        cudaMemcpyAsync(part.data(), e->d_logits, part.size() * 4, cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        for (uint32_t r = 0; r < part.size(); ++r) {
            all[(((r >> 4u) * e->opts.tp_world_size + e->opts.tp_rank) << 4u) + (r & 15u)] = part[r];
        }
        cudaMemcpyAsync(e->d_logits, all.data(), all.size() * 4, cudaMemcpyHostToDevice, e->stream);
        if (!e->roce || be_roce_allreduce_f32(e->roce, e->d_logits, all.size(), e->stream) != BE_OK) return BE_ERR_COMM_FAILED;
        cudaStreamSynchronize(e->stream);
        if (!check_roce_synced(e, "forward_logits_ar_sync")) return BE_ERR_COMM_FAILED;
    }
    cudaMemcpyAsync(out_logits_f32, e->d_logits, e->info.vocab_size * 4, cudaMemcpyDeviceToHost, e->stream);
    cudaStreamSynchronize(e->stream);
    return BE_OK;
}

/* Terminal-Wait 4K-Aligned O_DIRECT SSD KV + Hybrid/Frontier State Prefix Cache Save / Restore */
struct SsdKvHeader {
    uint32_t magic;         /* 0x42454B33u = BEK3 (pure KV), 0x42454B34u = BEK4 (KV + hybrid/frontier state tail) */
    uint32_t kv_mode;
    uint32_t num_layers;
    uint32_t seq_len;
    uint64_t payload_bytes; /* KV bytes + state_bytes */
    uint64_t model;
    uint64_t tokens;
    uint64_t tokens_hi;
    uint64_t checksum;
    uint64_t checksum2;
    uint64_t kv_bytes;      /* exact KV section bytes (0 in legacy BEK3 => payload_bytes) */
    uint64_t state_bytes;   /* exact hybrid/frontier recurrent/conv/SWA/MLA state tail bytes */
    uint32_t frontier_kind;
    uint32_t flags;
    uint8_t  pad[4096 - 88];
};
static_assert(sizeof(SsdKvHeader) == 4096);

/* Chained Incremental Row-Delta / 4K-Delta Prefix Envelope stored in e->ssd_cache & delta sidecars. */
struct SparkPrefixDeltaHdr {
    uint32_t magic;            /* 0x42454B44u = "BEKD" */
    uint32_t version;          /* 1 */
    uint32_t base_seq;         /* 0 for base anchor, or parent_seq < full_seq for incremental delta */
    uint32_t full_seq;         /* total logical prefix tokens = base_seq + delta_rows */
    uint64_t parent_key;       /* 0 if base_seq == 0, else ssd_cache key of [0..base_seq) */
    uint64_t parent_tok_lo;    /* 128-bit token hash of [0..base_seq) for cryptographic chain verification */
    uint64_t parent_tok_hi;
    uint64_t kv_delta_bytes;   /* byte length of KV rows [base_seq .. full_seq) */
    uint64_t state_tail_bytes; /* byte length of hybrid/frontier recurrent/conv/SWA/MLA state at full_seq */
    uint64_t state_sum_lo;
    uint64_t state_sum_hi;
    uint32_t frontier_kind;
    uint32_t flags;            /* bit 0: has unslicable recurrent/circular-ring state */
};
static_assert(sizeof(SparkPrefixDeltaHdr) == 80u);

static inline bool spark_check_bf16_finite(const uint16_t* p, size_t n) noexcept {
    if (!p) return n == 0u;
    for (size_t i = 0u; i < n; ++i) {
        if ((p[i] & 0x7F80u) == 0x7F80u) return false;
    }
    return true;
}

static bool spark_has_recurrent_or_frontier_state(const be_engine* e) noexcept {
    if (!e) return false;
    if (e->frontier_kind != 0u) return true;
    for (const auto& L : e->layers) {
        if (L.kind == LAYER_SHORTCONV || L.kind == LAYER_GDN) return true;
    }
    return false;
}

static bool spark_has_swa_window_exceeded(const be_engine* e, uint32_t seq) noexcept {
    if (!e) return false;
    for (const auto& L : e->layers) {
        if (L.is_sliding && L.window > 0u && seq > L.window) return true;
    }
    return false;
}

static void prefix_slice_layout(const be_engine* e, uint32_t* out_blocks, size_t* out_data, size_t* out_scales) {
    const size_t kvh = e->kv_heads_loc, hd = e->info.head_dim, gph = hd >> 5u;
    const size_t data = kvh * (e->opts.kv_mode == BE_KV_FP8_DEFAULT ? hd :
                              e->opts.kv_mode == BE_KV_BF16 ? hd * 2 : gph * 16);
    const size_t scales = e->opts.kv_mode == BE_KV_BF16 ? 0 : kvh * gph * 4;
    uint32_t attn_layers = 0u;
    for (const auto& L : e->layers) {
        if ((L.kind == LAYER_ATTN || L.kind == LAYER_MLA) && L.d_k_cache && L.d_v_cache) {
            ++attn_layers;
        }
    }
    if (out_blocks) *out_blocks = attn_layers * std::max<uint32_t>(e->num_loops, 1u);
    if (out_data)   *out_data   = data;
    if (out_scales) *out_scales = scales;
}

static size_t prefix_bytes(const be_engine* e, uint32_t seq) {
    if (!e || !e->prefix_model || !seq || seq > e->opts.max_seq_len) return 0;
    if (e->frontier_kind != 0u) return 0;
    return (e->info.kv_bytes / std::max<uint32_t>(e->opts.max_batch_size, 1u) / e->opts.max_seq_len) * seq;
}

static bool spark_validate_kv_range_finite(
    const be_engine* e, uint32_t row_count, const uint8_t* host) noexcept
{
    if (!e || !host || row_count == 0u) return row_count == 0u;
    uint32_t blocks = 0u;
    size_t data = 0u, scales = 0u;
    prefix_slice_layout(e, &blocks, &data, &scales);
    const uint8_t* scan = host;
    for (uint32_t b = 0u; b < blocks; ++b) {
        if (e->opts.kv_mode == BE_KV_BF16 && data > 0u) {
            const size_t n16 = (static_cast<size_t>(row_count) * data) / sizeof(uint16_t);
            if (!spark_check_bf16_finite(reinterpret_cast<const uint16_t*>(scan), n16)) return false;
            scan += static_cast<size_t>(row_count) * data;
            if (!spark_check_bf16_finite(reinterpret_cast<const uint16_t*>(scan), n16)) return false;
            scan += static_cast<size_t>(row_count) * data;
        } else {
            scan += 2ULL * static_cast<size_t>(row_count) * data;
        }
        if (scales > 0u) {
            const size_t nf = (static_cast<size_t>(row_count) * scales) / sizeof(float);
            if (!be_ssd_check_f32_finite(reinterpret_cast<const float*>(scan), nf)) return false;
            scan += static_cast<size_t>(row_count) * scales;
            if (!be_ssd_check_f32_finite(reinterpret_cast<const float*>(scan), nf)) return false;
            scan += static_cast<size_t>(row_count) * scales;
        }
    }
    return true;
}

static bool copy_prefix_range_slot_enqueue(
    be_engine* e, uint32_t slot, uint32_t row_start, uint32_t row_count,
    uint8_t* host, bool restore, cudaStream_t copy_stream)
{
    if (!e || slot >= be_engine_max_batch_slots(e)) return false;
    if (row_count == 0u) return true;
    if (!host || row_start >= e->opts.max_seq_len || row_count > e->opts.max_seq_len - row_start) return false;

    size_t data = 0u, scales = 0u;
    prefix_slice_layout(e, nullptr, &data, &scales);
    if (restore && !spark_validate_kv_range_finite(e, row_count, host)) {
        /* Post-load NaN/Inf quarantine before touching GPU KV buffers! */
        return false;
    }

    uint8_t* cur = host;
    const uint32_t nloops = std::max<uint32_t>(e->num_loops, 1u);
    for (auto& L : e->layers) {
        if ((L.kind != LAYER_ATTN && L.kind != LAYER_MLA) || !L.d_k_cache || !L.d_v_cache) continue;
        for (uint32_t loop = 0; loop < nloops; ++loop) {
            const size_t offset = (static_cast<size_t>(loop) * e->opts.max_batch_size + slot) * e->opts.max_seq_len + row_start;
            auto copy = [&](void* base, size_t stride) {
                if (!stride) return true;
                if (!base) return false;
                uint8_t* dev = static_cast<uint8_t*>(base) + offset * stride;
                const size_t bytes = static_cast<size_t>(row_count) * stride;
                auto rc = restore ? cudaMemcpyAsync(dev, cur, bytes, cudaMemcpyHostToDevice, copy_stream)
                                  : cudaMemcpyAsync(cur, dev, bytes, cudaMemcpyDeviceToHost, copy_stream);
                cur += bytes;
                return rc == cudaSuccess;
            };
            if (!copy(L.d_k_cache, data) || !copy(L.d_v_cache, data) ||
                !copy(L.d_k_scale, scales) || !copy(L.d_v_scale, scales)) return false;
        }
    }
    return true;
}

static bool copy_prefix_range_slot(
    be_engine* e, uint32_t slot, uint32_t row_start, uint32_t row_count, uint8_t* host, bool restore)
{
    if (!copy_prefix_range_slot_enqueue(e, slot, row_start, row_count, host, restore, e ? e->stream : cudaStream_t{}) ||
        cudaStreamSynchronize(e->stream) != cudaSuccess) {
        if (restore) (void)be_engine_reset_slot_state(e, slot);
        return false;
    }
    if (!restore && !spark_validate_kv_range_finite(e, row_count, host)) {
        /* Pre-save NaN/Inf quarantine: never persist poisoned GPU KV rows to SSD! */
        return false;
    }
    return true;
}

static bool copy_prefix(be_engine* e, uint32_t seq, uint8_t* host, bool restore) {
    return copy_prefix_range_slot(e, 0u, 0u, seq, host, restore);
}

/* Exact Hybrid (`ShortConv` / `GDN`) & Frontier (`Qwen4`..`Kimi31`) State Tail Serializer + Restorer
 * with fail-closed `attn_offset == recurrent_offset` verification, SWA circular-ring overwrite guard,
 * and pre-save / post-load NaN/Inf quarantine. */
static size_t spark_state_tail_bytes(const be_engine* e, uint32_t seq_len) {
    if (!e || seq_len == 0u || seq_len > e->opts.max_seq_len) return 0u;
    if (e->frontier_kind == 0u) {
        size_t total = 0u;
        for (const auto& L : e->layers) {
            if (L.kind == LAYER_SHORTCONV && L.d_sc_state && L.sc_k > 1u) {
                total += static_cast<size_t>(e->info.hidden_size) * (L.sc_k - 1u) * sizeof(float);
            } else if (L.kind == LAYER_GDN && L.d_gdn_ssm_st) {
                const uint32_t cdim = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
                if (L.d_gdn_conv_st && L.gdn_conv_k > 1u) {
                    total += static_cast<size_t>(cdim) * (L.gdn_conv_k - 1u) * sizeof(float);
                }
                total += static_cast<size_t>(L.gdn_hv) * L.gdn_dk * L.gdn_dv * sizeof(float);
            }
        }
        return total;
    }
#if defined(__CUDACC__)
    size_t total = 0u;
    if (e->frontier_kind == 1u && e->qwen4_rt && e->qwen4_rt->loaded) {
        const auto* rt = e->qwen4_rt;
        const size_t gdn_cb = static_cast<size_t>(rt->gdn_conv_dim) * (rt->gdn_conv_k - 1u) * sizeof(float);
        const size_t gdn_sb = static_cast<size_t>(rt->gdn_hv) * rt->gdn_dk * rt->gdn_dv * sizeof(float);
        const size_t kvh = rt->Hkv_loc, hd = rt->Hd, gph = hd >> 5u;
        const size_t kv_d = kvh * (e->opts.kv_mode == BE_KV_FP8_DEFAULT ? hd : (e->opts.kv_mode == BE_KV_BF16 ? hd * 2u : gph * 16u));
        const size_t kv_s = (e->opts.kv_mode == BE_KV_BF16) ? 0u : (kvh * gph * sizeof(float));
        // The indexer pools complete blocks only. Raw keys cover the remainder.
        const uint32_t idx_blks = seq_len / rt->idx_block_size;
        for (const auto& L : rt->layers) {
            if (!L.is_qsa) {
                if (L.d_gdn_conv_st) total += gdn_cb;
                if (L.d_gdn_ssm_st)  total += gdn_sb;
            } else {
                if (L.d_k_cache) total += static_cast<size_t>(seq_len) * kv_d;
                if (L.d_v_cache) total += static_cast<size_t>(seq_len) * kv_d;
                if (L.d_k_scale) total += static_cast<size_t>(seq_len) * kv_s;
                if (L.d_v_scale) total += static_cast<size_t>(seq_len) * kv_s;
                if (L.d_idx_k_cache_f32) total += static_cast<size_t>(seq_len) * rt->idx_hd * sizeof(float);
                total += sizeof(uint32_t);
                if (L.d_idx_k_pool) total += static_cast<size_t>(idx_blks) * rt->idx_hd * sizeof(float);
            }
        }
        if (rt->ple.active) {
            total += sizeof(rt->ple.hist);
            if (rt->ple.d_conv_st) {
                total += static_cast<size_t>(rt->ple.conv_k - 1u) * rt->ple.ngram_size * rt->hc_flat * sizeof(float);
            }
        }
        total += sizeof(uint32_t) * 2u;
        if (rt->d_last_h4) total += static_cast<size_t>(rt->hc_flat) * sizeof(float);
    } else if (e->frontier_kind == 2u && e->hy41_rt) {
        namespace hy = bloodengine::spark::hy41;
        const auto* rt = e->hy41_rt;
        const size_t elem_b = (rt->kv_mode == hy::kKvModeFp8G32) ? 1ULL : sizeof(__nv_bfloat16);
        total += sizeof(uint32_t) * 5u + static_cast<size_t>(seq_len) * sizeof(int32_t);
        for (const auto& L : rt->layers) {
            const uint32_t rows = (L.kv_ring_cap > 0u && L.kv_ring_cap < L.kv_row_cap)
                ? L.kv_ring_cap : std::min<uint32_t>(seq_len, L.kv_row_cap);
            if (L.d_ckv_cache) total += static_cast<size_t>(rows) * hy::kKvLoraRank * elem_b;
            if (L.d_kpe_cache) total += static_cast<size_t>(rows) * hy::kQkRopeDim * elem_b;
            if (L.d_ckv_scale) total += static_cast<size_t>(rows) * 16ULL * sizeof(float);
            if (L.d_kpe_scale) total += static_cast<size_t>(rows) * 2ULL * sizeof(float);
            if (L.d_k_tok_cache) total += static_cast<size_t>(seq_len) * hy::kIdxHeadDim * sizeof(float);
            // Only complete groups are pooled. The raw keys above cover a partial group.
            if (L.d_k_grp_cache) total += static_cast<size_t>(std::min<uint32_t>(seq_len / hy::kIdxCompress, L.max_groups)) * hy::kIdxHeadDim * sizeof(float);
        }
    } else if (e->frontier_kind == 3u && e->ling33_rt && e->ling33_rt->loaded) {
        using namespace bloodengine::spark::ling33;
        const auto* rt = e->ling33_rt;
        const size_t conv_b = 3ULL * rt->dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(rt->H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        const size_t stg_b  = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
        const uint32_t blks = (seq_len + kCsaBlockSize - 1u) / kCsaBlockSize;
        for (const auto& L : rt->layers) {
            if (!L.is_mla) {
                if (L.d_q_conv_st) total += conv_b;
                if (L.d_k_conv_st) total += conv_b;
                if (L.d_v_conv_st) total += conv_b;
                if (L.d_ssm_st)    total += ssm_b;
            } else {
                if (rt->use_bf16_kv && L.d_c_kv_bf16) total += static_cast<size_t>(seq_len) * 512ULL * sizeof(__nv_bfloat16);
                if (!rt->use_bf16_kv && L.d_c_kv_fp8) total += static_cast<size_t>(seq_len) * 512ULL;
                if (!rt->use_bf16_kv && L.d_c_kv_scale) total += static_cast<size_t>(seq_len) * 16ULL * sizeof(float);
                if (L.d_k_pe_bf16) total += static_cast<size_t>(seq_len) * 64ULL * sizeof(__nv_bfloat16);
                if (L.has_indexer) {
                    if (L.d_csa_k_blk)    total += static_cast<size_t>(blks) * kCsaIdxDim * sizeof(float);
                    if (L.d_csa_k_stage)  total += stg_b;
                    if (L.d_csa_kg_stage) total += stg_b;
                }
            }
        }
    } else if (e->frontier_kind == 4u && e->ds41_rt && e->ds41_rt->loaded) {
        using namespace bloodengine::spark::ds41;
        const auto* rt = e->ds41_rt;
        total += sizeof(int32_t) * 3u;
        for (int s = 0; s < kNumKvSources; ++s) {
            const auto& kp = rt->kv_pools[s];
            const uint32_t max_rows = std::min<uint32_t>(seq_len, kp.cap);
            total += sizeof(uint32_t) * 2u;
            if (kp.d_carry_ckv)   total += static_cast<size_t>(kHeadDim) * sizeof(float);
            if (kp.d_carry_cgate) total += static_cast<size_t>(kHeadDim) * sizeof(float);
            if (kp.d_carry_pos)   total += sizeof(int32_t);
            if (kp.d_kv_bf16)     total += static_cast<size_t>(max_rows) * 1024ULL;
            if (kp.d_kv_fp4)      total += static_cast<size_t>(max_rows) * 288ULL;
            if (kp.d_kv_int4)     total += static_cast<size_t>(max_rows) * 288ULL;
            if (kp.d_ik_bf16)     total += static_cast<size_t>(max_rows) * 256ULL;
            if (kp.d_ik_fp4)      total += static_cast<size_t>(max_rows) * 68ULL;
        }
        const size_t swa_b = static_cast<size_t>(kSwaWindow) * rt->head_dim * sizeof(__nv_bfloat16);
        for (const auto& L : rt->layers) {
            if (L.d_swa_ring) total += swa_b;
        }
    } else if (e->frontier_kind == 5u && e->glm54_rt && e->glm54_rt->loaded) {
        using namespace bloodengine::spark::glm54;
        const auto* rt = e->glm54_rt;
        const size_t swa_b = static_cast<size_t>(kLoopSwaRingCap) * kKvCompDim * sizeof(__nv_bfloat16);
        for (const auto& L : rt->layers) {
            if (L.d_kv_main) total += static_cast<size_t>(seq_len) * kKvCompDim * sizeof(__nv_bfloat16);
            if (L.d_kv_main_c_int4) total += static_cast<size_t>(seq_len) * 288ULL;
            if (L.d_kv_main_kpe_bf16) total += static_cast<size_t>(seq_len) * 64ULL * sizeof(uint16_t);
            if (L.d_idx_k_cache) total += static_cast<size_t>(seq_len) * 128ULL * sizeof(__nv_bfloat16);
            if (L.d_kv_swa) total += swa_b;
        }
    } else if (e->frontier_kind == 6u && e->kimi31_rt && e->kimi31_rt->loaded) {
        using namespace bloodengine::spark::kimi31;
        const auto* rt = e->kimi31_rt;
        const size_t conv_b = 3ULL * rt->dim_loc * sizeof(float);
        const size_t ssm_b  = static_cast<size_t>(rt->H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
        for (const auto& L : rt->layers) {
            if (!L.is_dsa) {
                if (L.d_q_conv_st) total += conv_b;
                if (L.d_k_conv_st) total += conv_b;
                if (L.d_v_conv_st) total += conv_b;
                if (L.d_ssm_st)    total += ssm_b;
            } else {
                if (rt->use_bf16_kv && L.d_c_kv_bf16) total += static_cast<size_t>(seq_len) * 512ULL * sizeof(__nv_bfloat16);
                if (!rt->use_bf16_kv && L.d_c_kv_fp8) total += static_cast<size_t>(seq_len) * 512ULL;
                if (!rt->use_bf16_kv && L.d_c_kv_scale) total += static_cast<size_t>(seq_len) * 16ULL * sizeof(float);
                if (L.d_k_pe_bf16) total += static_cast<size_t>(seq_len) * 64ULL * sizeof(__nv_bfloat16);
                if (L.d_idx_k_bf16) total += static_cast<size_t>(seq_len) * 128ULL * sizeof(__nv_bfloat16);
                if (L.d_idx_k_fp8)  total += static_cast<size_t>(seq_len) * 128ULL;
                if (L.d_idx_k_fp8_sc) total += static_cast<size_t>(seq_len) * sizeof(float);
            }
        }
    } else if (e->frontier_kind == 7u && e->mistral5_rt && e->mistral5_rt->loaded) {
        const auto* rt = e->mistral5_rt;
        const uint32_t n_grp = (rt->head_dim + 31u) >> 5u;
        for (const auto& nd : rt->nodes) {
            if (nd.kind == bloodengine::spark::mistral5_rt::M5_NODE_LINEAR_ATTN) {
                const uint32_t km1 = (nd.lin_conv_k > 1u) ? (nd.lin_conv_k - 1u) : 1u;
                const size_t q_cb = static_cast<size_t>(nd.lin_hk_loc) * nd.lin_dk * km1 * sizeof(float);
                const size_t k_cb = q_cb * nd.lin_num_householder;
                const size_t v_cb = static_cast<size_t>(nd.lin_hv_loc) * nd.lin_num_householder * nd.lin_dv * km1 * sizeof(float);
                const size_t sb   = static_cast<size_t>(nd.lin_hv_loc) * nd.lin_dk * nd.lin_dv * sizeof(float);
                if (nd.d_q_conv_st) total += q_cb;
                if (nd.d_k_conv_st) total += k_cb;
                if (nd.d_v_conv_st) total += v_cb;
                if (nd.d_ssm_st)    total += sb;
            } else if (nd.kind == bloodengine::spark::mistral5_rt::M5_NODE_SPARSE_ATTN) {
                if (rt->use_bf16_kv) {
                    if (nd.d_k_bf16) total += static_cast<size_t>(seq_len) * rt->n_kv_heads * rt->head_dim * sizeof(__nv_bfloat16);
                    if (nd.d_v_bf16) total += static_cast<size_t>(seq_len) * rt->n_kv_heads * rt->head_dim * sizeof(__nv_bfloat16);
                } else {
                    if (nd.d_k_fp8) total += static_cast<size_t>(seq_len) * rt->n_kv_heads * rt->head_dim;
                    if (nd.d_k_sc)  total += static_cast<size_t>(seq_len) * rt->n_kv_heads * n_grp * sizeof(float);
                    if (nd.d_v_fp8) total += static_cast<size_t>(seq_len) * rt->n_kv_heads * rt->head_dim;
                    if (nd.d_v_sc)  total += static_cast<size_t>(seq_len) * rt->n_kv_heads * n_grp * sizeof(float);
                }
                if (nd.d_idx_k_fp8) total += static_cast<size_t>(seq_len) * rt->dsa_head_dim;
                if (nd.d_idx_k_sc)  total += static_cast<size_t>(seq_len) * sizeof(float);
            }
        }
    } else if (e->frontier_kind == 8u && e->inkling2_rt && e->inkling2_rt->loaded) {
        const auto* rt = e->inkling2_rt;
        const uint32_t n_grp = (rt->HD + 31u) >> 5u;
        const uint32_t kv_dim = rt->H_kv * rt->HD;
        for (const auto& V : rt->visits) {
            const uint32_t rows = (V.ring_mask != 0u) ? V.kv_cap : std::min<uint32_t>(seq_len, V.kv_cap);
            if (rt->use_bf16_kv) {
                if (V.d_k_bf16) total += static_cast<size_t>(rows) * kv_dim * sizeof(__nv_bfloat16);
                if (V.d_v_bf16) total += static_cast<size_t>(rows) * kv_dim * sizeof(__nv_bfloat16);
            } else {
                if (V.d_k_fp8) total += static_cast<size_t>(rows) * kv_dim;
                if (V.d_k_sc)  total += static_cast<size_t>(rows) * rt->H_kv * n_grp * sizeof(float);
                if (V.d_v_fp8) total += static_cast<size_t>(rows) * kv_dim;
                if (V.d_v_sc)  total += static_cast<size_t>(rows) * rt->H_kv * n_grp * sizeof(float);
            }
        }
        if (rt->d_conv_slab) total += rt->conv_slab_elems * sizeof(float);
    }
    return total;
#else
    return 0u;
#endif
}

static bool spark_copy_state_tail(
    be_engine* e, uint32_t slot, uint32_t seq_len, uint8_t* host, size_t cap, bool restore)
{
    if (!e || slot >= be_engine::kMaxSparkBatchSlots) return false;
    const size_t need = spark_state_tail_bytes(e, seq_len);
    if (need == 0u) return !spark_has_recurrent_or_frontier_state(e);
    if (!host || cap < need) return false;

    /* Fail-closed `attn_offset == recurrent_offset` & SWA circular-ring overwrite guard on SAVE: */
    if (!restore && e->slot_recurrent_pos[slot] != seq_len) {
        return false;
    }

    struct F32Span { size_t off; size_t count; };
    struct Bf16Span { size_t off; size_t count; };
    std::vector<F32Span> f32_spans;
    std::vector<Bf16Span> bf16_spans;
    size_t cur_off = 0u;

    auto xfer_dev = [&](void* dev, size_t bytes, bool is_f32, bool is_bf16) -> bool {
        if (bytes == 0u) return true;
        if (!dev || cur_off + bytes > cap) return false;
        if (is_f32)  f32_spans.push_back(F32Span{cur_off, bytes / sizeof(float)});
        if (is_bf16) bf16_spans.push_back(Bf16Span{cur_off, bytes / sizeof(uint16_t)});
        if (restore) {
            if (is_f32 && !be_ssd_check_f32_finite(reinterpret_cast<const float*>(host + cur_off), bytes / sizeof(float))) return false;
            if (is_bf16 && !spark_check_bf16_finite(reinterpret_cast<const uint16_t*>(host + cur_off), bytes / sizeof(uint16_t))) return false;
            if (cudaMemcpyAsync(dev, host + cur_off, bytes, cudaMemcpyHostToDevice, e->stream) != cudaSuccess) return false;
        } else {
            if (cudaMemcpyAsync(host + cur_off, dev, bytes, cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) return false;
        }
        cur_off += bytes;
        return true;
    };
    auto xfer_pod = [&](void* pod, size_t bytes) -> bool {
        if (bytes == 0u) return true;
        if (!pod || cur_off + bytes > cap) return false;
        if (restore) std::memcpy(pod, host + cur_off, bytes);
        else         std::memcpy(host + cur_off, pod, bytes);
        cur_off += bytes;
        return true;
    };

    if (e->frontier_kind == 0u) {
        const uint32_t H = e->info.hidden_size;
        for (auto& L : e->layers) {
            if (L.kind == LAYER_SHORTCONV && L.d_sc_state && L.sc_k > 1u) {
                const size_t elems = static_cast<size_t>(H) * (L.sc_k - 1u);
                const uint32_t si = (slot < L.sc_state_slots) ? slot : 0u;
                if (!xfer_dev(L.d_sc_state + static_cast<size_t>(si) * elems, elems * sizeof(float), true, false)) return false;
            } else if (L.kind == LAYER_GDN && L.d_gdn_ssm_st) {
                const uint32_t cdim = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
                const uint32_t si = (slot < L.gdn_state_slots) ? slot : 0u;
                if (L.d_gdn_conv_st && L.gdn_conv_k > 1u) {
                    const size_t ce = static_cast<size_t>(cdim) * (L.gdn_conv_k - 1u);
                    if (!xfer_dev(L.d_gdn_conv_st + static_cast<size_t>(si) * ce, ce * sizeof(float), true, false)) return false;
                }
                const size_t se = static_cast<size_t>(L.gdn_hv) * L.gdn_dk * L.gdn_dv;
                if (!xfer_dev(L.d_gdn_ssm_st + static_cast<size_t>(si) * se, se * sizeof(float), true, false)) return false;
            }
        }
    } else {
#if defined(__CUDACC__)
        if (slot != 0u) return false;
        if (e->frontier_kind == 1u && e->qwen4_rt && e->qwen4_rt->loaded) {
            auto* rt = e->qwen4_rt;
            if (!restore && rt->ple.active) rt->ple.sync_hist_from_gpu(e->stream);
            const size_t gdn_cb = static_cast<size_t>(rt->gdn_conv_dim) * (rt->gdn_conv_k - 1u) * sizeof(float);
            const size_t gdn_sb = static_cast<size_t>(rt->gdn_hv) * rt->gdn_dk * rt->gdn_dv * sizeof(float);
            const size_t kvh = rt->Hkv_loc, hd = rt->Hd, gph = hd >> 5u;
            const size_t kv_d = kvh * (e->opts.kv_mode == BE_KV_FP8_DEFAULT ? hd : (e->opts.kv_mode == BE_KV_BF16 ? hd * 2u : gph * 16u));
            const size_t kv_s = (e->opts.kv_mode == BE_KV_BF16) ? 0u : (kvh * gph * sizeof(float));
            const uint32_t idx_blks = seq_len / rt->idx_block_size;
            const bool kv_bf16 = (e->opts.kv_mode == BE_KV_BF16);
            for (auto& L : rt->layers) {
                if (!L.is_qsa) {
                    if (L.d_gdn_conv_st && !xfer_dev(L.d_gdn_conv_st, gdn_cb, true, false)) return false;
                    if (L.d_gdn_ssm_st  && !xfer_dev(L.d_gdn_ssm_st,  gdn_sb, true, false)) return false;
                } else {
                    if (L.d_k_cache && !xfer_dev(L.d_k_cache, static_cast<size_t>(seq_len) * kv_d, false, kv_bf16)) return false;
                    if (L.d_v_cache && !xfer_dev(L.d_v_cache, static_cast<size_t>(seq_len) * kv_d, false, kv_bf16)) return false;
                    if (L.d_k_scale && !xfer_dev(L.d_k_scale, static_cast<size_t>(seq_len) * kv_s, true, false)) return false;
                    if (L.d_v_scale && !xfer_dev(L.d_v_scale, static_cast<size_t>(seq_len) * kv_s, true, false)) return false;
                    if (L.d_idx_k_cache_f32 && !xfer_dev(L.d_idx_k_cache_f32, static_cast<size_t>(seq_len) * rt->idx_hd * sizeof(float), true, false)) return false;
                    if (!xfer_pod(&L.idx_pooled_done, sizeof(uint32_t))) return false;
                    if (restore && L.idx_pooled_done > idx_blks) return false;
                    if (L.d_idx_k_pool && !xfer_dev(L.d_idx_k_pool, static_cast<size_t>(idx_blks) * rt->idx_hd * sizeof(float), true, false)) return false;
                }
            }
            if (rt->ple.active) {
                if (!xfer_pod(&rt->ple.hist, sizeof(rt->ple.hist))) return false;
                if (rt->ple.d_conv_st) {
                    const size_t ple_cb = static_cast<size_t>(rt->ple.conv_k - 1u) * rt->ple.ngram_size * rt->hc_flat * sizeof(float);
                    if (!xfer_dev(rt->ple.d_conv_st, ple_cb, true, false)) return false;
                }
                if (restore) rt->ple.sync_hist_to_gpu(e->stream);
            }
            uint32_t has_h4 = rt->has_prev_h4 ? 1u : 0u;
            if (!xfer_pod(&rt->last_h4_pos, sizeof(uint32_t)) || !xfer_pod(&has_h4, sizeof(uint32_t))) return false;
            if (restore) {
                rt->has_prev_h4 = (has_h4 != 0u);
                rt->mtp.kv_len = 0u;
                rt->mtp.engaged = false;
            }
            if (rt->d_last_h4 && !xfer_dev(rt->d_last_h4, static_cast<size_t>(rt->hc_flat) * sizeof(float), true, false)) return false;
        } else if (e->frontier_kind == 2u && e->hy41_rt) {
            namespace hy = bloodengine::spark::hy41;
            auto* rt = e->hy41_rt;
            /* SWA circular-ring overwrite guard on Hy4.1 ring layers! */
            // DFly normally rolls back at the next forward. A save can come first.
            // The slot check above already requires the exact committed position.
            if (!restore && rt->last_seq_len > seq_len) rt->rollback_if_needed(e, seq_len);
            if (!restore && rt->last_seq_len != seq_len) return false;
            const size_t elem_b = (rt->kv_mode == hy::kKvModeFp8G32) ? 1ULL : sizeof(__nv_bfloat16);
            const bool is_bf16 = (elem_b == 2ULL);
            uint32_t hist_n = restore ? 0u : std::min<uint32_t>(static_cast<uint32_t>(rt->eng_tok_history.size()), seq_len);
            if (!xfer_pod(&rt->last_fwd_start_pos, 4) || !xfer_pod(&rt->last_fwd_M, 4) ||
                !xfer_pod(&rt->last_h_pos, 4) || !xfer_pod(&rt->last_seq_len, 4) ||
                !xfer_pod(&hist_n, 4)) return false;
            if (hist_n > seq_len) return false;
            if (restore) rt->eng_tok_history.assign(seq_len, 0);
            std::vector<int32_t> tmp_h(seq_len, 0);
            if (!restore) {
                for (uint32_t i = 0u; i < hist_n; ++i) tmp_h[i] = rt->eng_tok_history[i];
            }
            if (!xfer_pod(tmp_h.data(), static_cast<size_t>(seq_len) * sizeof(int32_t))) return false;
            if (restore) {
                rt->eng_tok_history.assign(tmp_h.begin(), tmp_h.begin() + hist_n);
                rt->dfly.sam.reset();
                rt->dfly.sam.sync(rt->eng_tok_history, rt->eng_tok_history.size());
            }
            for (auto& L : rt->layers) {
                const uint32_t rows = (L.kv_ring_cap > 0u && L.kv_ring_cap < L.kv_row_cap)
                    ? L.kv_ring_cap : std::min<uint32_t>(seq_len, L.kv_row_cap);
                if (L.d_ckv_cache && !xfer_dev(L.d_ckv_cache, static_cast<size_t>(rows) * hy::kKvLoraRank * elem_b, false, is_bf16)) return false;
                if (L.d_kpe_cache && !xfer_dev(L.d_kpe_cache, static_cast<size_t>(rows) * hy::kQkRopeDim * elem_b, false, is_bf16)) return false;
                if (L.d_ckv_scale && !xfer_dev(L.d_ckv_scale, static_cast<size_t>(rows) * 16ULL * sizeof(float), true, false)) return false;
                if (L.d_kpe_scale && !xfer_dev(L.d_kpe_scale, static_cast<size_t>(rows) * 2ULL * sizeof(float), true, false)) return false;
                if (L.d_k_tok_cache && !xfer_dev(L.d_k_tok_cache, static_cast<size_t>(seq_len) * hy::kIdxHeadDim * sizeof(float), true, false)) return false;
                if (L.d_k_grp_cache && !xfer_dev(L.d_k_grp_cache, static_cast<size_t>(std::min<uint32_t>(seq_len / hy::kIdxCompress, L.max_groups)) * hy::kIdxHeadDim * sizeof(float), true, false)) return false;
            }
        } else if (e->frontier_kind == 3u && e->ling33_rt && e->ling33_rt->loaded) {
            using namespace bloodengine::spark::ling33;
            auto* rt = e->ling33_rt;
            const size_t conv_b = 3ULL * rt->dim_loc * sizeof(float);
            const size_t ssm_b  = static_cast<size_t>(rt->H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
            const size_t stg_b  = static_cast<size_t>(kCsaBlockSize) * kCsaIdxDim * sizeof(float);
            const uint32_t blks = (seq_len + kCsaBlockSize - 1u) / kCsaBlockSize;
            if (restore) rt->second_bank = false;
            for (auto& L : rt->layers) {
                if (!L.is_mla) {
                    if (L.d_q_conv_st && !xfer_dev(L.d_q_conv_st, conv_b, true, false)) return false;
                    if (L.d_k_conv_st && !xfer_dev(L.d_k_conv_st, conv_b, true, false)) return false;
                    if (L.d_v_conv_st && !xfer_dev(L.d_v_conv_st, conv_b, true, false)) return false;
                    float* ssm = rt->second_bank ? L.d_ssm_snap : L.d_ssm_st;
                    if (ssm && !xfer_dev(ssm, ssm_b, true, false)) return false;
                } else {
                    if (rt->use_bf16_kv && L.d_c_kv_bf16 && !xfer_dev(L.d_c_kv_bf16, static_cast<size_t>(seq_len) * 512ULL * 2ULL, false, true)) return false;
                    if (!rt->use_bf16_kv && L.d_c_kv_fp8 && !xfer_dev(L.d_c_kv_fp8, static_cast<size_t>(seq_len) * 512ULL, false, false)) return false;
                    if (!rt->use_bf16_kv && L.d_c_kv_scale && !xfer_dev(L.d_c_kv_scale, static_cast<size_t>(seq_len) * 16ULL * 4ULL, true, false)) return false;
                    if (L.d_k_pe_bf16 && !xfer_dev(L.d_k_pe_bf16, static_cast<size_t>(seq_len) * 64ULL * 2ULL, false, true)) return false;
                    if (L.has_indexer) {
                        if (L.d_csa_k_blk    && !xfer_dev(L.d_csa_k_blk,    static_cast<size_t>(blks) * kCsaIdxDim * 4ULL, true, false)) return false;
                        if (L.d_csa_k_stage  && !xfer_dev(L.d_csa_k_stage,  stg_b, true, false)) return false;
                        if (L.d_csa_kg_stage && !xfer_dev(L.d_csa_kg_stage, stg_b, true, false)) return false;
                    }
                }
            }
            if (restore) { rt->dsp_kv_len = 0u; rt->last_tap_M = 0u; }
        } else if (e->frontier_kind == 4u && e->ds41_rt && e->ds41_rt->loaded) {
            using namespace bloodengine::spark::ds41;
            auto* rt = e->ds41_rt;
            if (!xfer_pod(rt->engram_hist_prev3, sizeof(int32_t) * 3u)) return false;
            for (int s = 0; s < kNumKvSources; ++s) {
                auto& kp = rt->kv_pools[s];
                const uint32_t max_rows = std::min<uint32_t>(seq_len, kp.cap);
                if (!xfer_pod(&kp.comp_len, 4) || !xfer_pod(&kp.has_carry, 4)) return false;
                if (restore && kp.comp_len > max_rows) return false;
                if (kp.d_carry_ckv   && !xfer_dev(kp.d_carry_ckv,   static_cast<size_t>(kHeadDim) * 4ULL, true, false)) return false;
                if (kp.d_carry_cgate && !xfer_dev(kp.d_carry_cgate, static_cast<size_t>(kHeadDim) * 4ULL, true, false)) return false;
                if (kp.d_carry_pos   && !xfer_dev(kp.d_carry_pos,   sizeof(int32_t), false, false)) return false;
                if (kp.d_kv_bf16     && !xfer_dev(kp.d_kv_bf16,     static_cast<size_t>(max_rows) * 1024ULL, false, true)) return false;
                if (kp.d_kv_fp4      && !xfer_dev(kp.d_kv_fp4,      static_cast<size_t>(max_rows) * 288ULL, false, false)) return false;
                if (kp.d_kv_int4     && !xfer_dev(kp.d_kv_int4,     static_cast<size_t>(max_rows) * 288ULL, false, false)) return false;
                if (kp.d_ik_bf16     && !xfer_dev(kp.d_ik_bf16,     static_cast<size_t>(max_rows) * 256ULL, false, true)) return false;
                if (kp.d_ik_fp4      && !xfer_dev(kp.d_ik_fp4,      static_cast<size_t>(max_rows) * 68ULL, false, false)) return false;
            }
            const size_t swa_b = static_cast<size_t>(kSwaWindow) * rt->head_dim * sizeof(__nv_bfloat16);
            for (auto& L : rt->layers) {
                if (L.d_swa_ring && !xfer_dev(L.d_swa_ring, swa_b, false, true)) return false;
            }
            if (restore && rt->dspark_loaded) { rt->dsp_win_last_pos = -1; rt->dsp_win_valid = 0; }
        } else if (e->frontier_kind == 5u && e->glm54_rt && e->glm54_rt->loaded) {
            using namespace bloodengine::spark::glm54;
            auto* rt = e->glm54_rt;
            const size_t swa_b = static_cast<size_t>(kLoopSwaRingCap) * kKvCompDim * sizeof(__nv_bfloat16);
            for (auto& L : rt->layers) {
                if (L.d_kv_main && !xfer_dev(L.d_kv_main, static_cast<size_t>(seq_len) * kKvCompDim * 2ULL, false, true)) return false;
                if (L.d_kv_main_c_int4 && !xfer_dev(L.d_kv_main_c_int4, static_cast<size_t>(seq_len) * 288ULL, false, false)) return false;
                if (L.d_kv_main_kpe_bf16 && !xfer_dev(L.d_kv_main_kpe_bf16, static_cast<size_t>(seq_len) * 64ULL * 2ULL, false, true)) return false;
                if (L.d_idx_k_cache && !xfer_dev(L.d_idx_k_cache, static_cast<size_t>(seq_len) * 128ULL * 2ULL, false, true)) return false;
                if (L.d_kv_swa && !xfer_dev(L.d_kv_swa, swa_b, false, true)) return false;
            }
            if (restore && rt->df2_loaded) { rt->df2_kv_len = 0u; rt->df2_last_tap_rows = 0u; }
        } else if (e->frontier_kind == 6u && e->kimi31_rt && e->kimi31_rt->loaded) {
            using namespace bloodengine::spark::kimi31;
            auto* rt = e->kimi31_rt;
            const size_t conv_b = 3ULL * rt->dim_loc * sizeof(float);
            const size_t ssm_b  = static_cast<size_t>(rt->H_loc) * kKdaHeadDim * kKdaHeadDim * sizeof(float);
            for (auto& L : rt->layers) {
                if (!L.is_dsa) {
                    if (L.d_q_conv_st && !xfer_dev(L.d_q_conv_st, conv_b, true, false)) return false;
                    if (L.d_k_conv_st && !xfer_dev(L.d_k_conv_st, conv_b, true, false)) return false;
                    if (L.d_v_conv_st && !xfer_dev(L.d_v_conv_st, conv_b, true, false)) return false;
                    if (L.d_ssm_st    && !xfer_dev(L.d_ssm_st,    ssm_b,  true, false)) return false;
                } else {
                    if (rt->use_bf16_kv && L.d_c_kv_bf16 && !xfer_dev(L.d_c_kv_bf16, static_cast<size_t>(seq_len) * 512ULL * 2ULL, false, true)) return false;
                    if (!rt->use_bf16_kv && L.d_c_kv_fp8 && !xfer_dev(L.d_c_kv_fp8, static_cast<size_t>(seq_len) * 512ULL, false, false)) return false;
                    if (!rt->use_bf16_kv && L.d_c_kv_scale && !xfer_dev(L.d_c_kv_scale, static_cast<size_t>(seq_len) * 16ULL * 4ULL, true, false)) return false;
                    if (L.d_k_pe_bf16 && !xfer_dev(L.d_k_pe_bf16, static_cast<size_t>(seq_len) * 64ULL * 2ULL, false, true)) return false;
                    if (L.d_idx_k_bf16 && !xfer_dev(L.d_idx_k_bf16, static_cast<size_t>(seq_len) * 128ULL * 2ULL, false, true)) return false;
                    if (L.d_idx_k_fp8  && !xfer_dev(L.d_idx_k_fp8,  static_cast<size_t>(seq_len) * 128ULL, false, false)) return false;
                    if (L.d_idx_k_fp8_sc && !xfer_dev(L.d_idx_k_fp8_sc, static_cast<size_t>(seq_len) * 4ULL, true, false)) return false;
                }
            }
            if (restore) { rt->df2_kv_len = 0u; rt->df2_last_tap_M = 0u; }
        } else if (e->frontier_kind == 7u && e->mistral5_rt && e->mistral5_rt->loaded) {
            auto* rt = e->mistral5_rt;
            const uint32_t n_grp = (rt->head_dim + 31u) >> 5u;
            for (auto& nd : rt->nodes) {
                if (nd.kind == bloodengine::spark::mistral5_rt::M5_NODE_LINEAR_ATTN) {
                    const uint32_t km1 = (nd.lin_conv_k > 1u) ? (nd.lin_conv_k - 1u) : 1u;
                    const size_t q_cb = static_cast<size_t>(nd.lin_hk_loc) * nd.lin_dk * km1 * sizeof(float);
                    const size_t k_cb = q_cb * nd.lin_num_householder;
                    const size_t v_cb = static_cast<size_t>(nd.lin_hv_loc) * nd.lin_num_householder * nd.lin_dv * km1 * sizeof(float);
                    const size_t sb   = static_cast<size_t>(nd.lin_hv_loc) * nd.lin_dk * nd.lin_dv * sizeof(float);
                    if (nd.d_q_conv_st && !xfer_dev(nd.d_q_conv_st, q_cb, true, false)) return false;
                    if (nd.d_k_conv_st && !xfer_dev(nd.d_k_conv_st, k_cb, true, false)) return false;
                    if (nd.d_v_conv_st && !xfer_dev(nd.d_v_conv_st, v_cb, true, false)) return false;
                    if (nd.d_ssm_st    && !xfer_dev(nd.d_ssm_st,    sb,   true, false)) return false;
                } else if (nd.kind == bloodengine::spark::mistral5_rt::M5_NODE_SPARSE_ATTN) {
                    if (rt->use_bf16_kv) {
                        const size_t kb = static_cast<size_t>(seq_len) * rt->n_kv_heads * rt->head_dim * sizeof(__nv_bfloat16);
                        if (nd.d_k_bf16 && !xfer_dev(nd.d_k_bf16, kb, false, true)) return false;
                        if (nd.d_v_bf16 && !xfer_dev(nd.d_v_bf16, kb, false, true)) return false;
                    } else {
                        const size_t kb = static_cast<size_t>(seq_len) * rt->n_kv_heads * rt->head_dim;
                        const size_t sb = static_cast<size_t>(seq_len) * rt->n_kv_heads * n_grp * sizeof(float);
                        if (nd.d_k_fp8 && !xfer_dev(nd.d_k_fp8, kb, false, false)) return false;
                        if (nd.d_k_sc  && !xfer_dev(nd.d_k_sc,  sb, true,  false)) return false;
                        if (nd.d_v_fp8 && !xfer_dev(nd.d_v_fp8, kb, false, false)) return false;
                        if (nd.d_v_sc  && !xfer_dev(nd.d_v_sc,  sb, true,  false)) return false;
                    }
                    if (nd.d_idx_k_fp8 && !xfer_dev(nd.d_idx_k_fp8, static_cast<size_t>(seq_len) * rt->dsa_head_dim, false, false)) return false;
                    if (nd.d_idx_k_sc  && !xfer_dev(nd.d_idx_k_sc,  static_cast<size_t>(seq_len) * sizeof(float),    true,  false)) return false;
                }
            }
            if (restore) { rt->has_last_h = false; }
        } else if (e->frontier_kind == 8u && e->inkling2_rt && e->inkling2_rt->loaded) {
            auto* rt = e->inkling2_rt;
            const uint32_t n_grp  = (rt->HD + 31u) >> 5u;
            const uint32_t kv_dim = rt->H_kv * rt->HD;
            for (auto& V : rt->visits) {
                const uint32_t rows = (V.ring_mask != 0u) ? V.kv_cap : std::min<uint32_t>(seq_len, V.kv_cap);
                if (rt->use_bf16_kv) {
                    const size_t kb = static_cast<size_t>(rows) * kv_dim * sizeof(__nv_bfloat16);
                    if (V.d_k_bf16 && !xfer_dev(V.d_k_bf16, kb, false, true)) return false;
                    if (V.d_v_bf16 && !xfer_dev(V.d_v_bf16, kb, false, true)) return false;
                } else {
                    const size_t kb = static_cast<size_t>(rows) * kv_dim;
                    const size_t sb = static_cast<size_t>(rows) * rt->H_kv * n_grp * sizeof(float);
                    if (V.d_k_fp8 && !xfer_dev(V.d_k_fp8, kb, false, false)) return false;
                    if (V.d_k_sc  && !xfer_dev(V.d_k_sc,  sb, true,  false)) return false;
                    if (V.d_v_fp8 && !xfer_dev(V.d_v_fp8, kb, false, false)) return false;
                    if (V.d_v_sc  && !xfer_dev(V.d_v_sc,  sb, true,  false)) return false;
                }
            }
            if (rt->d_conv_slab && !xfer_dev(rt->d_conv_slab, rt->conv_slab_elems * sizeof(float), true, false)) return false;
            if (restore) { rt->mtp_ctx_len = 0u; }
        }
#else
        return false;
#endif
    }

    if (cur_off != need || cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
    if (!restore) {
        /* Pre-save NaN/Inf quarantine across all serialized FP32 & BF16 recurrent/frontier state buffers! */
        for (const auto& sp : f32_spans) {
            if (!be_ssd_check_f32_finite(reinterpret_cast<const float*>(host + sp.off), sp.count)) return false;
        }
        for (const auto& sp : bf16_spans) {
            if (!spark_check_bf16_finite(reinterpret_cast<const uint16_t*>(host + sp.off), sp.count)) return false;
        }
    } else {
        e->slot_recurrent_pos[slot] = seq_len;
    }
    return true;
}

// A late check or copy can fail after earlier layers have already changed.
// Reset just this slot and finish queued copies before releasing the host buffer.
static bool spark_restore_state_tail(
    be_engine* e, uint32_t slot, uint32_t seq, uint8_t* host, size_t bytes)
{
    if (spark_copy_state_tail(e, slot, seq, host, bytes, true)) return true;
    (void)be_engine_reset_slot_state(e, slot);
    return false;
}

/* Atomic 4K-aligned `.tmp` + `rename` writer (eliminates torn `O_TRUNC` overwrites). */
static bool spark_write_file_atomic_4k(const char* final_path, const void* buf_4k, size_t aligned_bytes) {
    if (!final_path || !final_path[0] || !buf_4k || aligned_bytes == 0u || (aligned_bytes & 4095ULL) != 0ULL) {
        return false;
    }
    static std::atomic<uint64_t> g_tmp_seq{0u};
    const std::string tmp_path = std::string(final_path) + ".tmp." +
        std::to_string(static_cast<unsigned long long>(::getpid())) + "." +
        std::to_string(static_cast<unsigned long long>(++g_tmp_seq));
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (fd < 0) fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t done = 0u;
    while (done < aligned_bytes) {
        ssize_t n = ::write(fd, static_cast<const uint8_t*>(buf_4k) + done, aligned_bytes - done);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            return false;
        }
        done += static_cast<size_t>(n);
    }
    (void)::fsync(fd);
    ::close(fd);
    if (::rename(tmp_path.c_str(), final_path) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

static int32_t save_prefix(be_engine* e, const char* path, uint32_t seq_len, double* out_ms,
                           const int32_t* prompt) {
    if (!e || !path || seq_len == 0 || seq_len > e->opts.max_seq_len) return BE_ERR_INVALID_ARG;
    if (!e->prefix_model) return BE_ERR_UNAVAILABLE;
    auto t0 = std::chrono::steady_clock::now();
    const bool has_rec = spark_has_recurrent_or_frontier_state(e);
    if (has_rec && e->slot_recurrent_pos[0] != seq_len) {
        /* Fail-closed `attn_offset == recurrent_offset` verification! */
        return BE_ERR_UNAVAILABLE;
    }
    const size_t kv_pay = prefix_bytes(e, seq_len);
    const size_t st_pay = has_rec ? spark_state_tail_bytes(e, seq_len) : 0u;
    const size_t pay    = kv_pay + st_pay;
    if (!pay) return BE_ERR_UNAVAILABLE;
    const size_t tot_aligned = 4096 + be_ssd_align_up(pay);

    void* buf = nullptr;
    if (posix_memalign(&buf, 4096, tot_aligned) != 0) return BE_ERR_ALLOC_FAILED;
    memset(buf, 0, tot_aligned);
    SsdKvHeader* hdr = static_cast<SsdKvHeader*>(buf);
    hdr->magic = has_rec ? 0x42454B34u : 0x42454B33u; /* BEK3 pure-KV, BEK4 KV + recurrent/frontier tail */
    hdr->kv_mode = e->opts.kv_mode;
    hdr->num_layers = e->info.num_layers;
    hdr->seq_len = seq_len;
    hdr->payload_bytes = pay;
    hdr->model = e->prefix_model;
    hdr->kv_bytes = kv_pay;
    hdr->state_bytes = st_pay;
    hdr->frontier_kind = e->frontier_kind;
    hdr->flags = has_rec ? 1u : 0u;
    if (prompt) {
        be_ssd_hash_tokens_128(prompt, seq_len, e->prefix_model, &hdr->tokens, &hdr->tokens_hi);
    } else {
        hdr->tokens = 0;
        hdr->tokens_hi = 0;
    }
    uint8_t* payload = static_cast<uint8_t*>(buf) + sizeof(*hdr);
    if (kv_pay > 0u && !copy_prefix(e, seq_len, payload, false)) {
        free(buf);
        return BE_ERR_IO_FAILED;
    }
    if (has_rec && !spark_copy_state_tail(e, 0u, seq_len, payload + kv_pay, st_pay, false)) {
        free(buf);
        return BE_ERR_IO_FAILED;
    }
    hdr->checksum  = be_ssd_fnv1a_64(payload, pay);
    hdr->checksum2 = be_ssd_mix_64(payload, pay);
    if (!spark_write_file_atomic_4k(path, buf, tot_aligned)) {
        free(buf);
        return BE_ERR_IO_FAILED;
    }
    free(buf);
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return BE_OK;
}

extern "C" int32_t be_engine_save_kv_ssd(be_engine_t *e, const char *path, uint32_t seq_len, double *out_ms) {
    return save_prefix(e, path, seq_len, out_ms, nullptr);
}

static int32_t load_prefix(be_engine* e, const char* path, uint32_t* out_seq_len, double* out_ms,
                           const int32_t* prompt, uint32_t prompt_len) {
    if (!e || !path || !out_seq_len) return BE_ERR_INVALID_ARG;
    *out_seq_len = 0;
    if (!e->prefix_model) return BE_ERR_UNAVAILABLE;
    auto t0 = std::chrono::steady_clock::now();
    struct stat st{};
    if (stat(path, &st) != 0 || st.st_size < 4096) return BE_ERR_IO_FAILED;
    size_t sz = static_cast<size_t>(st.st_size);
    const size_t max_pay = prefix_bytes(e, e->opts.max_seq_len) + spark_state_tail_bytes(e, e->opts.max_seq_len);
    if (sz % 4096 || sz > 4096 + be_ssd_align_up(max_pay))
        return BE_ERR_IO_FAILED;
    void* buf = nullptr;
    if (posix_memalign(&buf, 4096, sz) != 0) return BE_ERR_ALLOC_FAILED;
    if (!read_file_slice_dio(path, 0, buf, sz, true)) { free(buf); return BE_ERR_IO_FAILED; }
    const SsdKvHeader* hdr = static_cast<const SsdKvHeader*>(buf);
    const uint32_t seq_len = hdr->seq_len;
    const bool has_rec = spark_has_recurrent_or_frontier_state(e);
    const uint32_t want_magic = has_rec ? 0x42454B34u : 0x42454B33u;
    const size_t kv_pay = prefix_bytes(e, seq_len);
    const size_t st_pay = has_rec ? spark_state_tail_bytes(e, seq_len) : 0u;
    const size_t pay    = kv_pay + st_pay;
    uint64_t exp_tok_lo = 0, exp_tok_hi = 0;
    if (prompt && seq_len < prompt_len) {
        be_ssd_hash_tokens_128(prompt, seq_len, e->prefix_model, &exp_tok_lo, &exp_tok_hi);
    }
    if (hdr->magic != want_magic || hdr->model != e->prefix_model ||
        hdr->kv_mode != e->opts.kv_mode || hdr->num_layers != e->info.num_layers ||
        !pay || hdr->payload_bytes != pay || sz != 4096 + be_ssd_align_up(pay) ||
        (has_rec && (hdr->kv_bytes != kv_pay || hdr->state_bytes != st_pay || hdr->frontier_kind != e->frontier_kind)) ||
        (prompt && ((!hdr->tokens && !hdr->tokens_hi) || seq_len >= prompt_len ||
                    hdr->tokens != exp_tok_lo || hdr->tokens_hi != exp_tok_hi))) {
        free(buf); return BE_ERR_ABI_MISMATCH;
    }
    uint8_t* payload = static_cast<uint8_t*>(buf) + sizeof(*hdr);
    if (hdr->checksum != be_ssd_fnv1a_64(payload, pay) ||
        hdr->checksum2 != be_ssd_mix_64(payload, pay)) {
        free(buf); return BE_ERR_IO_FAILED;
    }
    if ((kv_pay > 0u && !copy_prefix(e, seq_len, payload, true)) ||
        (has_rec && !spark_restore_state_tail(e, 0u, seq_len, payload + kv_pay, st_pay))) {
        /* Quarantine poisoned snapshot file containing NaN/Inf on disk! */
        ::unlink(path);
        free(buf);
        return BE_ERR_IO_FAILED;
    }
    free(buf);
    *out_seq_len = seq_len;
    auto t1 = std::chrono::steady_clock::now();
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return BE_OK;
}

extern "C" int32_t be_engine_load_kv_ssd(be_engine_t *e, const char *path, uint32_t *out_seq_len, double *out_ms) {
    return load_prefix(e, path, out_seq_len, out_ms, nullptr, 0);
}

/* Default BE_DF2_PREFIX ON whenever e->df2 drafter is loaded (disable explicitly via BE_DF2_PREFIX=0). */
static bool spark_df2_prefix_enabled(const be_engine* e = nullptr) {
    const char* v = std::getenv("BE_DF2_PREFIX");
    if (v && v[0] != '\0') {
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "no") != 0;
    }
#if defined(__CUDACC__)
    return e && e->df2.loaded;
#else
    (void)e;
    return false;
#endif
}

/* Companion DFlash2 circular-ring KV prefix cache (gated off by default behind BE_DF2_PREFIX=1).
 * Restores full drafter KV window after SSD prefix restore; falls back cleanly to relative kv_len=0 re-anchor when absent. */
struct Df2PrefixHeader {
    uint32_t magic;          /* 0x42454431u = "BED1" */
    uint32_t num_layers;
    uint32_t kv_heads_loc;
    uint32_t head_dim;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t seq_len;        /* logical kv_len restored (matches target start_pos) */
    uint32_t rows_saved;     /* df2_prefix_rows(seq_len) */
    uint64_t payload_bytes;
    uint64_t model;          /* target prefix_model (checkpoint + TP rank/world_size) */
    uint64_t df2_sig;        /* drafter checkpoint, geometry and TP split */
    uint64_t tokens;         /* 128-bit prefix token hash matching SsdKvHeader */
    uint64_t tokens_hi;
    uint64_t checksum;
    uint64_t checksum2;
    uint8_t  pad[4096 - 88];
};
static_assert(sizeof(Df2PrefixHeader) == 4096);

static uint64_t df2_prefix_sig(const bloodengine::spark::dflash2::SparkDFlash2Drafter& df2) {
    uint32_t rope_bits = 0u;
    memcpy(&rope_bits, &df2.rope_theta, sizeof(rope_bits));
    const uint64_t meta[] = {
        df2.checkpoint,
        df2.weight_bytes,
        df2.num_layers,
        df2.hidden_size,
        df2.kv_heads_loc,
        df2.head_dim,
        df2.kv_cap,
        df2.sliding_window,
        df2.tp_rank,
        df2.tp_ws,
        static_cast<uint64_t>(static_cast<uint32_t>(df2.mask_token_id)),
        rope_bits,
    };
    return be_ssd_fnv1a_64(meta, sizeof(meta));
}

// The prompt's last token is always run again, so the drafter looks at window - 1 saved positions.
// Older ring rows can hold another request's data and are left out.
static uint32_t df2_prefix_rows(const bloodengine::spark::dflash2::SparkDFlash2Drafter& df2, uint32_t seq) {
    return df2.sliding_window ? std::min(seq, df2.sliding_window - 1u) : 0u;
}

static size_t df2_prefix_bytes(const be_engine* e, uint32_t seq) {
    if (!e || !e->prefix_model || !e->df2.loaded || !e->df2.checkpoint || seq == 0u || seq > e->opts.max_seq_len) return 0;
    const auto& df2 = e->df2;
    if (df2.num_layers == 0u || df2.kv_heads_loc == 0u || df2.head_dim == 0u ||
        df2.kv_cap == 0u || df2.kv_cap < df2.sliding_window || df2.layers.size() != df2.num_layers) {
        return 0;
    }
    const uint32_t rows = df2_prefix_rows(df2, seq);
    return static_cast<size_t>(df2.num_layers) * 2u * static_cast<size_t>(df2.kv_heads_loc)
         * static_cast<size_t>(rows) * static_cast<size_t>(df2.head_dim) * sizeof(__nv_bfloat16);
}

static bool copy_df2_prefix_enqueue(
    be_engine* e, uint32_t seq, uint8_t* host, bool restore, cudaStream_t copy_stream)
{
    if (!e || !host || !e->df2.loaded || seq == 0u) return false;
    auto& df2 = e->df2;
    if (df2.layers.size() != df2.num_layers || df2.kv_heads_loc == 0u || df2.head_dim == 0u || df2.kv_cap == 0u) {
        return false;
    }
    const uint32_t rows = df2_prefix_rows(df2, seq);
    const uint32_t first = (seq - rows) % df2.kv_cap;
    const uint32_t part[2] = { std::min(rows, df2.kv_cap - first), rows - std::min(rows, df2.kv_cap - first) };
    const size_t row_bytes = static_cast<size_t>(df2.head_dim) * sizeof(__nv_bfloat16);
    const size_t head_stride = static_cast<size_t>(df2.kv_cap) * row_bytes;
    for (auto& L : df2.layers) {
        if (!L.d_k_cache || !L.d_v_cache) return false;
        auto xfer = [&](void* base) {
            uint8_t* dev = static_cast<uint8_t*>(base);
            for (uint32_t kh = 0u; kh < df2.kv_heads_loc; ++kh) {
                for (uint32_t i = 0u; i < 2u; ++i) {
                    if (!part[i]) continue;
                    uint8_t* at = dev + static_cast<size_t>(kh) * head_stride + (i ? 0u : first * row_bytes);
                    const size_t n = part[i] * row_bytes;
                    if ((restore ? cudaMemcpyAsync(at, host, n, cudaMemcpyHostToDevice, copy_stream)
                                 : cudaMemcpyAsync(host, at, n, cudaMemcpyDeviceToHost, copy_stream)) != cudaSuccess) return false;
                    host += n;
                }
            }
            return true;
        };
        if (!xfer(L.d_k_cache) || !xfer(L.d_v_cache)) return false;
    }
    return true;
}

static bool copy_df2_prefix(be_engine* e, uint32_t seq, uint8_t* host, bool restore) {
    if (!copy_df2_prefix_enqueue(e, seq, host, restore, e ? e->stream : cudaStream_t{})) return false;
    return cudaStreamSynchronize(e->stream) == cudaSuccess;
}

static int32_t save_df2_prefix_file(be_engine* e, const char* path, uint32_t seq_len, double* out_ms,
                                    const int32_t* prompt) {
    if (!e || !path || !prompt || seq_len == 0u || seq_len > e->opts.max_seq_len) return BE_ERR_INVALID_ARG;
    auto t0 = std::chrono::steady_clock::now();
    const size_t pay = df2_prefix_bytes(e, seq_len);
    if (!pay) return BE_ERR_UNAVAILABLE;
    const size_t tot_aligned = 4096 + be_ssd_align_up(pay);
    void* buf = nullptr;
    if (posix_memalign(&buf, 4096, tot_aligned) != 0) return BE_ERR_ALLOC_FAILED;
    memset(buf, 0, tot_aligned);
    Df2PrefixHeader* hdr = static_cast<Df2PrefixHeader*>(buf);
    hdr->magic = 0x42454431u; /* BED1 */
    hdr->num_layers = e->df2.num_layers;
    hdr->kv_heads_loc = e->df2.kv_heads_loc;
    hdr->head_dim = e->df2.head_dim;
    hdr->kv_cap = e->df2.kv_cap;
    hdr->sliding_window = e->df2.sliding_window;
    hdr->seq_len = seq_len;
    hdr->rows_saved = df2_prefix_rows(e->df2, seq_len);
    hdr->payload_bytes = pay;
    hdr->model = e->prefix_model;
    hdr->df2_sig = df2_prefix_sig(e->df2);
    be_ssd_hash_tokens_128(prompt, seq_len, e->prefix_model, &hdr->tokens, &hdr->tokens_hi);
    uint8_t* payload = static_cast<uint8_t*>(buf) + sizeof(*hdr);
    if (!copy_df2_prefix(e, seq_len, payload, false) ||
        !spark_check_bf16_finite(reinterpret_cast<const uint16_t*>(payload), pay / sizeof(uint16_t))) {
        free(buf);
        return BE_ERR_IO_FAILED;
    }
    be_ssd_sum_128(payload, pay, &hdr->checksum, &hdr->checksum2);
    if (!spark_write_file_atomic_4k(path, buf, tot_aligned)) {
        free(buf);
        return BE_ERR_IO_FAILED;
    }
    free(buf);
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return BE_OK;
}

static int32_t load_df2_prefix_file(be_engine* e, const char* path, uint32_t expected_seq, double* out_ms,
                                    const int32_t* prompt) {
    if (!e || !path || !prompt || expected_seq == 0u) return BE_ERR_INVALID_ARG;
    const size_t pay = df2_prefix_bytes(e, expected_seq);
    if (!pay) return BE_ERR_UNAVAILABLE;
    auto t0 = std::chrono::steady_clock::now();
    struct stat st{};
    const size_t want_sz = 4096 + be_ssd_align_up(pay);
    if (stat(path, &st) != 0 || static_cast<size_t>(st.st_size) != want_sz) return BE_ERR_IO_FAILED;
    void* buf = nullptr;
    if (posix_memalign(&buf, 4096, want_sz) != 0) return BE_ERR_ALLOC_FAILED;
    if (!read_file_slice_dio(path, 0, buf, want_sz, true)) { free(buf); return BE_ERR_IO_FAILED; }
    const Df2PrefixHeader* hdr = static_cast<const Df2PrefixHeader*>(buf);
    uint64_t exp_tok_lo = 0, exp_tok_hi = 0;
    be_ssd_hash_tokens_128(prompt, expected_seq, e->prefix_model, &exp_tok_lo, &exp_tok_hi);
    const uint32_t want_rows = df2_prefix_rows(e->df2, expected_seq);
    if (hdr->magic != 0x42454431u || hdr->model != e->prefix_model ||
        hdr->df2_sig != df2_prefix_sig(e->df2) ||
        hdr->num_layers != e->df2.num_layers || hdr->kv_heads_loc != e->df2.kv_heads_loc ||
        hdr->head_dim != e->df2.head_dim || hdr->kv_cap != e->df2.kv_cap ||
        hdr->sliding_window != e->df2.sliding_window ||
        hdr->seq_len != expected_seq || hdr->rows_saved != want_rows ||
        hdr->payload_bytes != pay ||
        hdr->tokens != exp_tok_lo || hdr->tokens_hi != exp_tok_hi) {
        free(buf);
        return BE_ERR_ABI_MISMATCH;
    }
    uint8_t* payload = static_cast<uint8_t*>(buf) + sizeof(*hdr);
    uint64_t sum_lo = 0, sum_hi = 0;
    be_ssd_sum_128(payload, pay, &sum_lo, &sum_hi);
    if (hdr->checksum != sum_lo || hdr->checksum2 != sum_hi) {
        free(buf);
        return BE_ERR_IO_FAILED;
    }
    if (!spark_check_bf16_finite(reinterpret_cast<const uint16_t*>(payload), pay / sizeof(uint16_t)) ||
        !copy_df2_prefix(e, expected_seq, payload, true)) {
        ::unlink(path);
        free(buf);
        return BE_ERR_IO_FAILED;
    }
    free(buf);
    if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return BE_OK;
}

// Every token and position copy of a generation loop goes through these. The wait also reports
// a kernel that failed since the last one, so stale predictions never reach the reply.
static bool put_tokens(be_engine* e, const int32_t* tokens, uint32_t n) {
    return cudaMemcpyAsync(e->d_tok_in, tokens, n * 4, cudaMemcpyHostToDevice, e->stream) == cudaSuccess;
}
static bool put_position(be_engine* e, const int32_t* pos) {
    return cudaMemcpyAsync(e->d_pos_dev, pos, 4, cudaMemcpyHostToDevice, e->stream) == cudaSuccess;
}
static bool get_tokens(be_engine* e, int32_t* tokens, uint32_t n) {
    const bool copied = cudaMemcpyAsync(tokens, e->d_argmax, n * 4, cudaMemcpyDeviceToHost, e->stream) == cudaSuccess;
    return cudaStreamSynchronize(e->stream) == cudaSuccess && copied;
}

/* Qwen4, Ling 3.3 and Kimi K3.1 undo a wrong guess from a copy of their state. *ok says whether that copy has memory,
 * on two Sparks on both. Returns false when the other Spark can't be reached. */
static bool prepare_frontier_rollback(be_engine* e, bool* ok) {
    *ok = true;
    if (e->frontier_kind == 1u && e->qwen4_rt && e->qwen4_rt->has_native_spec())        *ok = e->qwen4_rt->prepare_spec_rollback(e);
    else if (e->frontier_kind == 3u && e->ling33_rt && e->ling33_rt->has_native_spec()) *ok = e->ling33_rt->prepare_spec_rollback(e);
    else if (e->frontier_kind == 6u && e->kimi31_rt && e->kimi31_rt->has_native_spec()) *ok = e->kimi31_rt->prepare_spec_rollback(e);
    else if (e->frontier_kind == 7u && e->mistral5_rt && e->mistral5_rt->has_native_spec()) *ok = e->mistral5_rt->prepare_spec_rollback(e);
    else if (e->frontier_kind == 8u && e->inkling2_rt && e->inkling2_rt->has_native_spec()) *ok = e->inkling2_rt->prepare_spec_rollback(e);
    else return true;
    if (!*ok) fprintf(stderr, "Spark: warning: not enough memory for recurrent rollback snapshot; disabling speculation\n");
    if (e->roce && e->opts.tp_world_size > 1u) {
        const uint64_t vote[8] = {*ok ? 1ULL : 0ULL};
        int agree = 0;
        if (be_roce_agree_ctrl_64b(e->roce, vote, &agree) != BE_OK) return false;
        if (!agree) *ok = false;
    }
    return true;
}

/* ============================================================================
 * Token-Verified Incremental Row-Delta / 4K-Delta SSD Prefix Pool Helpers
 * ============================================================================ */
static uint64_t spark_explicit_or_token_key(
    uint64_t prefix_model,
    const int32_t* token_ids,
    uint32_t seq_len,
    const char* explicit_key_hex) noexcept
{
    if (explicit_key_hex && explicit_key_hex[0] != '\0') {
        return prefix_model ^ be_ssd_fnv1a_64(explicit_key_hex, std::strlen(explicit_key_hex));
    }
    return prefix_model ^ be_ssd_fnv1a_64(token_ids, static_cast<size_t>(seq_len) * sizeof(int32_t));
}

static std::string spark_fallback_prefix_file_path(uint64_t prefix_model, uint64_t key) {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "/tmp/be_spark_v2_verified_%016llx_%016llx.bekv",
                  static_cast<unsigned long long>(prefix_model),
                  static_cast<unsigned long long>(key));
    return std::string(buf);
}

/* Restore a single raw or chained BEKD prefix entry (`cand_k`, `saved_n` tokens) into `slot`,
 * clamping KV upload strictly to `target_n <= saved_n` (`target_n < prompt_len`). */
static bool spark_restore_pool_chain_slot(
    be_engine* e,
    uint32_t slot,
    uint64_t leaf_key,
    uint32_t saved_n,
    uint32_t target_n,
    const int32_t* prompt_ids,
    uint64_t* out_ssd_read_bytes)
{
    if (!e || !e->has_ssd_cache || !prompt_ids || target_n == 0u || target_n > saved_n ||
        saved_n > e->opts.max_seq_len || slot >= be_engine_max_batch_slots(e)) {
        return false;
    }
    const bool has_rec = spark_has_recurrent_or_frontier_state(e);
    /* Fail-closed recurrent & SWA circular-ring overwrite guard:
     * Unslicable recurrent or wrapped circular-ring snapshots cannot be truncated to target_n < saved_n! */
    if (target_n < saved_n && (has_rec || spark_has_swa_window_exceeded(e, saved_n))) {
        return false;
    }

    struct ChainNode {
        uint64_t key;
        uint32_t base_seq;
        uint32_t full_seq;
        bool     is_bekd;
        std::vector<uint8_t> buf;
    };
    std::vector<ChainNode> chain;
    chain.reserve(16u);

    uint64_t cur_key = leaf_key;
    uint32_t cur_n   = saved_n;
    uint64_t total_read = 0ULL;

    for (uint32_t depth = 0u; depth < 20u; ++depth) {
        const uint32_t sidx = be_ssd_find_by_key(&e->ssd_cache, cur_key);
        if (sidx == BE_SSD_NONE) return false;
        const be_ssd_slot_meta_t& sm = e->ssd_cache.slots[sidx];
        if (!sm.active || sm.model_tag != e->prefix_model || sm.token_count != cur_n || sm.payload_bytes == 0u) {
            return false;
        }
        uint64_t tok_lo = 0ULL, tok_hi = 0ULL;
        be_ssd_hash_tokens_128(prompt_ids, cur_n, e->prefix_model, &tok_lo, &tok_hi);

        ChainNode node{};
        node.key = cur_key;
        node.buf.resize(static_cast<size_t>(sm.payload_bytes));
        size_t got_bytes = 0u;
        uint32_t got_toks = 0u;
        if (be_ssd_cache_get_tagged(&e->ssd_cache, cur_key, e->prefix_model, tok_lo, tok_hi, cur_n,
                                    node.buf.data(), node.buf.size(), &got_bytes, &got_toks) != 0 ||
            got_bytes != node.buf.size() || got_toks != cur_n) {
            return false;
        }
        total_read += got_bytes;

        if (got_bytes >= sizeof(SparkPrefixDeltaHdr)) {
            SparkPrefixDeltaHdr dh{};
            std::memcpy(&dh, node.buf.data(), sizeof(dh));
            if (dh.magic == 0x42454B44u) {
                if (dh.full_seq != cur_n || dh.base_seq >= dh.full_seq ||
                    dh.frontier_kind != e->frontier_kind ||
                    sizeof(SparkPrefixDeltaHdr) + dh.kv_delta_bytes + dh.state_tail_bytes != got_bytes) {
                    return false;
                }
                const uint32_t delta_rows = dh.full_seq - dh.base_seq;
                const size_t want_kv = prefix_bytes(e, delta_rows);
                const size_t want_st = ((dh.flags & 1u) != 0u) ? spark_state_tail_bytes(e, dh.full_seq) : 0u;
                if (dh.kv_delta_bytes != want_kv || dh.state_tail_bytes != want_st) {
                    return false;
                }
                if (want_st > 0u) {
                    uint64_t slo = 0ULL, shi = 0ULL;
                    be_ssd_sum_128(node.buf.data() + sizeof(SparkPrefixDeltaHdr) + want_kv, want_st, &slo, &shi);
                    if (slo != dh.state_sum_lo || shi != dh.state_sum_hi) return false;
                }
                if (target_n < saved_n && (dh.flags & 1u) != 0u) return false;
                node.is_bekd  = true;
                node.base_seq = dh.base_seq;
                node.full_seq = dh.full_seq;
                chain.push_back(std::move(node));
                if (dh.base_seq == 0u) break;

                /* Verify cryptographic parent token hash before walking to parent link! */
                uint64_t p_lo = 0ULL, p_hi = 0ULL;
                be_ssd_hash_tokens_128(prompt_ids, dh.base_seq, e->prefix_model, &p_lo, &p_hi);
                if (p_lo != dh.parent_tok_lo || p_hi != dh.parent_tok_hi || dh.parent_key == 0ULL) {
                    return false;
                }
                cur_key = dh.parent_key;
                cur_n   = dh.base_seq;
                continue;
            }
        }

        /* Legacy raw pure-attention KV entry (`base_seq == 0 .. cur_n`). */
        if (has_rec || got_bytes != prefix_bytes(e, cur_n)) {
            return false;
        }
        node.is_bekd  = false;
        node.base_seq = 0u;
        node.full_seq = cur_n;
        chain.push_back(std::move(node));
        break;
    }

    if (chain.empty() || chain.back().base_seq != 0u) return false;

    /* Apply KV slices in ascending order `[0 .. target_n)` with post-load NaN/Inf quarantine! */
    for (size_t ri = chain.size(); ri > 0u; --ri) {
        ChainNode& nd = chain[ri - 1u];
        if (nd.base_seq >= target_n) continue;
        const uint32_t copy_rows = std::min<uint32_t>(nd.full_seq, target_n) - nd.base_seq;
        if (!nd.is_bekd) {
            if (copy_rows == nd.full_seq) {
                if (!copy_prefix_range_slot(e, slot, 0u, copy_rows, nd.buf.data(), true)) return false;
            } else {
                /* Slice first `copy_rows` out of raw block-major `[nd.full_seq]` payload! */
                uint32_t blocks = 0u;
                size_t data = 0u, scales = 0u;
                prefix_slice_layout(e, &blocks, &data, &scales);
                std::vector<uint8_t> sliced(prefix_bytes(e, copy_rows));
                const uint8_t* sp = nd.buf.data();
                uint8_t* dp = sliced.data();
                for (uint32_t b = 0u; b < blocks; ++b) {
                    auto slice_one = [&](size_t stride) {
                        if (!stride) return;
                        std::memcpy(dp, sp, static_cast<size_t>(copy_rows) * stride);
                        dp += static_cast<size_t>(copy_rows) * stride;
                        sp += static_cast<size_t>(nd.full_seq) * stride;
                    };
                    slice_one(data); slice_one(data); slice_one(scales); slice_one(scales);
                }
                if (!copy_prefix_range_slot(e, slot, 0u, copy_rows, sliced.data(), true)) return false;
            }
        } else {
            uint8_t* kv_ptr = nd.buf.data() + sizeof(SparkPrefixDeltaHdr);
            const uint32_t full_delta = nd.full_seq - nd.base_seq;
            if (copy_rows > 0u && e->frontier_kind == 0u) {
                if (copy_rows == full_delta) {
                    if (!copy_prefix_range_slot(e, slot, nd.base_seq, copy_rows, kv_ptr, true)) return false;
                } else {
                    uint32_t blocks = 0u;
                    size_t data = 0u, scales = 0u;
                    prefix_slice_layout(e, &blocks, &data, &scales);
                    std::vector<uint8_t> sliced(prefix_bytes(e, copy_rows));
                    const uint8_t* sp = kv_ptr;
                    uint8_t* dp = sliced.data();
                    for (uint32_t b = 0u; b < blocks; ++b) {
                        auto slice_one = [&](size_t stride) {
                            if (!stride) return;
                            std::memcpy(dp, sp, static_cast<size_t>(copy_rows) * stride);
                            dp += static_cast<size_t>(copy_rows) * stride;
                            sp += static_cast<size_t>(full_delta) * stride;
                        };
                        slice_one(data); slice_one(data); slice_one(scales); slice_one(scales);
                    }
                    if (!copy_prefix_range_slot(e, slot, nd.base_seq, copy_rows, sliced.data(), true)) return false;
                }
            }
        }
    }

    /* Restore leaf recurrent / conv / SWA-ring / frontier state tail when present. */
    ChainNode& leaf = chain.front();
    if (leaf.is_bekd) {
        SparkPrefixDeltaHdr dh{};
        std::memcpy(&dh, leaf.buf.data(), sizeof(dh));
        if (dh.state_tail_bytes > 0u) {
            uint8_t* st_ptr = leaf.buf.data() + sizeof(SparkPrefixDeltaHdr) + dh.kv_delta_bytes;
            if (!spark_restore_state_tail(e, slot, target_n, st_ptr, dh.state_tail_bytes)) {
                return false;
            }
        } else {
            e->slot_recurrent_pos[slot] = target_n;
        }
    } else {
        e->slot_recurrent_pos[slot] = target_n;
    }

    if (out_ssd_read_bytes) *out_ssd_read_bytes = total_read;
    return true;
}

/* Async D2H hybrid recurrent state (`ShortConv` / `GDN`) enqueue onto `copy_stream` + worker-thread
 * post-D2H NaN/Inf quarantine & BEKD 128-bit state-tail digest callback. */
static bool spark_enqueue_hybrid_state_d2h(
    be_engine* e, uint32_t slot, uint32_t seq_len, uint8_t* host, size_t cap, cudaStream_t copy_stream)
{
    if (!e || e->frontier_kind != 0u || slot >= be_engine::kMaxSparkBatchSlots) return false;
    const size_t need = spark_state_tail_bytes(e, seq_len);
    if (need == 0u) return true;
    if (!host || cap < need || e->slot_recurrent_pos[slot] != seq_len) return false;
    const uint32_t H = e->info.hidden_size;
    size_t off = 0u;
    for (auto& L : e->layers) {
        if (L.kind == LAYER_SHORTCONV && L.d_sc_state && L.sc_k > 1u) {
            const size_t elems = static_cast<size_t>(H) * (L.sc_k - 1u);
            const uint32_t si = (slot < L.sc_state_slots) ? slot : 0u;
            const size_t nb = elems * sizeof(float);
            if (cudaMemcpyAsync(host + off, L.d_sc_state + static_cast<size_t>(si) * elems, nb,
                                cudaMemcpyDeviceToHost, copy_stream) != cudaSuccess) return false;
            off += nb;
        } else if (L.kind == LAYER_GDN && L.d_gdn_ssm_st) {
            const uint32_t cdim = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
            const uint32_t si = (slot < L.gdn_state_slots) ? slot : 0u;
            if (L.d_gdn_conv_st && L.gdn_conv_k > 1u) {
                const size_t ce = static_cast<size_t>(cdim) * (L.gdn_conv_k - 1u);
                const size_t nb = ce * sizeof(float);
                if (cudaMemcpyAsync(host + off, L.d_gdn_conv_st + static_cast<size_t>(si) * ce, nb,
                                    cudaMemcpyDeviceToHost, copy_stream) != cudaSuccess) return false;
                off += nb;
            }
            const size_t se = static_cast<size_t>(L.gdn_hv) * L.gdn_dk * L.gdn_dv;
            const size_t nb = se * sizeof(float);
            if (cudaMemcpyAsync(host + off, L.d_gdn_ssm_st + static_cast<size_t>(si) * se, nb,
                                cudaMemcpyDeviceToHost, copy_stream) != cudaSuccess) return false;
            off += nb;
        }
    }
    return off == need;
}

static bool spark_flusher_prepare_after_d2h(
    const void* raw_eng, uint8_t* main_data, size_t main_len,
    uint32_t kv_rows, size_t kv_off, size_t kv_bytes,
    size_t st_off, size_t st_bytes, bool is_bekd)
{
    const be_engine* eng = static_cast<const be_engine*>(raw_eng);
    if (!eng || !main_data) return false;
    if (kv_bytes > 0u) {
        if (kv_off + kv_bytes > main_len) return false;
        if (!spark_validate_kv_range_finite(eng, kv_rows, main_data + kv_off)) return false;
    }
    if (st_bytes > 0u) {
        if (st_off + st_bytes > main_len) return false;
        if (eng->frontier_kind == 0u) {
            if (!be_ssd_check_f32_finite(reinterpret_cast<const float*>(main_data + st_off), st_bytes / sizeof(float))) {
                return false;
            }
        }
        if (is_bekd && main_len >= sizeof(SparkPrefixDeltaHdr)) {
            SparkPrefixDeltaHdr dh{};
            std::memcpy(&dh, main_data, sizeof(dh));
            be_ssd_sum_128(main_data + st_off, st_bytes, &dh.state_sum_lo, &dh.state_sum_hi);
            std::memcpy(main_data, &dh, sizeof(dh));
        }
    }
    return true;
}

/* Save incremental row-delta `[base_hit_seq .. seq)` KV rows + hybrid/frontier state tail into
 * `e->ssd_cache` via pinned `BeAsyncSsdFlusher` + dedicated `d2h_stream` (`< 2 ms` foreground!). */
static int32_t spark_save_delta_pool_slot(
    be_engine* e,
    uint32_t slot,
    const int32_t* token_ids,
    uint32_t seq,
    uint32_t base_hit_seq,
    const char* explicit_key_hex,
    bool save_df2_companion,
    uint64_t* out_ssd_write_bytes,
    double* out_save_ms)
{
    if (out_ssd_write_bytes) *out_ssd_write_bytes = 0ULL;
    if (out_save_ms) *out_save_ms = 0.0;
    if (!e || !token_ids || seq == 0u || seq > e->opts.max_seq_len ||
        slot >= be_engine_max_batch_slots(e)) {
        return BE_ERR_INVALID_ARG;
    }
    if (!e->prefix_model) return BE_ERR_UNAVAILABLE;

    const auto t0 = std::chrono::steady_clock::now();
    const bool has_rec = spark_has_recurrent_or_frontier_state(e);
    if (has_rec && e->slot_recurrent_pos[slot] != seq) {
        /* Fail-closed `attn_offset == recurrent_offset` verification! */
        return BE_ERR_UNAVAILABLE;
    }

    const uint64_t tok_key = spark_explicit_or_token_key(e->prefix_model, token_ids, seq, nullptr);
    const uint64_t pfx_key = spark_explicit_or_token_key(e->prefix_model, token_ids, seq, explicit_key_hex);
    uint64_t tok_lo = 0ULL, tok_hi = 0ULL;
    be_ssd_hash_tokens_128(token_ids, seq, e->prefix_model, &tok_lo, &tok_hi);

    if (!e->has_ssd_cache) {
        if (slot != 0u) return BE_ERR_UNAVAILABLE;
        const std::string fpath = spark_fallback_prefix_file_path(e->prefix_model, pfx_key);
        double ms = 0.0;
        const int32_t rc = save_prefix(e, fpath.c_str(), seq, &ms, token_ids);
        if (rc == BE_OK) {
            const size_t pay = prefix_bytes(e, seq) + (has_rec ? spark_state_tail_bytes(e, seq) : 0u);
            if (out_ssd_write_bytes) *out_ssd_write_bytes = 4096ULL + be_ssd_align_up(pay);
            if (out_save_ms) *out_save_ms = ms;
        }
        return rc;
    }

    e->ssd_flusher.drain();

    /* Determine whether we can emit a true incremental row-delta `[eff_base .. seq)`! */
    uint32_t eff_base    = 0u;
    uint64_t parent_key  = 0ULL;
    uint64_t p_tok_lo    = 0ULL;
    uint64_t p_tok_hi    = 0ULL;
    uint32_t chain_depth = 1u;

    if (base_hit_seq > 0u && base_hit_seq < seq && e->frontier_kind == 0u) {
        const uint64_t cand_parent = spark_explicit_or_token_key(e->prefix_model, token_ids, base_hit_seq, nullptr);
        const uint32_t ps = be_ssd_find_by_key(&e->ssd_cache, cand_parent);
        if (ps != BE_SSD_NONE &&
            e->ssd_cache.slots[ps].active &&
            e->ssd_cache.slots[ps].model_tag == e->prefix_model &&
            e->ssd_cache.slots[ps].token_count == base_hit_seq) {
            /* Bound chain depth <= 16 by walking in-memory slot `parent_hash` links (0 NVMe reads!). */
            uint32_t p_depth = 1u;
            be_ssd_hash_tokens_128(token_ids, base_hit_seq, e->prefix_model, &p_tok_lo, &p_tok_hi);
            if (e->ssd_cache.slots[ps].token_hash_lo != p_tok_lo ||
                e->ssd_cache.slots[ps].token_hash_hi != p_tok_hi) {
                p_depth = 99u;
            } else if (e->ssd_cache.slots[ps].payload_bytes >= sizeof(SparkPrefixDeltaHdr)) {
                p_depth = (e->ssd_cache.slots[ps].parent_hash != 0ULL) ? 2u : 1u;
                uint64_t walk_k = e->ssd_cache.slots[ps].parent_hash;
                while (walk_k != 0ULL && p_depth < 16u) {
                    const uint32_t ws = be_ssd_find_by_key(&e->ssd_cache, walk_k);
                    if (ws == BE_SSD_NONE || !e->ssd_cache.slots[ws].active) { p_depth = 99u; break; }
                    walk_k = e->ssd_cache.slots[ws].parent_hash;
                    if (walk_k != 0ULL) ++p_depth;
                }
            }
            if (p_depth < 16u) {
                eff_base    = base_hit_seq;
                parent_key  = cand_parent;
                chain_depth = p_depth + 1u;
            }
        }
    }

    const uint32_t delta_rows = seq - eff_base;
    const size_t kv_delta_b   = prefix_bytes(e, delta_rows);
    const size_t state_tail_b = has_rec ? spark_state_tail_bytes(e, seq) : 0u;
    if (kv_delta_b == 0u && state_tail_b == 0u) return BE_ERR_UNAVAILABLE;

    const size_t total_pay = sizeof(SparkPrefixDeltaHdr) + kv_delta_b + state_tail_b;
    const uint64_t main_aligned = be_ssd_align_up(sizeof(be_ssd_entry_hdr_t) + total_pay);
    if (main_aligned > e->ssd_cache.budget_bytes) return BE_ERR_ALLOC_FAILED;

    uint8_t* stage = e->ssd_flusher.acquire_main_staging(total_pay);
    if (!stage) return BE_ERR_ALLOC_FAILED;

    uint8_t* kv_dst = stage + sizeof(SparkPrefixDeltaHdr);
    uint8_t* st_dst = kv_dst + kv_delta_b;

    SparkPrefixDeltaHdr dh{};
    dh.magic            = 0x42454B44u; /* BEKD */
    dh.version          = chain_depth;
    dh.base_seq         = eff_base;
    dh.full_seq         = seq;
    dh.parent_key       = parent_key;
    dh.parent_tok_lo    = (eff_base > 0u) ? p_tok_lo : 0ULL;
    dh.parent_tok_hi    = (eff_base > 0u) ? p_tok_hi : 0ULL;
    dh.kv_delta_bytes   = kv_delta_b;
    dh.state_tail_bytes = state_tail_b;
    dh.state_sum_lo     = 0ULL;
    dh.state_sum_hi     = 0ULL;
    dh.frontier_kind    = e->frontier_kind;
    dh.flags            = (has_rec || spark_has_swa_window_exceeded(e, seq)) ? 1u : 0u;

    BeAsyncSsdFlusher::FlushJob job{};
    job.pfx_key            = tok_key;
    job.save_parent        = parent_key;
    job.seq                = seq;
    job.model_tag          = e->prefix_model;
    job.tok_lo             = tok_lo;
    job.tok_hi             = tok_hi;
    job.main_bytes         = total_pay;
    job.has_explicit_alias = (pfx_key != tok_key);
    job.explicit_alias_key = pfx_key;
    job.is_bekd            = true;
    job.validate_eng       = e;
    job.prepare_fn         = &spark_flusher_prepare_after_d2h;
    job.kv_rows            = delta_rows;
    job.kv_off             = sizeof(SparkPrefixDeltaHdr);
    job.kv_bytes           = kv_delta_b;
    job.st_off             = sizeof(SparkPrefixDeltaHdr) + kv_delta_b;
    job.st_bytes           = state_tail_b;

    uint64_t written_bytes = main_aligned;
    uint8_t* stage_df2 = nullptr;
    size_t df2_pay = 0u;
    uint64_t df2_both = 0ULL;
    if (save_df2_companion && slot == 0u && spark_df2_prefix_enabled(e) && e->df2.loaded) {
        df2_pay = df2_prefix_bytes(e, seq);
        df2_both = main_aligned + be_ssd_align_up(sizeof(be_ssd_entry_hdr_t) + df2_pay);
        if (df2_pay > 0u && df2_both <= e->ssd_cache.low_watermark_bytes) {
            stage_df2 = e->ssd_flusher.acquire_df2_staging(df2_pay);
        }
    }

    bool used_async_d2h = false;
#if defined(__CUDACC__)
    if (BeAsyncSsdFlusher::async_flush_enabled() &&
        e->frontier_kind == 0u &&
        e->ssd_flusher.has_d2h_stream() &&
        e->ssd_flusher.begin_async_d2h(e->stream)) {
        cudaStream_t d2h_s = e->ssd_flusher.d2h_stream();
        bool enq_ok = true;
        bool need_state_fence = false;
        if (state_tail_b > 0u) {
            enq_ok = spark_enqueue_hybrid_state_d2h(e, slot, seq, st_dst, state_tail_b, d2h_s);
            need_state_fence = true;
        }
        if (enq_ok && stage_df2 != nullptr && df2_pay > 0u) {
            if (copy_df2_prefix_enqueue(e, seq, stage_df2, false, d2h_s)) {
                constexpr uint64_t kDf2Salt = 0x4446324B56504658ULL;
                job.has_df2        = true;
                job.df2_key        = tok_key ^ kDf2Salt;
                job.df2_parent     = parent_key ? (parent_key ^ kDf2Salt) : 0ULL;
                job.df2_model      = e->prefix_model ^ df2_prefix_sig(e->df2) ^ kDf2Salt;
                job.df2_bytes      = df2_pay;
                job.df2_both_bytes = df2_both;
                written_bytes      = df2_both;
                need_state_fence   = true;
            }
        }
        if (enq_ok && need_state_fence) {
            enq_ok = e->ssd_flusher.fence_compute_after_state_d2h(e->stream);
        }
        if (enq_ok && kv_delta_b > 0u) {
            enq_ok = copy_prefix_range_slot_enqueue(e, slot, eff_base, delta_rows, kv_dst, false, d2h_s);
        }
        if (enq_ok && e->ssd_flusher.record_d2h_done()) {
            std::memcpy(stage, &dh, sizeof(dh));
            job.needs_d2h_sync = true;
            used_async_d2h = true;
        } else {
            (void)cudaStreamSynchronize(d2h_s);
        }
    }
#endif

    if (!used_async_d2h) {
        if (kv_delta_b > 0u && !copy_prefix_range_slot(e, slot, eff_base, delta_rows, kv_dst, false)) {
            return BE_ERR_IO_FAILED;
        }
        if (state_tail_b > 0u) {
            if (!spark_copy_state_tail(e, slot, seq, st_dst, state_tail_b, false)) {
                return BE_ERR_IO_FAILED;
            }
            be_ssd_sum_128(st_dst, state_tail_b, &dh.state_sum_lo, &dh.state_sum_hi);
        }
        std::memcpy(stage, &dh, sizeof(dh));
        job.prepare_fn = nullptr; /* Already validated synchronously on foreground thread */

        if (stage_df2 != nullptr && df2_pay > 0u &&
            copy_df2_prefix(e, seq, stage_df2, false) &&
            spark_check_bf16_finite(reinterpret_cast<const uint16_t*>(stage_df2), df2_pay / sizeof(uint16_t))) {
            constexpr uint64_t kDf2Salt = 0x4446324B56504658ULL;
            job.has_df2        = true;
            job.df2_key        = tok_key ^ kDf2Salt;
            job.df2_parent     = parent_key ? (parent_key ^ kDf2Salt) : 0ULL;
            job.df2_model      = e->prefix_model ^ df2_prefix_sig(e->df2) ^ kDf2Salt;
            job.df2_bytes      = df2_pay;
            job.df2_both_bytes = df2_both;
            written_bytes      = df2_both;
        }
    }

    if (BeAsyncSsdFlusher::async_flush_enabled()) {
        e->ssd_flusher.submit_async(job);
    } else {
        e->ssd_flusher.execute_sync(job);
    }

    if (out_ssd_write_bytes) *out_ssd_write_bytes = written_bytes;
    if (out_save_ms) {
        *out_save_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return BE_OK;
}

extern "C" int32_t be_engine_generate(
    be_engine_t *e,
    const int32_t *prompt_ids, uint32_t prompt_len,
    uint32_t max_new_tokens,
    int32_t eos_token_id,
    uint32_t enable_ngram_spec,
    const char *ssd_prefix_path,
    int32_t *out_tokens, uint32_t *out_len,
    be_gen_stats_t *out_stats)
{
    if (!e || e->is_bert || !prompt_ids || prompt_len == 0 || prompt_len > e->opts.max_seq_len ||
        (!out_tokens && max_new_tokens) || !out_len) {
        return BE_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0; i < prompt_len; ++i) {
        if (prompt_ids[i] < 0 || static_cast<uint32_t>(prompt_ids[i]) >= e->info.vocab_size) return BE_ERR_INVALID_ARG;
    }
    e->roce_fault = false;
    *out_len = 0;
    if (!check_roce_synced(e, "generate_entry")) return BE_ERR_COMM_FAILED;
    be_gen_stats_t st{};
    st.prompt_tokens = prompt_len;
    be_engine_reset_state(e);

    uint32_t start_pos = 0;
    const uint32_t seq = prompt_len - 1u;
    const bool has_rec = spark_has_recurrent_or_frontier_state(e);
    const size_t kv_pay = (e->opts.tp_world_size == 1 || e->roce) ? prefix_bytes(e, seq) : 0u;
    const size_t st_pay = ((e->opts.tp_world_size == 1 || e->roce) && has_rec && seq > 0u) ? spark_state_tail_bytes(e, seq) : 0u;
    const size_t pay = kv_pay + st_pay;
    const bool use_file = pay && !e->has_ssd_cache && ssd_prefix_path && ssd_prefix_path[0];
    const bool df2_prefix_on = spark_df2_prefix_enabled(e);
    bool df2_restored = false;
    uint64_t pfx_key = 0, parent_key = 0, hit_key = 0, pfx_tok_lo = 0, pfx_tok_hi = 0;
    if (pay && e->has_ssd_cache && seq > 0u) {
        e->ssd_flusher.drain();

        std::vector<uint32_t> cand_lens;
        cand_lens.reserve(64u + e->ssd_cache.active_entries);
        cand_lens.push_back(seq);
        if (!has_rec) {
            for (uint32_t b = 256u; b < seq; b += 256u) cand_lens.push_back(b);
        }
        if (e->ssd_cache.slots) {
            for (uint32_t si = 0u; si < e->ssd_cache.max_slots; ++si) {
                const be_ssd_slot_meta_t& sm = e->ssd_cache.slots[si];
                if (sm.active && sm.model_tag == e->prefix_model && sm.token_count > 0u && sm.token_count < seq) {
                    cand_lens.push_back(sm.token_count);
                }
            }
        }
        std::sort(cand_lens.begin(), cand_lens.end());
        cand_lens.erase(std::unique(cand_lens.begin(), cand_lens.end()), cand_lens.end());

        const uint32_t half_seq = (prompt_len > 4u) ? (seq / 2u) : 0u;
        std::vector<uint64_t> cand_keys(cand_lens.size(), 0u);
        {
            const uint8_t* raw_p = reinterpret_cast<const uint8_t*>(prompt_ids);
            uint64_t h = 14695981039346656037ULL;
            size_t ci = 0u;
            for (uint32_t t = 0u; t < seq; ++t) {
                const uint8_t* tp = raw_p + static_cast<size_t>(t) * sizeof(*prompt_ids);
                for (size_t b = 0u; b < sizeof(*prompt_ids); ++b) {
                    h ^= static_cast<uint64_t>(tp[b]);
                    h *= 1099511628211ULL;
                }
                const uint32_t len_now = t + 1u;
                if (half_seq && len_now == half_seq) parent_key = e->prefix_model ^ h;
                while (ci < cand_lens.size() && cand_lens[ci] == len_now) {
                    cand_keys[ci++] = e->prefix_model ^ h;
                }
            }
        }
        pfx_key = cand_keys.back();
        be_ssd_hash_tokens_128(prompt_ids, seq, e->prefix_model, &pfx_tok_lo, &pfx_tok_hi);

        auto t0 = std::chrono::steady_clock::now();
        bool any_in_index = false;
        for (size_t ri = cand_lens.size(); ri > 0u; --ri) {
            const size_t   idx    = ri - 1u;
            const uint32_t cand_n = cand_lens[idx];
            const uint64_t cand_k = cand_keys[idx];
            const uint32_t slot   = be_ssd_find_by_key(&e->ssd_cache, cand_k);
            if (slot == BE_SSD_NONE) continue;
            if (e->ssd_cache.slots[slot].model_tag != e->prefix_model ||
                e->ssd_cache.slots[slot].token_count != cand_n) {
                continue;
            }
            any_in_index = true;
            if (spark_restore_pool_chain_slot(e, 0u, cand_k, cand_n, cand_n, prompt_ids, nullptr)) {
                start_pos = st.prefix_hit_tokens = cand_n;
                hit_key = cand_k;
                if (df2_prefix_on && enable_ngram_spec != 0u && e->df2.loaded) {
                    uint64_t c_lo = pfx_tok_lo, c_hi = pfx_tok_hi;
                    if (cand_n != seq) {
                        be_ssd_hash_tokens_128(prompt_ids, cand_n, e->prefix_model, &c_lo, &c_hi);
                    }
                    const size_t df2_pay = df2_prefix_bytes(e, cand_n);
                    if (df2_pay > 0u) {
                        uint8_t* df2_load_buf = e->ssd_flusher.acquire_df2_staging(df2_pay);
                        size_t dbytes = 0;
                        uint32_t dtokens = 0;
                        constexpr uint64_t kDf2Salt = 0x4446324B56504658ULL;
                        const uint64_t df2_key = cand_k ^ kDf2Salt;
                        const uint64_t df2_model = e->prefix_model ^ df2_prefix_sig(e->df2) ^ kDf2Salt;
                        if (df2_load_buf &&
                            be_ssd_cache_get_tagged(&e->ssd_cache, df2_key, df2_model, c_lo, c_hi, cand_n,
                                                    df2_load_buf, df2_pay, &dbytes, &dtokens) == 0 &&
                            dbytes == df2_pay && dtokens == cand_n &&
                            spark_check_bf16_finite(reinterpret_cast<const uint16_t*>(df2_load_buf), df2_pay / sizeof(uint16_t)) &&
                            copy_df2_prefix(e, cand_n, df2_load_buf, true)) {
                            df2_restored = true;
                        }
                    }
                }
                st.ssd_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                break;
            }
        }
        if (!any_in_index && start_pos == 0u) e->ssd_cache.misses++;
        e->ssd_flusher.refresh_stats_after_fg_op();
    } else if (use_file) {
        if (load_prefix(e, ssd_prefix_path, &start_pos, &st.ssd_load_ms, prompt_ids, prompt_len) == BE_OK) {
            st.prefix_hit_tokens = start_pos;
            if (df2_prefix_on && enable_ngram_spec != 0u && e->df2.loaded && start_pos > 0u) {
                const std::string df2_path = std::string(ssd_prefix_path) + ".df2kv";
                double df2_ms = 0.0;
                if (load_df2_prefix_file(e, df2_path.c_str(), start_pos, &df2_ms, prompt_ids) == BE_OK) {
                    df2_restored = true;
                    st.ssd_load_ms += df2_ms;
                }
            }
        }
    }

    const auto t_vote = std::chrono::steady_clock::now();
    if (e->roce) {
        const uint64_t vote[8] = {start_pos, prompt_len,
            start_pos ? be_ssd_fnv1a_64(prompt_ids, size_t(prompt_len) * sizeof(*prompt_ids)) : 0,
            df2_restored ? 1ULL : 0ULL};
        int agree = 0;
        if (be_roce_agree_ctrl_64b(e->roce, vote, &agree) != BE_OK) {
            *out_len = 0;
            return BE_ERR_COMM_FAILED;
        }
        if (!agree) {
            be_engine_reset_state(e);
            start_pos = st.prefix_hit_tokens = 0;
            hit_key = 0;
            df2_restored = false;
        }
    }
    const auto vote_time = std::chrono::steady_clock::now() - t_vote;

    const bool use_df2 = (enable_ngram_spec != 0u) && e->df2.loaded;
    if (use_df2) {
        if (df2_restored) {
            e->df2.kv_len = start_pos;
        } else {
            e->df2.reset_kv();
        }
        e->df2.reset_active_vocab();
        const uint32_t df_max_k = std::min(15u, e->df2.block_size > 1u ? (e->df2.block_size - 1u) : 15u);
        e->df2.ctrl.reset(e->opts.draft_k > 0u ? std::min(e->opts.draft_k, df_max_k) : df_max_k);
        e->df2.note_tokens(prompt_ids, prompt_len);
    }

    const bool want_boundary_snap = has_rec && (start_pos < seq) &&
        ((pay && e->has_ssd_cache) || (!start_pos && use_file));
    bool boundary_saved = false;

    e->prof_reset_phase();
    auto t_pf0 = std::chrono::steady_clock::now() - vote_time;

    auto run_prefill_span = [&](uint32_t span_lo, uint32_t span_hi, bool final_logits) -> int32_t {
        e->prefill_total_len = span_hi;
        uint32_t rem = span_hi - span_lo;
        uint32_t cur = span_lo;
        while (rem > 0u) {
            if (spark_is_cancelled(e)) {
                e->prefill_total_len = 0u;
                return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_CANCELLED;
            }
            const uint32_t eff_max_m = e->exact_prefill_parity ? std::min<uint32_t>(e->max_m, 16u) : e->max_m;
            const uint32_t chunk = std::min(rem, eff_max_m);
            const bool is_last = final_logits && (rem == chunk);
            const bool need_df_chunk = use_df2 && (cur + chunk + e->df2.sliding_window > prompt_len);
            if (!put_tokens(e, prompt_ids + cur, chunk)) { e->prefill_total_len = 0u; return BE_ERR_DISPATCH_FAILED; }
            if (!forward_causal_internal(e, e->d_tok_in, chunk, cur, nullptr, 0u, is_last, need_df_chunk, prompt_ids + cur)) {
                e->prefill_total_len = 0u;
                return BE_ERR_COMM_FAILED;
            }
            if (e->frontier_kind == 3u && e->ling33_rt && enable_ngram_spec && e->ling33_rt->has_native_spec()) {
                e->ling33_rt->dspark_commit_taps(e, cur, chunk);
            } else if (e->frontier_kind == 5u && e->glm54_rt && enable_ngram_spec && e->glm54_rt->has_native_spec()) {
                e->glm54_rt->commit_taps(e, cur, chunk);
            } else if (e->frontier_kind == 6u && e->kimi31_rt && enable_ngram_spec && e->kimi31_rt->has_native_spec()) {
                e->kimi31_rt->dflash_commit_taps(e, cur, chunk);
            } else if (e->frontier_kind == 8u && e->inkling2_rt && enable_ngram_spec && e->inkling2_rt->has_native_spec()) {
                e->inkling2_rt->mtp_commit_taps(e, cur, chunk);
            }
            if (need_df_chunk) {
                df2_commit_taps(e, chunk);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
            } else if (use_df2) {
                e->df2.kv_len += chunk;
            }
            cur += chunk;
            rem -= chunk;
        }
        e->prefill_total_len = 0u;
        return BE_OK;
    };

    if (want_boundary_snap) {
        /* Phase A: advance KV + recurrent/conv/SWA-ring/frontier state to exact `seq = prompt_len - 1`! */
        const int32_t rc_a = run_prefill_span(start_pos, seq, false);
        if (rc_a != BE_OK) return rc_a;
        const bool df2_win_b = use_df2 && (start_pos == 0u || df2_restored) && (e->df2.kv_len == seq);
        if (e->has_ssd_cache) {
            (void)spark_save_delta_pool_slot(e, 0u, prompt_ids, seq, start_pos, nullptr, df2_win_b, nullptr, &st.ssd_save_ms);
            boundary_saved = true;
        } else if (!start_pos && use_file) {
            if (save_prefix(e, ssd_prefix_path, seq, &st.ssd_save_ms, prompt_ids) == BE_OK && df2_prefix_on && df2_win_b) {
                const std::string df2_path = std::string(ssd_prefix_path) + ".df2kv";
                double df2_ms = 0.0;
                if (save_df2_prefix_file(e, df2_path.c_str(), seq, &df2_ms, prompt_ids) == BE_OK) {
                    st.ssd_save_ms += df2_ms;
                }
            }
            boundary_saved = true;
        }
        /* Phase B: execute final prompt token `seq` at exact RoPE position `prompt_len - 1`! */
        const int32_t rc_b = run_prefill_span(seq, prompt_len, true);
        if (rc_b != BE_OK) return rc_b;
    } else {
        const int32_t rc_pf = run_prefill_span(start_pos, prompt_len, true);
        if (rc_pf != BE_OK) return rc_pf;
    }

    int32_t next_tok = 0;
    if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
    e->prof_flush_synced();
    if (!check_roce_synced(e, "prefill_sync")) return BE_ERR_COMM_FAILED;
    if (use_df2) e->df2.note_token(next_tok);
    auto t_pf1 = std::chrono::steady_clock::now();
    st.ttft_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
    uint32_t pf_toks = prompt_len - start_pos;
    st.prefill_tok_s = (st.ttft_ms > 0.0) ? (static_cast<double>(pf_toks) / (st.ttft_ms / 1000.0)) : 0.0;
    e->prof_print("prefill", st.ttft_ms, 1u);

    const bool df2_window_exact = use_df2 && (start_pos == 0u || df2_restored) && (e->df2.kv_len == prompt_len);
    if (!boundary_saved && start_pos < seq && pay && e->has_ssd_cache) {
        if (start_pos > 0u) {
            /* Turn k > 1 partial hit: write ONLY incremental row-delta `[start_pos .. seq)`! */
            (void)spark_save_delta_pool_slot(e, 0u, prompt_ids, seq, start_pos, nullptr,
                                             df2_window_exact && df2_prefix_on, nullptr, &st.ssd_save_ms);
        } else {
            /* Cold miss pure-attention base anchor + optional 4K/256-token zero-copy iov checkpoint
             * via pinned `BeAsyncSsdFlusher` + dedicated `d2h_stream` (`< 2 ms` foreground!). */
            auto t0 = std::chrono::steady_clock::now();
            e->ssd_flusher.drain();
            const uint64_t main_aligned = be_ssd_align_up(sizeof(be_ssd_entry_hdr_t) + kv_pay);
            if (main_aligned <= e->ssd_cache.budget_bytes) {
                uint8_t* stage_main = e->ssd_flusher.acquire_main_staging(kv_pay);
                if (stage_main) {
                    BeAsyncSsdFlusher::FlushJob job{};
                    const uint64_t save_parent = hit_key ? hit_key : parent_key;
                    job.pfx_key      = pfx_key;
                    job.save_parent  = save_parent;
                    job.seq          = seq;
                    job.model_tag    = e->prefix_model;
                    job.tok_lo       = pfx_tok_lo;
                    job.tok_hi       = pfx_tok_hi;
                    job.main_bytes   = kv_pay;
                    job.is_bekd      = false;
                    job.validate_eng = e;
                    job.prepare_fn   = &spark_flusher_prepare_after_d2h;
                    job.kv_rows      = seq;
                    job.kv_off       = 0u;
                    job.kv_bytes     = kv_pay;

                    const uint32_t ckpt_n = (seq >= 4096u) ? (seq & ~4095u) : (seq & ~255u);
                    if (ckpt_n > 0u && ckpt_n < seq && ckpt_n != start_pos) {
                        const size_t ckpt_pay = prefix_bytes(e, ckpt_n);
                        const uint64_t need_2x = main_aligned +
                                                 be_ssd_align_up(sizeof(be_ssd_entry_hdr_t) + ckpt_pay);
                        if (ckpt_pay > 0u && e->ssd_cache.budget_bytes >= need_2x) {
                            job.has_ckpt     = true;
                            job.ckpt_n       = ckpt_n;
                            job.ckpt_key     = e->prefix_model ^ be_ssd_fnv1a_64(prompt_ids, static_cast<size_t>(ckpt_n) * sizeof(*prompt_ids));
                            job.ckpt_parent  = (hit_key && start_pos < ckpt_n) ? hit_key : 0u;
                            be_ssd_hash_tokens_128(prompt_ids, ckpt_n, e->prefix_model, &job.ckpt_lo, &job.ckpt_hi);
                            job.ckpt_pay     = ckpt_pay;
                            job.ckpt_need_2x = need_2x;
                            prefix_slice_layout(e, &job.slice_blocks, &job.slice_data_stride, &job.slice_scale_stride);
                        }
                    }

                    uint8_t* stage_df2 = nullptr;
                    size_t df2_pay = 0u;
                    uint64_t df2_both = 0ULL;
                    if (df2_window_exact && df2_prefix_on) {
                        df2_pay = df2_prefix_bytes(e, seq);
                        df2_both = main_aligned + be_ssd_align_up(sizeof(be_ssd_entry_hdr_t) + df2_pay);
                        if (df2_pay > 0u && df2_both <= e->ssd_cache.low_watermark_bytes) {
                            stage_df2 = e->ssd_flusher.acquire_df2_staging(df2_pay);
                        }
                    }

                    bool d2h_ok = false;
#if defined(__CUDACC__)
                    if (BeAsyncSsdFlusher::async_flush_enabled() &&
                        e->frontier_kind == 0u &&
                        e->ssd_flusher.has_d2h_stream() &&
                        e->ssd_flusher.begin_async_d2h(e->stream)) {
                        cudaStream_t d2h_s = e->ssd_flusher.d2h_stream();
                        bool enq_ok = true;
                        if (stage_df2 != nullptr && df2_pay > 0u) {
                            if (copy_df2_prefix_enqueue(e, seq, stage_df2, false, d2h_s) &&
                                e->ssd_flusher.fence_compute_after_state_d2h(e->stream)) {
                                constexpr uint64_t kDf2Salt = 0x4446324B56504658ULL;
                                job.has_df2        = true;
                                job.df2_key        = pfx_key ^ kDf2Salt;
                                job.df2_parent     = save_parent ? (save_parent ^ kDf2Salt) : 0ULL;
                                job.df2_model      = e->prefix_model ^ df2_prefix_sig(e->df2) ^ kDf2Salt;
                                job.df2_bytes      = df2_pay;
                                job.df2_both_bytes = df2_both;
                            } else {
                                enq_ok = false;
                            }
                        }
                        if (enq_ok) {
                            enq_ok = copy_prefix_range_slot_enqueue(e, 0u, 0u, seq, stage_main, false, d2h_s);
                        }
                        if (enq_ok && e->ssd_flusher.record_d2h_done()) {
                            job.needs_d2h_sync = true;
                            d2h_ok = true;
                        } else {
                            (void)cudaStreamSynchronize(d2h_s);
                        }
                    }
#endif
                    if (!d2h_ok) {
                        if (copy_prefix(e, seq, stage_main, false)) {
                            job.prepare_fn = nullptr;
                            if (stage_df2 != nullptr && df2_pay > 0u &&
                                copy_df2_prefix(e, seq, stage_df2, false) &&
                                spark_check_bf16_finite(reinterpret_cast<const uint16_t*>(stage_df2), df2_pay / sizeof(uint16_t))) {
                                constexpr uint64_t kDf2Salt = 0x4446324B56504658ULL;
                                job.has_df2        = true;
                                job.df2_key        = pfx_key ^ kDf2Salt;
                                job.df2_parent     = save_parent ? (save_parent ^ kDf2Salt) : 0ULL;
                                job.df2_model      = e->prefix_model ^ df2_prefix_sig(e->df2) ^ kDf2Salt;
                                job.df2_bytes      = df2_pay;
                                job.df2_both_bytes = df2_both;
                            }
                            d2h_ok = true;
                        }
                    }
                    if (d2h_ok) {
                        if (BeAsyncSsdFlusher::async_flush_enabled()) {
                            e->ssd_flusher.submit_async(job);
                        } else {
                            e->ssd_flusher.execute_sync(job);
                        }
                    }
                }
            }
            st.ssd_save_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    } else if (!boundary_saved && !start_pos && use_file) {
        if (save_prefix(e, ssd_prefix_path, seq, &st.ssd_save_ms, prompt_ids) == BE_OK && df2_prefix_on) {
            const std::string df2_path = std::string(ssd_prefix_path) + ".df2kv";
            if (df2_window_exact) {
                double df2_ms = 0.0;
                if (save_df2_prefix_file(e, df2_path.c_str(), seq, &df2_ms, prompt_ids) == BE_OK) {
                    st.ssd_save_ms += df2_ms;
                }
            } else {
                ::unlink(df2_path.c_str());
            }
        }
    }
    auto fill_ssd_stats = [&]() {
        if (e->has_ssd_cache) {
            be_ssd_cache_stats_t cs{};
            e->ssd_flusher.get_stats_snapshot(&cs);
            st.ssd_evictions = cs.evictions;
            st.ssd_recycled_slabs = cs.recycled_slabs;
            st.ssd_used_mb = static_cast<double>(cs.used_bytes) / (1024.0 * 1024.0);
        }
    };

    // Keep prefill and prefix-cache timing for a zero-token request.
    if (max_new_tokens == 0) {
        fill_ssd_stats();
        *out_len = 0;
        if (out_stats) *out_stats = st;
        return BE_OK;
    }

    /* 2. Decode (with optional CUDA Graph for M=1 or Rule-0 N-gram SpecDec) */
    std::vector<int32_t> history(prompt_ids, prompt_ids + prompt_len);
    uint32_t gen = 0;
    out_tokens[gen++] = next_tok;
    history.push_back(next_tok);
    uint32_t pos = prompt_len;

    const bool can_graph = (e->opts.use_cuda_graph != 0) && !e->prof_enabled &&
                           (e->info.num_experts == 0) && !enable_ngram_spec;
    if (can_graph && !e->graph_ready) {
        e->h_pos_pin[0] = static_cast<int32_t>(pos);
        e->h_tok_pin[0] = next_tok;
        if (!put_position(e, e->h_pos_pin) || !put_tokens(e, e->h_tok_pin, 1u) ||
            cudaStreamSynchronize(e->stream) != cudaSuccess) {
            return BE_ERR_DISPATCH_FAILED;
        }
        uint64_t l0 = e->cur_launches;
        if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
            if (!forward_causal_internal(e, e->d_tok_in, 1u, 0u, e->d_pos_dev, 0u, true)) {
                cudaGraph_t bad_g = nullptr;
                cudaStreamEndCapture(e->stream, &bad_g);
                if (bad_g) cudaGraphDestroy(bad_g);
                return BE_ERR_COMM_FAILED;
            }
            k_eng_step_pos<<<1, 1, 0, e->stream>>>(e->d_pos_dev);
            // Without this copy every launch would repeat the first token.
            if (cudaMemcpyAsync(e->d_tok_in, e->d_argmax, 4, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                cudaGraph_t bad_g = nullptr;
                cudaStreamEndCapture(e->stream, &bad_g);
                if (bad_g) cudaGraphDestroy(bad_g);
                return BE_ERR_DISPATCH_FAILED;
            }
            if (cudaStreamEndCapture(e->stream, &e->decode_graph) == cudaSuccess &&
                cudaGraphInstantiate(&e->decode_exec, e->decode_graph, nullptr, nullptr, 0) == cudaSuccess) {
                e->graph_node_launches = (e->cur_launches - l0) + 1u;
                e->graph_ready = true;
            }
        }
        e->cur_launches = l0;
    }

    /* RAII recurrent state snapshot shared by DFlash2 and N-gram SpecDec (rolls back ShortConv & GDN on draft rejection). */
    struct RecurrentStateGuard {
        bool has_rec = false;
        bool has_rec_layers = false;
        bool ok = true;
        uint8_t* d_snap = nullptr;
        ~RecurrentStateGuard() { if (d_snap) cudaFree(d_snap); }
        void init(const be_engine* eng) {
            has_rec = false;
            has_rec_layers = false;
            ok = true;
            size_t rec_bytes = 0;
            for (const auto& L : eng->layers) {
                if (L.kind == LAYER_SHORTCONV && L.d_sc_state && L.sc_k > 1u) {
                    has_rec = true;
                    has_rec_layers = true;
                    rec_bytes += static_cast<size_t>(eng->info.hidden_size) * (L.sc_k - 1u) * 4;
                } else if (L.kind == LAYER_GDN && L.d_gdn_ssm_st) {
                    has_rec = true;
                    has_rec_layers = true;
                    uint32_t cdim = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
                    if (L.d_gdn_conv_st && L.gdn_conv_k > 1u) rec_bytes += static_cast<size_t>(cdim) * (L.gdn_conv_k - 1u) * 4;
                    rec_bytes += static_cast<size_t>(L.gdn_hv) * L.gdn_dk * L.gdn_dv * 4;
                }
            }
            if (has_rec && rec_bytes > 0) {
                if (cudaMalloc(&d_snap, rec_bytes) != cudaSuccess || !d_snap) {
                    d_snap = nullptr;
                    has_rec = false;
                    ok = false;
                }
            }
        }
        bool copy(be_engine* eng, bool to_snap) const {
            if (!d_snap) return !has_rec;
            bool copied = true;
            size_t off = 0;
            for (auto& L : eng->layers) {
                if (L.kind == LAYER_SHORTCONV && L.d_sc_state && L.sc_k > 1u) {
                    size_t nb = static_cast<size_t>(eng->info.hidden_size) * (L.sc_k - 1u) * 4;
                    if (to_snap) copied &= cudaMemcpyAsync(d_snap + off, L.d_sc_state, nb, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess;
                    else         copied &= cudaMemcpyAsync(L.d_sc_state, d_snap + off, nb, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess;
                    off += nb;
                } else if (L.kind == LAYER_GDN && L.d_gdn_ssm_st) {
                    uint32_t cdim = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
                    if (L.d_gdn_conv_st && L.gdn_conv_k > 1u) {
                        size_t nb = static_cast<size_t>(cdim) * (L.gdn_conv_k - 1u) * 4;
                        if (to_snap) copied &= cudaMemcpyAsync(d_snap + off, L.d_gdn_conv_st, nb, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess;
                        else         copied &= cudaMemcpyAsync(L.d_gdn_conv_st, d_snap + off, nb, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess;
                        off += nb;
                    }
                    size_t sb = static_cast<size_t>(L.gdn_hv) * L.gdn_dk * L.gdn_dv * 4;
                    if (to_snap) copied &= cudaMemcpyAsync(d_snap + off, L.d_gdn_ssm_st, sb, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess;
                    else         copied &= cudaMemcpyAsync(L.d_gdn_ssm_st, d_snap + off, sb, cudaMemcpyDeviceToDevice, eng->stream) == cudaSuccess;
                    off += sb;
                }
            }
            return copied;
        }
    };

    RecurrentStateGuard rec_guard;
    bool rec_spec_ok = true;
    const bool want_local_spec = !(can_graph && e->graph_ready) &&
        (use_df2 || (enable_ngram_spec != 0u && e->frontier_kind == 0u));
    if (want_local_spec) {
        rec_guard.init(e);
        rec_spec_ok = rec_guard.ok;
        if (!rec_spec_ok) {
            fprintf(stderr, "Spark: warning: not enough memory for recurrent rollback snapshot; disabling speculation\n");
        }
        if (rec_guard.has_rec_layers && e->roce && e->opts.tp_world_size > 1u) {
            const uint64_t vote[8] = {rec_spec_ok ? 1ULL : 0ULL};
            int agree = 0;
            if (be_roce_agree_ctrl_64b(e->roce, vote, &agree) != BE_OK) {
                *out_len = 0;
                return BE_ERR_COMM_FAILED;
            }
            if (!agree) rec_spec_ok = false;
        }
    }

    bool frontier_spec_ok = true;
    if (!(can_graph && e->graph_ready) && enable_ngram_spec != 0u && !prepare_frontier_rollback(e, &frontier_spec_ok)) {
        *out_len = 0;
        return BE_ERR_COMM_FAILED;
    }

    e->prof_reset_phase();
    uint32_t dec_steps = 0;
    auto t_dec0 = std::chrono::steady_clock::now();
    if (can_graph && e->graph_ready) {
        e->h_pos_pin[0] = static_cast<int32_t>(pos);
        e->h_tok_pin[0] = next_tok;
        if (!put_position(e, e->h_pos_pin) ||
            !put_tokens(e, e->h_tok_pin, 1u)) {
            return BE_ERR_DISPATCH_FAILED;
        }
        while (gen < max_new_tokens && pos + 1 < e->opts.max_seq_len) {
            if (e->is_eos(next_tok, eos_token_id)) break;
            if (cudaGraphLaunch(e->decode_exec, e->stream) != cudaSuccess) return BE_ERR_DISPATCH_FAILED;
            e->cur_launches += e->graph_node_launches;
            ++dec_steps;
            if (!get_tokens(e, e->h_out_pin, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!check_roce_synced(e, "decode_graph_sync")) return BE_ERR_COMM_FAILED;
            next_tok = e->h_out_pin[0];
            out_tokens[gen++] = next_tok;
            ++pos;
        }
    } else if (use_df2 && rec_spec_ok) {
        /* Live 5-Layer DFlash2 Block-Diffusion + Prompt-Lookup Hybrid Speculative Decoding
         * with 0-ULP Full-Vocab Target Verification (`--spec 0` == `--spec 1`) & Recurrent State Rollback! */
        std::vector<int32_t> draft;
        while (gen < max_new_tokens && pos + 1u < e->opts.max_seq_len) {
            if (e->is_eos(next_tok, eos_token_id)) break;
            const uint32_t rem_tok = max_new_tokens - gen;
            const uint32_t ctx_rem = e->opts.max_seq_len - 1u - pos;
            const uint32_t budget  = std::min(rem_tok, ctx_rem);

            uint32_t K = e->df2.ctrl.choose_depth(budget, e->opts.draft_k);
            if (e->roce && e->opts.tp_world_size > 1u && e->opts.draft_k == 0u) {
                /* Lockstep adaptive K across all TP=2/3/4 ranks so no rank diverges on graph capture or collective size! */
                uint32_t ctrl_k[16]{};
                ctrl_k[0] = K;
                check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, ctrl_k), "df2_k_sync");
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                K = ctrl_k[0];
            }
            bool used_lookup = false;
            double draft_ms = 0.0;
            draft.clear();
            e->graph_record_ms = 0.0;

            if (K > 0u && e->opts.draft_k == 0u && budget > 1u) {
                const uint32_t lk_cap = std::min<uint32_t>(15u, budget - 1u);
                const uint32_t lk = e->df2.ctrl.try_prompt_lookup(history, lk_cap, draft);
                if (lk >= 4u) {
                    K = lk;
                    used_lookup = true;
                }
            }
            if (K > 0u && !used_lookup) {
                auto td0 = std::chrono::steady_clock::now();
                e->prof_mark(be_engine::PB_DRAFT);
                df2_propose(e, next_tok, K, draft);
                e->prof_mark(be_engine::PB_NONE);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                draft_ms -= e->graph_record_ms; /* recording happens once per width */
                K = static_cast<uint32_t>(draft.size());
            }

            if (K > 0u) {
                auto tv0 = std::chrono::steady_clock::now();
                const double draft_record_ms = e->graph_record_ms;
                const uint32_t W = K + 1u;
                st.spec_draft_tokens += K;
                e->h_tok_pin[0] = next_tok;
                for (uint32_t j = 0u; j < K; ++j) e->h_tok_pin[j + 1u] = draft[j];
                e->h_pos_pin[0] = static_cast<int32_t>(pos);

                if (rec_guard.has_rec && !rec_guard.copy(e, true)) return BE_ERR_DISPATCH_FAILED;

                const bool can_vgraph = (e->opts.use_cuda_graph != 0) && !e->prof_enabled &&
                                        (e->info.num_experts == 0) && (W >= 2u && W <= 16u);
                if (can_vgraph && !e->verify_graph_ready[W]) {
                    (void)e->df2.ensure_taps(W);
                    if (!put_position(e, e->h_pos_pin) || !put_tokens(e, e->h_tok_pin, W) ||
                        cudaStreamSynchronize(e->stream) != cudaSuccess) {
                        return BE_ERR_DISPATCH_FAILED;
                    }
                    const auto tg0 = std::chrono::steady_clock::now();
                    const uint64_t l0 = e->cur_launches;
                    if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                        if (!forward_causal_internal(e, e->d_tok_in, W, 0u, e->d_pos_dev, 0u, false, true)) {
                            cudaGraph_t bad_g = nullptr;
                            cudaStreamEndCapture(e->stream, &bad_g);
                            if (bad_g) cudaGraphDestroy(bad_g);
                            return BE_ERR_COMM_FAILED;
                        }
                        const uint32_t nloops = std::max(e->num_loops, 1u);
                        const float* head_in = e->d_x;
                        if (nloops == 1u || e->skip_loop_final_norm) {
                            k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(
                                e->d_x, e->d_final_norm, e->d_norm, W, e->info.hidden_size, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
                            e->cur_launches++;
                            head_in = e->d_norm;
                        }
                        run_lm_head_argmax(e, head_in, W);
                        if (e->roce_fault) {
                            cudaGraph_t bad_g = nullptr;
                            cudaStreamEndCapture(e->stream, &bad_g);
                            if (bad_g) cudaGraphDestroy(bad_g);
                            return BE_ERR_COMM_FAILED;
                        }
                        if (cudaStreamEndCapture(e->stream, &e->verify_graphs[W]) == cudaSuccess &&
                            cudaGraphInstantiate(&e->verify_execs[W], e->verify_graphs[W], nullptr, nullptr, 0) == cudaSuccess) {
                            e->verify_graph_launches[W] = e->cur_launches - l0;
                            e->verify_graph_ready[W] = true;
                        }
                    }
                    e->cur_launches = l0;
                    e->graph_record_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
                }

                if (can_vgraph && e->verify_graph_ready[W]) {
                    if (!put_position(e, e->h_pos_pin) ||
                        !put_tokens(e, e->h_tok_pin, W) ||
                        cudaGraphLaunch(e->verify_execs[W], e->stream) != cudaSuccess) {
                        return BE_ERR_DISPATCH_FAILED;
                    }
                    e->cur_launches += e->verify_graph_launches[W];
                } else {
                    if (!put_tokens(e, e->h_tok_pin, W)) return BE_ERR_DISPATCH_FAILED;
                    e->prof_in_verify = true;
                    if (!forward_causal_internal(e, e->d_tok_in, W, pos, nullptr, 0u, false, true)) {
                        e->prof_in_verify = false;
                        return BE_ERR_COMM_FAILED;
                    }

                    e->prof_mark(be_engine::PB_VERIFY);
                    const uint32_t nloops = std::max(e->num_loops, 1u);
                    const float* head_in = e->d_x;
                    if (nloops == 1u || e->skip_loop_final_norm) {
                        k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(
                            e->d_x, e->d_final_norm, e->d_norm, W, e->info.hidden_size, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
                        e->cur_launches++;
                        head_in = e->d_norm;
                    }
                    run_lm_head_argmax(e, head_in, W);
                    e->prof_mark(be_engine::PB_NONE);
                    e->prof_in_verify = false;
                    if (e->roce_fault) return BE_ERR_COMM_FAILED;
                }
                ++dec_steps;
                if (!get_tokens(e, e->h_out_pin, W)) return BE_ERR_DISPATCH_FAILED;
                e->prof_flush_synced();
                if (!check_roce_synced(e, "verify_sync")) return BE_ERR_COMM_FAILED;
                const int32_t* preds = e->h_out_pin;
                const double verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count()
                                       - (e->graph_record_ms - draft_record_ms);

                uint32_t accepted = 0;
                int32_t bonus = preds[0];
                bool hit_eos = false;
                for (uint32_t j = 0; j <= K; ++j) {
                    const int32_t pred = preds[j];
                    if (j < K && pred == draft[j]) {
                        ++accepted;
                        e->df2.note_token(pred);
                        if (gen < max_new_tokens) { out_tokens[gen++] = pred; history.push_back(pred); }
                        if (e->is_eos(pred, eos_token_id)) { bonus = pred; hit_eos = true; break; }
                    } else {
                        bonus = pred;
                        e->df2.note_token(pred);
                        if (gen < max_new_tokens) { out_tokens[gen++] = pred; history.push_back(pred); }
                        if (e->is_eos(pred, eos_token_id)) hit_eos = true;
                        break;
                    }
                }
                /* Roll back ShortConv / GDN recurrent state on draft rejection and replay accepted + 1 tokens. */
                if (accepted < K && rec_guard.has_rec) {
                    if (!rec_guard.copy(e, false) || !put_tokens(e, e->h_tok_pin, accepted + 1u)) return BE_ERR_DISPATCH_FAILED;
                    if (!forward_causal_internal(e, e->d_tok_in, accepted + 1u, pos, nullptr, 0u, false, true)) {
                        return BE_ERR_COMM_FAILED;
                    }
                }
                if (!hit_eos && gen < max_new_tokens && pos + accepted + 2u < e->opts.max_seq_len) {
                    df2_commit_taps(e, accepted + 1u);
                    if (e->roce_fault) return BE_ERR_COMM_FAILED;
                }
                e->df2.ctrl.observe_spec(K, accepted, draft_ms, verify_ms, used_lookup);
                st.spec_accepted_tokens += accepted;
                pos += accepted + 1u;
                next_tok = bonus;
            } else {
                auto ta0 = std::chrono::steady_clock::now();
                if (!put_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
                if (!forward_causal_internal(e, e->d_tok_in, 1u, pos, nullptr, 0u, true, true)) return BE_ERR_COMM_FAILED;
                df2_commit_taps(e, 1u);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                ++dec_steps;
                if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
                e->prof_flush_synced();
                if (!check_roce_synced(e, "df2_ar_sync")) return BE_ERR_COMM_FAILED;
                const double ar_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
                e->df2.ctrl.observe_ar(ar_ms);
                e->df2.note_token(next_tok);
                out_tokens[gen++] = next_tok;
                history.push_back(next_tok);
                ++pos;
            }
        }
    } else if (enable_ngram_spec != 0u && frontier_spec_ok && (
        (e->frontier_kind == 1u && e->qwen4_rt  && e->qwen4_rt->has_native_spec()) ||
        (e->frontier_kind == 2u && e->hy41_rt   && e->hy41_rt->has_native_spec()) ||
        (e->frontier_kind == 3u && e->ling33_rt && e->ling33_rt->has_native_spec()) ||
        (e->frontier_kind == 4u && e->ds41_rt   && e->ds41_rt->has_native_spec()) ||
        (e->frontier_kind == 5u && e->glm54_rt    && e->glm54_rt->has_native_spec()) ||
        (e->frontier_kind == 6u && e->kimi31_rt   && e->kimi31_rt->has_native_spec()) ||
        (e->frontier_kind == 7u && e->mistral5_rt && e->mistral5_rt->has_native_spec()) ||
        (e->frontier_kind == 8u && e->inkling2_rt && e->inkling2_rt->has_native_spec()))) {
        // These native calls bypass forward_causal_internal's position update.
        e->slot_recurrent_pos[0] = 0u;
        // Mistral 5 and Inkling-2 have read an accepted guess that ends the reply; the count of words doesn't show it.
        bool end_word_read = false;
        if (e->frontier_kind == 1u && e->qwen4_rt) {
            /* Qwen4 Native 1-Step MTP Speculative Decoding (0-ULP Greedy AR Parity!) */
            while (gen < max_new_tokens && pos + 1u < e->opts.max_seq_len) {
                if (e->is_eos(next_tok, eos_token_id)) break;
                int32_t emitted[2] = {0, 0};
                uint32_t n_emit = 0u;
                bool accepted = false;
                if (!e->qwen4_rt->generate_mtp_spec(e, next_tok, pos, emitted, n_emit, accepted,
                                                    eos_token_id, max_new_tokens - gen)) {
                    return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_DISPATCH_FAILED;
                }
                if (!check_roce_synced(e, "qwen4_mtp_sync")) return BE_ERR_COMM_FAILED;
                ++dec_steps;
                st.spec_draft_tokens += 1u;
                if (accepted) st.spec_accepted_tokens += 1u;
                for (uint32_t k = 0u; k < n_emit && gen < max_new_tokens; ++k) {
                    out_tokens[gen++] = emitted[k];
                    history.push_back(emitted[k]);
                    next_tok = emitted[k];
                    ++pos;
                    if (e->is_eos(next_tok, eos_token_id)) break;
                }
            }
        } else if (e->frontier_kind == 8u && e->inkling2_rt) {
            /* Inkling-2-Mini Native `mtp.safetensors` Speculative Decoding (0-ULP Greedy AR Parity + Zero-Replay Conv Rollback!) */
            while (gen < max_new_tokens && pos + 1u < e->opts.max_seq_len) {
                if (e->is_eos(next_tok, eos_token_id)) break;
                int32_t emitted[8]{};
                uint32_t n_emit = 0u, n_draft = 0u, n_acc = 0u;
                const uint32_t max_em = std::min<uint32_t>(8u, max_new_tokens - gen);
                if (!e->inkling2_rt->generate_mtp_spec(e, next_tok, pos, max_em, eos_token_id, emitted, n_emit, n_draft, n_acc)) {
                    return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_DISPATCH_FAILED;
                }
                ++dec_steps;
                st.spec_draft_tokens += n_draft;
                st.spec_accepted_tokens += n_acc;
                end_word_read = (n_emit == n_acc);
                for (uint32_t k = 0u; k < n_emit && gen < max_new_tokens; ++k) {
                    out_tokens[gen++] = emitted[k];
                    history.push_back(emitted[k]);
                    next_tok = emitted[k];
                    ++pos;
                    if (e->is_eos(next_tok, eos_token_id)) break;
                }
            }
        } else if (e->frontier_kind == 2u && e->hy41_rt) {
            /* Hy4.1 Native DFly2.1 Speculative Decoding (0-ULP Greedy AR Parity!) */
            std::vector<int32_t> draft, verify_in;
            const uint32_t max_k = (e->opts.draft_k > 0u) ? std::min<uint32_t>(e->opts.draft_k, 7u) : 5u;
            while (gen < max_new_tokens && pos + 1u < e->opts.max_seq_len) {
                if (e->is_eos(next_tok, eos_token_id)) break;
                const uint32_t rem_tok = max_new_tokens - gen;
                const uint32_t ctx_rem = e->opts.max_seq_len - 1u - pos;
                const uint32_t K = std::min(max_k, (std::min(rem_tok, ctx_rem) > 1u) ? (std::min(rem_tok, ctx_rem) - 1u) : 0u);
                draft.clear();
                if (K > 0u && e->hy41_rt->dfly_propose(e, next_tok, pos, K, draft) && !draft.empty()) {
                    const uint32_t kd = static_cast<uint32_t>(draft.size());
                    const uint32_t W  = kd + 1u;
                    st.spec_draft_tokens += kd;
                    verify_in.clear();
                    verify_in.push_back(next_tok);
                    for (int32_t dt : draft) verify_in.push_back(dt);
                    if (!put_tokens(e, verify_in.data(), W)) return BE_ERR_DISPATCH_FAILED;
                    if (!e->hy41_rt->forward_rows(e, e->d_tok_in, verify_in.data(), W, pos, nullptr, false)) return BE_ERR_COMM_FAILED;
                    run_lm_head_argmax(e, e->d_x, W);
                    if (e->roce_fault) return BE_ERR_COMM_FAILED;
                    int32_t preds[17]{};
                    if (!get_tokens(e, preds, W)) return BE_ERR_DISPATCH_FAILED;
                    if (!check_roce_synced(e, "hy41_verify_sync")) return BE_ERR_COMM_FAILED;
                    ++dec_steps;
                    uint32_t acc = 0u;
                    int32_t bonus = preds[0];
                    for (uint32_t j = 0u; j <= kd; ++j) {
                        int32_t p = preds[j];
                        if (j < kd && p == draft[j]) {
                            ++acc;
                            if (gen < max_new_tokens) { out_tokens[gen++] = p; history.push_back(p); }
                            if (e->is_eos(p, eos_token_id)) { bonus = p; break; }
                        } else {
                            bonus = p;
                            if (gen < max_new_tokens) { out_tokens[gen++] = p; history.push_back(p); }
                            break;
                        }
                    }
                    st.spec_accepted_tokens += acc;
                    pos += acc + 1u;
                    next_tok = bonus;
                } else {
                    if (!check_roce_synced(e, "hy41_propose_sync")) return BE_ERR_COMM_FAILED;
                    if (!put_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
                    if (!e->hy41_rt->forward_rows(e, e->d_tok_in, &next_tok, 1u, pos, nullptr, true)) return BE_ERR_COMM_FAILED;
                    if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
                    if (!check_roce_synced(e, "hy41_ar_sync")) return BE_ERR_COMM_FAILED;
                    ++dec_steps;
                    out_tokens[gen++] = next_tok;
                    history.push_back(next_tok);
                    ++pos;
                }
            }
        } else if (e->frontier_kind == 3u && e->ling33_rt) {
            /* Ling-3.3 Native DSpark Speculative Decoding (Rule-0 Adaptive K=1..15 + 0-ULP Greedy Parity + KDA Rollback!) */
            std::vector<int32_t> draft, verify_in;
            while (gen < max_new_tokens && pos + 1u < e->opts.max_seq_len) {
                if (e->is_eos(next_tok, eos_token_id)) break;
                const uint32_t budget = std::min(max_new_tokens - gen, e->opts.max_seq_len - 1u - pos);
                uint32_t K = e->ling33_rt->choose_spec_depth(budget, e->opts.draft_k);
                if (e->roce && e->opts.tp_world_size > 1u && e->opts.draft_k == 0u) {
                    uint32_t ctrl_k[16]{};
                    ctrl_k[0] = K;
                    check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, ctrl_k), "l33_k_sync");
                    if (e->roce_fault) return BE_ERR_COMM_FAILED;
                    K = ctrl_k[0];
                }
                draft.clear();
                if (K > 0u && e->ling33_rt->dspark_propose(e, next_tok, pos, K, draft) && !draft.empty()) {
                    const uint32_t kd = static_cast<uint32_t>(draft.size());
                    const uint32_t W  = kd + 1u;
                    st.spec_draft_tokens += kd;
                    verify_in.clear();
                    verify_in.push_back(next_tok);
                    for (int32_t dt : draft) verify_in.push_back(dt);
                    if (!e->ling33_rt->save_recurrent_state(e, W)) return BE_ERR_DISPATCH_FAILED;
                    if (!put_tokens(e, verify_in.data(), W)) return BE_ERR_DISPATCH_FAILED;
                    if (!e->ling33_rt->forward_rows(e, e->d_tok_in, verify_in.data(), W, pos, nullptr, false, /*all_rows_argmax=*/true)) return BE_ERR_COMM_FAILED;
                    if (e->roce_fault) return BE_ERR_COMM_FAILED;
                    int32_t preds[17]{};
                    if (!get_tokens(e, preds, W)) return BE_ERR_DISPATCH_FAILED;
                    if (!check_roce_synced(e, "l33_verify_sync")) return BE_ERR_COMM_FAILED;
                    ++dec_steps;
                    uint32_t acc = 0u;
                    int32_t bonus = preds[0];
                    for (uint32_t j = 0u; j <= kd; ++j) {
                        int32_t p = preds[j];
                        if (j < kd && p == draft[j]) {
                            ++acc;
                            if (gen < max_new_tokens) { out_tokens[gen++] = p; history.push_back(p); }
                            if (e->is_eos(p, eos_token_id)) { bonus = p; break; }
                        } else {
                            bonus = p;
                            if (gen < max_new_tokens) { out_tokens[gen++] = p; history.push_back(p); }
                            break;
                        }
                    }
                    if (acc < kd) {
                        if (!e->ling33_rt->restore_recurrent_state(e)) return BE_ERR_DISPATCH_FAILED;
                        if (!put_tokens(e, verify_in.data(), acc + 1u)) return BE_ERR_DISPATCH_FAILED;
                        if (!e->ling33_rt->forward_rows(e, e->d_tok_in, verify_in.data(), acc + 1u, pos, nullptr, false)) return BE_ERR_COMM_FAILED;
                    }
                    e->ling33_rt->dspark_commit_taps(e, pos, acc + 1u);
                    e->ling33_rt->observe_spec(kd, acc);
                    st.spec_accepted_tokens += acc;
                    pos += acc + 1u;
                    next_tok = bonus;
                } else {
                    if (!check_roce_synced(e, "l33_propose_sync")) return BE_ERR_COMM_FAILED;
                    if (!put_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
                    if (!e->ling33_rt->forward_rows(e, e->d_tok_in, &next_tok, 1u, pos, nullptr, true)) return BE_ERR_COMM_FAILED;
                    e->ling33_rt->dspark_commit_taps(e, pos, 1u);
                    if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
                    if (!check_roce_synced(e, "l33_ar_sync")) return BE_ERR_COMM_FAILED;
                    ++dec_steps;
                    out_tokens[gen++] = next_tok;
                    history.push_back(next_tok);
                    ++pos;
                }
            }
        } else if (e->frontier_kind == 4u && e->ds41_rt) {
            /* DeepSeek-V4.1-1214 Native 3-Layer DSpark SpecDec (0-ULP Greedy AR Parity + <0.1ms Zero-Replay Rollback!) */
            while (gen < max_new_tokens && pos + 1u < e->opts.max_seq_len) {
                if (e->is_eos(next_tok, eos_token_id)) break;
                int32_t emitted[16]{};
                uint32_t n_emit = 0u, n_draft = 0u, n_acc = 0u;
                int32_t bonus = next_tok;
                const uint32_t max_em = std::min(max_new_tokens - gen, e->opts.max_seq_len - 1u - pos);
                if (!e->ds41_rt->dspark_step(e, next_tok, pos, max_em, eos_token_id, emitted, n_emit, n_draft, n_acc, bonus, &history))
                    return BE_ERR_COMM_FAILED;
                if (!check_roce_synced(e, "ds41_step_sync")) return BE_ERR_COMM_FAILED;
                ++dec_steps;
                st.spec_draft_tokens += n_draft;
                st.spec_accepted_tokens += n_acc;
                for (uint32_t k = 0u; k < n_emit && gen < max_new_tokens; ++k) {
                    out_tokens[gen++] = emitted[k];
                    history.push_back(emitted[k]);
                    next_tok = emitted[k];
                    ++pos;
                    if (e->is_eos(next_tok, eos_token_id)) break;
                }
            }
        } else if (e->frontier_kind == 8u && e->inkling2_rt) {
            /* Inkling-2-Mini Native `mtp.safetensors` Speculative Decoding (0-ULP Greedy AR Parity + Zero-Replay Conv Rollback!) */
            while (gen < max_new_tokens && pos + 1u < e->opts.max_seq_len) {
                if (e->is_eos(next_tok, eos_token_id)) break;
                int32_t emitted[8]{};
                uint32_t n_emit = 0u, n_draft = 0u, n_acc = 0u;
                const uint32_t max_em = std::min<uint32_t>(8u, max_new_tokens - gen);
                if (!e->inkling2_rt->generate_mtp_spec(e, next_tok, pos, max_em, eos_token_id, emitted, n_emit, n_draft, n_acc)) {
                    return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_DISPATCH_FAILED;
                }
                ++dec_steps;
                st.spec_draft_tokens += n_draft;
                st.spec_accepted_tokens += n_acc;
                end_word_read = (n_emit == n_acc);
                for (uint32_t k = 0u; k < n_emit && gen < max_new_tokens; ++k) {
                    out_tokens[gen++] = emitted[k];
                    history.push_back(emitted[k]);
                    next_tok = emitted[k];
                    ++pos;
                    if (e->is_eos(next_tok, eos_token_id)) break;
                }
            }
        } else if (e->frontier_kind == 5u && e->glm54_rt) {
            /* GLM-5.4 Native HD=64 DFlash2 SpecDec (0-ULP Greedy AR Parity + Rollback-Free SWA-128 Ring!) */
            std::vector<int32_t> draft;
            while (gen < max_new_tokens && pos + 1u < e->opts.max_seq_len) {
                if (e->is_eos(next_tok, eos_token_id)) break;
                const uint32_t budget = std::min(max_new_tokens - gen, e->opts.max_seq_len - 1u - pos);
                uint32_t K = e->glm54_rt->choose_spec_depth(budget, e->opts.draft_k);
                if (e->roce && e->opts.tp_world_size > 1u && e->opts.draft_k == 0u) {
                    uint32_t ctrl_k[16]{};
                    ctrl_k[0] = K;
                    check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, ctrl_k), "glm54_k_sync");
                    if (e->roce_fault) return BE_ERR_COMM_FAILED;
                    K = ctrl_k[0];
                }
                draft.clear();
                if (K > 0u && e->glm54_rt->propose_spec(e, next_tok, pos, K, draft) && !draft.empty()) {
                    int32_t emitted[17]{};
                    uint32_t n_emit = 0u, acc = 0u;
                    int32_t bonus = next_tok;
                    st.spec_draft_tokens += static_cast<uint32_t>(draft.size());
                    if (!e->glm54_rt->verify_and_commit(e, next_tok, pos, draft, eos_token_id, max_new_tokens - gen, emitted, n_emit, acc, bonus))
                        return BE_ERR_COMM_FAILED;
                    if (!check_roce_synced(e, "glm54_verify_sync")) return BE_ERR_COMM_FAILED;
                    ++dec_steps;
                    st.spec_accepted_tokens += acc;
                    for (uint32_t j = 0u; j < n_emit && gen < max_new_tokens; ++j) {
                        out_tokens[gen++] = emitted[j];
                        history.push_back(emitted[j]);
                    }
                    pos += acc + 1u;
                    next_tok = bonus;
                } else {
                    if (!check_roce_synced(e, "glm54_propose_sync")) return BE_ERR_COMM_FAILED;
                    if (!put_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
                    if (!e->glm54_rt->forward_rows(e, e->d_tok_in, &next_tok, 1u, pos, nullptr, true)) return BE_ERR_COMM_FAILED;
                    e->glm54_rt->commit_taps(e, pos, 1u);
                    if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
                    if (!check_roce_synced(e, "glm54_ar_sync")) return BE_ERR_COMM_FAILED;
                    ++dec_steps;
                    out_tokens[gen++] = next_tok;
                    history.push_back(next_tok);
                    ++pos;
                }
            }
        } else if (e->frontier_kind == 6u && e->kimi31_rt) {
            /* Kimi-K3.1 Native 5L MLA DFlash2 SpecDec (Rule-0 Adaptive K=1..8 2-Block Chaining + 0-ULP Parity + KDA Rollback!) */
            std::vector<int32_t> draft, verify_in;
            while (gen < max_new_tokens && pos + 1u < e->opts.max_seq_len) {
                if (e->is_eos(next_tok, eos_token_id)) break;
                const uint32_t budget = std::min(max_new_tokens - gen, e->opts.max_seq_len - 1u - pos);
                uint32_t K = e->kimi31_rt->choose_spec_depth(budget, e->opts.draft_k);
                if (e->roce && e->opts.tp_world_size > 1u && e->opts.draft_k == 0u) {
                    uint32_t ctrl_k[16]{};
                    ctrl_k[0] = K;
                    check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, ctrl_k), "k31_k_sync");
                    if (e->roce_fault) return BE_ERR_COMM_FAILED;
                    K = ctrl_k[0];
                }
                draft.clear();
                if (K > 0u && e->kimi31_rt->dflash_propose(e, next_tok, pos, K, draft) && !draft.empty()) {
                    const uint32_t kd = static_cast<uint32_t>(draft.size());
                    const uint32_t W  = kd + 1u;
                    st.spec_draft_tokens += kd;
                    verify_in.clear();
                    verify_in.push_back(next_tok);
                    for (int32_t dt : draft) verify_in.push_back(dt);
                    if (!e->kimi31_rt->save_recurrent_state(e, W)) return BE_ERR_DISPATCH_FAILED;
                    if (!put_tokens(e, verify_in.data(), W)) return BE_ERR_DISPATCH_FAILED;
                    if (!e->kimi31_rt->forward_rows(e, e->d_tok_in, verify_in.data(), W, pos, nullptr, false)) return BE_ERR_COMM_FAILED;
                    k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(
                        e->d_x, e->d_final_norm, e->d_norm, W, e->info.hidden_size, e->rms_eps, 0u);
                    run_lm_head_argmax(e, e->d_norm, W);
                    if (e->roce_fault) return BE_ERR_COMM_FAILED;
                    int32_t preds[17]{};
                    if (!get_tokens(e, preds, W)) return BE_ERR_DISPATCH_FAILED;
                    if (!check_roce_synced(e, "k31_verify_sync")) return BE_ERR_COMM_FAILED;
                    ++dec_steps;
                    uint32_t acc = 0u;
                    int32_t bonus = preds[0];
                    for (uint32_t j = 0u; j <= kd; ++j) {
                        int32_t p = preds[j];
                        if (j < kd && p == draft[j]) {
                            ++acc;
                            if (gen < max_new_tokens) { out_tokens[gen++] = p; history.push_back(p); }
                            if (e->is_eos(p, eos_token_id)) { bonus = p; break; }
                        } else {
                            bonus = p;
                            if (gen < max_new_tokens) { out_tokens[gen++] = p; history.push_back(p); }
                            break;
                        }
                    }
                    if (acc < kd) {
                        if (!e->kimi31_rt->restore_recurrent_state(e)) return BE_ERR_DISPATCH_FAILED;
                        if (!put_tokens(e, verify_in.data(), acc + 1u)) return BE_ERR_DISPATCH_FAILED;
                        if (!e->kimi31_rt->forward_rows(e, e->d_tok_in, verify_in.data(), acc + 1u, pos, nullptr, false)) return BE_ERR_COMM_FAILED;
                    }
                    e->kimi31_rt->dflash_commit_taps(e, pos, acc + 1u);
                    e->kimi31_rt->observe_spec(kd, acc);
                    st.spec_accepted_tokens += acc;
                    pos += acc + 1u;
                    next_tok = bonus;
                } else {
                    if (!check_roce_synced(e, "k31_propose_sync")) return BE_ERR_COMM_FAILED;
                    if (!put_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
                    if (!e->kimi31_rt->forward_rows(e, e->d_tok_in, &next_tok, 1u, pos, nullptr, true)) return BE_ERR_COMM_FAILED;
                    e->kimi31_rt->dflash_commit_taps(e, pos, 1u);
                    if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
                    if (!check_roce_synced(e, "k31_ar_sync")) return BE_ERR_COMM_FAILED;
                    ++dec_steps;
                    out_tokens[gen++] = next_tok;
                    history.push_back(next_tok);
                    ++pos;
                }
            }
        } else if (e->frontier_kind == 7u && e->mistral5_rt) {
            /* Mistral-5 Native depth=3 MoE-MTP Speculative Decoding (0-ULP Greedy AR Parity + Recurrent Rollback!) */
            while (gen < max_new_tokens && pos + 1u < e->opts.max_seq_len) {
                if (e->is_eos(next_tok, eos_token_id)) break;
                int32_t emitted[4]{};
                uint32_t n_emit = 0u, n_draft = 0u, n_acc = 0u;
                const uint32_t max_em = std::min<uint32_t>(4u, max_new_tokens - gen);
                if (!e->mistral5_rt->generate_mtp_spec(e, next_tok, pos, max_em, eos_token_id, emitted, n_emit, n_draft, n_acc)) {
                    return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_DISPATCH_FAILED;
                }
                ++dec_steps;
                st.spec_draft_tokens += n_draft;
                st.spec_accepted_tokens += n_acc;
                end_word_read = (n_emit == n_acc);
                for (uint32_t k = 0u; k < n_emit && gen < max_new_tokens; ++k) {
                    out_tokens[gen++] = emitted[k];
                    history.push_back(emitted[k]);
                    next_tok = emitted[k];
                    ++pos;
                    if (e->is_eos(next_tok, eos_token_id)) break;
                }
            }
        } else if (e->frontier_kind == 8u && e->inkling2_rt) {
            /* Inkling-2-Mini Native `mtp.safetensors` Speculative Decoding (0-ULP Greedy AR Parity + Zero-Replay Conv Rollback!) */
            while (gen < max_new_tokens && pos + 1u < e->opts.max_seq_len) {
                if (e->is_eos(next_tok, eos_token_id)) break;
                int32_t emitted[8]{};
                uint32_t n_emit = 0u, n_draft = 0u, n_acc = 0u;
                const uint32_t max_em = std::min<uint32_t>(8u, max_new_tokens - gen);
                if (!e->inkling2_rt->generate_mtp_spec(e, next_tok, pos, max_em, eos_token_id, emitted, n_emit, n_draft, n_acc)) {
                    return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_DISPATCH_FAILED;
                }
                ++dec_steps;
                st.spec_draft_tokens += n_draft;
                st.spec_accepted_tokens += n_acc;
                end_word_read = (n_emit == n_acc);
                for (uint32_t k = 0u; k < n_emit && gen < max_new_tokens; ++k) {
                    out_tokens[gen++] = emitted[k];
                    history.push_back(emitted[k]);
                    next_tok = emitted[k];
                    ++pos;
                    if (e->is_eos(next_tok, eos_token_id)) break;
                }
            }
        }
        if (!end_word_read && pos == prompt_len + gen - 1u) {
            e->slot_recurrent_pos[0] = pos;
        }
    } else if (enable_ngram_spec && e->frontier_kind == 0u && rec_spec_ok) {
        /* Rule-0 Adaptive O(1) Ring-Hash Self-Speculative Decoding with Single-Pass Shared-X LM-Head Verify & Recurrent Rollback! */
        uint32_t draft_depth = 5, consec_zero = 0;
        std::vector<int32_t> verify_in;

        auto failed_copy = [&]() -> int32_t {
            e->prof_in_verify = false;
            return BE_ERR_DISPATCH_FAILED;
        };
        auto spec_forward = [&](uint32_t rows, uint32_t start, bool logits) {
            if (forward_causal_internal(e, e->d_tok_in, rows, start, nullptr, 0u, logits)) return true;
            e->prof_in_verify = false;
            return false;
        };

        while (gen < max_new_tokens && pos + 1 < e->opts.max_seq_len) {
            if (e->is_eos(next_tok, eos_token_id)) break;
            std::vector<int32_t> draft;
            if (history.size() >= 4) {
                int32_t a = history[history.size() - 3], b = history[history.size() - 2], c = history[history.size() - 1];
                for (int i = static_cast<int>(history.size()) - 4; i >= 2; --i) {
                    if (history[i - 2] == a && history[i - 1] == b && history[i] == c) {
                        uint32_t max_k = std::min<uint32_t>(std::min(draft_depth, 15u), max_new_tokens - gen);
                        for (uint32_t k = 0; k < max_k && static_cast<size_t>(i + 1 + k) < history.size() - 1; ++k) {
                            draft.push_back(history[i + 1 + k]);
                        }
                        break;
                    }
                }
            }
            if (draft.empty() && consec_zero < 2u && history.size() >= 3) {
                /* 2-gram fallback only when streak hysteresis allows (capped at 3 draft tokens) */
                int32_t b = history[history.size() - 2], c = history[history.size() - 1];
                for (int i = static_cast<int>(history.size()) - 3; i >= 1; --i) {
                    if (history[i - 1] == b && history[i] == c) {
                        uint32_t max_k = std::min<uint32_t>(std::min(draft_depth, 3u), max_new_tokens - gen);
                        for (uint32_t k = 0; k < max_k && static_cast<size_t>(i + 1 + k) < history.size() - 1; ++k) {
                            draft.push_back(history[i + 1 + k]);
                        }
                        break;
                    }
                }
            }
            if (!draft.empty() && pos + 1 + draft.size() < e->opts.max_seq_len) {
                uint32_t K = static_cast<uint32_t>(draft.size());
                uint32_t W = K + 1u;
                st.spec_draft_tokens += K;
                verify_in.clear();
                verify_in.push_back(next_tok);
                for (auto dt : draft) verify_in.push_back(dt);
                if (rec_guard.has_rec && !rec_guard.copy(e, true)) return BE_ERR_DISPATCH_FAILED;
                e->prof_in_verify = true;
                if (!put_tokens(e, verify_in.data(), W)) return failed_copy();
                if (!spec_forward(W, pos, false)) return BE_ERR_COMM_FAILED;

                /* Single-pass BM=8 LM-Head evaluation across ALL W = K+1 rows at once! */
                e->prof_mark(be_engine::PB_VERIFY);
                const uint32_t nloops = std::max(e->num_loops, 1u);
                const float* head_in = e->d_x;
                if (nloops == 1u || e->skip_loop_final_norm) {
                    k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(
                        e->d_x, e->d_final_norm, e->d_norm, W, e->info.hidden_size, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
                    e->cur_launches++;
                    head_in = e->d_norm;
                }
                const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
                const uint32_t v_loc = head.N;
                run_linear(e, head, head_in, e->d_logits, W, false);
                if (e->output_mult != 1.0f || e->final_softcap > 0.0f) {
                    size_t tot_v = static_cast<size_t>(W) * v_loc;
                    k_eng_final_logits_post<<<static_cast<unsigned>((tot_v + 255) / 256), 256, 0, e->stream>>>(
                        e->d_logits, static_cast<uint32_t>(tot_v), e->output_mult, e->final_softcap);
                    e->cur_launches++;
                }
                if (e->lm_head_sharded_b16 && e->roce && e->opts.tp_world_size > 1u) {
                    k_eng_argmax_sharded_b16_u64<<<W, 256, 0, e->stream>>>(
                        e->d_logits, W, v_loc, e->opts.tp_rank, e->opts.tp_world_size, e->d_argmax_pairs);
                    if (!check_roce_rc(e, be_roce_argmax_allgather_u64(e->roce, e->d_argmax_pairs, e->d_argmax, W, e->stream), "ngram_argmax")) {
                        e->prof_in_verify = false;
                        return BE_ERR_COMM_FAILED;
                    }
                    e->cur_launches += 2u;
                } else {
                    k_eng_argmax_rows_f32<<<W, 256, 0, e->stream>>>(e->d_logits, W, v_loc, e->d_argmax);
                    e->cur_launches++;
                }
                e->prof_mark(be_engine::PB_NONE);
                e->prof_in_verify = false;
                ++dec_steps;
                int32_t preds[17] = {0};
                if (!get_tokens(e, preds, W)) return failed_copy();
                e->prof_flush_synced();
                if (!check_roce_synced(e, "ngram_verify_sync")) return BE_ERR_COMM_FAILED;

                uint32_t accepted = 0;
                int32_t bonus = 0;
                for (uint32_t j = 0; j <= K; ++j) {
                    int32_t pred = preds[j];
                    if (j < K && pred == draft[j]) {
                        ++accepted;
                        if (gen < max_new_tokens) { out_tokens[gen++] = pred; history.push_back(pred); }
                        if (e->is_eos(pred, eos_token_id)) { bonus = pred; break; }
                    } else {
                        bonus = pred;
                        if (gen < max_new_tokens) { out_tokens[gen++] = pred; history.push_back(pred); }
                        break;
                    }
                }
                if (accepted < K && rec_guard.has_rec) {
                    if (!rec_guard.copy(e, false) || !put_tokens(e, verify_in.data(), accepted + 1u)) return failed_copy();
                    if (!spec_forward(accepted + 1u, pos, false)) return BE_ERR_COMM_FAILED;
                }
                st.spec_accepted_tokens += accepted;
                pos += accepted + 1;
                next_tok = bonus;
                if (accepted == K) {
                    consec_zero = 0;
                    if (draft_depth < 15u) draft_depth = std::min(15u, draft_depth + 2u);
                } else if (accepted == 0) {
                    ++consec_zero;
                    if (draft_depth > 2u) draft_depth = std::max(2u, draft_depth / 2u);
                } else {
                    consec_zero = 0;
                }
            } else {
                if (!put_tokens(e, &next_tok, 1u)) return failed_copy();
                if (!spec_forward(1u, pos, true)) return BE_ERR_COMM_FAILED;
                ++dec_steps;
                if (!get_tokens(e, &next_tok, 1u)) return failed_copy();
                e->prof_flush_synced();
                if (!check_roce_synced(e, "ngram_ar_sync")) return BE_ERR_COMM_FAILED;
                out_tokens[gen++] = next_tok;
                history.push_back(next_tok);
                ++pos;
            }
        }
    } else {
        // Qwen4's forward_rows has graphs of its own, and keeps the save position and the drafter's place right.
        const bool use_graph = (e->opts.use_cuda_graph != 0) && e->can_graph_decode && !e->prof_enabled &&
                               e->frontier_kind != 1u;
        if (use_graph) {
            int32_t p0 = static_cast<int32_t>(pos);
            if (!put_position(e, &p0)) return BE_ERR_DISPATCH_FAILED;
        }
        while (gen < max_new_tokens && pos + 1 < e->opts.max_seq_len) {
            if (e->is_eos(next_tok, eos_token_id)) break;
            if (!put_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (use_graph) {
                if (!e->graph_ready) {
                    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return BE_ERR_DISPATCH_FAILED;
                    uint64_t l0 = e->cur_launches;
                    if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                        (void)forward_causal_internal(e, e->d_tok_in, 1u, 0u, e->d_pos_dev, 0u, true); // Single rank only.
                        k_eng_step_pos<<<1, 1, 0, e->stream>>>(e->d_pos_dev);
                        // A later reply without speculation reuses this graph and uploads only its first token.
                        if (cudaMemcpyAsync(e->d_tok_in, e->d_argmax, 4, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                            cudaGraph_t bad_g = nullptr;
                            cudaStreamEndCapture(e->stream, &bad_g);
                            if (bad_g) cudaGraphDestroy(bad_g);
                            return BE_ERR_DISPATCH_FAILED;
                        }
                        if (cudaStreamEndCapture(e->stream, &e->decode_graph) == cudaSuccess &&
                            cudaGraphInstantiate(&e->decode_exec, e->decode_graph, nullptr, nullptr, 0) == cudaSuccess) {
                            e->graph_node_launches = (e->cur_launches - l0) + 1u;
                            e->graph_ready = true;
                        }
                    }
                    e->cur_launches = l0;
                }
                if (e->graph_ready) {
                    if (cudaGraphLaunch(e->decode_exec, e->stream) != cudaSuccess) return BE_ERR_DISPATCH_FAILED;
                    e->cur_launches += e->graph_node_launches;
                } else {
                    if (!forward_causal_internal(e, e->d_tok_in, 1u, pos, nullptr, 0u, true)) return BE_ERR_COMM_FAILED;
                }
            } else {
                if (!forward_causal_internal(e, e->d_tok_in, 1u, pos, nullptr, 0u, true, false, &next_tok)) return BE_ERR_COMM_FAILED;
            }
            ++dec_steps;
            if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
            e->prof_flush_synced();
            if (!check_roce_synced(e, "decode_sync")) return BE_ERR_COMM_FAILED;
            out_tokens[gen++] = next_tok;
            ++pos;
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double dec_s = std::chrono::duration<double>(t_dec1 - t_dec0).count();
    uint32_t dec_toks = (gen > 1) ? (gen - 1) : 1;
    st.generated_tokens = gen;
    st.decode_tok_s = (dec_s > 0.0) ? (static_cast<double>(dec_toks) / dec_s) : 0.0;
    e->prof_print("decode", dec_s * 1000.0, dec_steps > 0 ? dec_steps : dec_toks);

    fill_ssd_stats();
    *out_len = gen;
    if (out_stats) *out_stats = st;
    if (e->roce_fault) return BE_ERR_COMM_FAILED;
    return BE_OK;
}

// The batched decode below knows plain dense attention models only. The rest runs slot by slot.
static bool batch_decode_covers(const be_engine* e) {
    if (e->frontier_kind != 0u || e->post_norm_only) return false; // Their layers live in their own runtime.
    const BeMatrix& emb = e->embed_tokens;
    if (emb.kind != MAT_JANG_AFFINE && emb.kind != MAT_F32 && emb.kind != MAT_BF16 && emb.kind != MAT_BF12) return false;
    if (emb.d_signs || e->num_loops > 1u) return false;
    for (const auto& L : e->layers) {
        if (L.kind != LAYER_ATTN || L.is_moe || L.fused_q_gate || L.qk_norm_full_row) return false;
    }
    return true;
}

static bool forward_batched_decode_slots(
    be_engine* e,
    const uint32_t* slot_ids,
    const uint32_t* seq_lens,
    const int32_t* d_toks,
    uint32_t B,
    bool compute_final_norm);

/* Continuous Batched Ragged-KV FP8 Decode (B concurrent slots up to 64 using const __grid_constant__ SDPA!) */
extern "C" int32_t be_engine_bench_batch(
    be_engine_t *e,
    uint32_t B,
    const int32_t *prompt_ids, uint32_t prompt_len,
    uint32_t gen_steps,
    int32_t *out_first_tokens,
    double *out_agg_tok_s)
{
    if (!e || e->is_bert || B == 0 || B > e->opts.max_batch_size || B > be_engine::kMaxSparkBatchSlots || e->opts.kv_mode != BE_KV_FP8_DEFAULT ||
        !prompt_ids || prompt_len == 0 || prompt_len > e->max_m || prompt_len > e->opts.max_seq_len ||
        gen_steps > e->opts.max_seq_len - prompt_len) {
        return BE_ERR_INVALID_ARG;
    }
    if (B > 1u) {
        bool one_state = e->frontier_kind != 0u;
        for (const auto& L : e->layers) {
            if (L.kind == LAYER_SHORTCONV && (!L.d_sc_state || L.sc_state_slots < B)) one_state = true;
            if (L.kind == LAYER_GDN && (!L.d_gdn_ssm_st || L.gdn_state_slots < B)) one_state = true;
        }
        if (one_state) {
            fprintf(stderr, "Spark keeps one state for this model, so it runs with a batch of one\n");
            return BE_ERR_UNAVAILABLE;
        }
    }
    for (uint32_t i = 0; i < prompt_len; ++i) {
        if (prompt_ids[i] < 0 || static_cast<uint32_t>(prompt_ids[i]) >= e->info.vocab_size) return BE_ERR_INVALID_ARG;
    }
    e->roce_fault = false;
    if (!check_roce_synced(e, "batch_entry")) return BE_ERR_COMM_FAILED;
    const uint32_t H = e->info.hidden_size;

    /* Prefill each slot with slightly ragged prompt lengths (prompt_len - (b % 3)) to verify ragged KV! */
    std::vector<int32_t> cur_toks(B);
    std::vector<uint32_t> seq_lens(B);
    (void)be_engine_reset_state(e);
    for (uint32_t b = 0; b < B; ++b) {
        uint32_t plen = (prompt_len > 3) ? (prompt_len - (b % 3u)) : prompt_len;
        cudaMemcpyAsync(e->d_tok_in, prompt_ids, plen * 4, cudaMemcpyHostToDevice, e->stream);
        if (!forward_causal_internal(e, e->d_tok_in, plen, 0u, nullptr, b, true)) return BE_ERR_COMM_FAILED;
        cudaStreamSynchronize(e->stream);
        if (!check_roce_synced(e, "batch_prefill_sync")) return BE_ERR_COMM_FAILED;
        cudaMemcpy(&cur_toks[b], e->d_argmax, 4, cudaMemcpyDeviceToHost);
        seq_lens[b] = plen;
        if (out_first_tokens) out_first_tokens[b] = cur_toks[b];
    }

    /* Run B-wide batched decode steps using ragged-KV FP8 SDPA (waves of <= 32 for B=33..64)! */
    const bool batched = batch_decode_covers(e) && (B <= e->alloc_m_rows);
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t step = 0; step < gen_steps; ++step) {
        if (!batched) {
            for (uint32_t b = 0; b < B; ++b) {
                cudaMemcpyAsync(e->d_tok_in, &cur_toks[b], 4, cudaMemcpyHostToDevice, e->stream);
                if (!forward_causal_internal(e, e->d_tok_in, 1u, seq_lens[b], nullptr, b, true)) return BE_ERR_COMM_FAILED;
                cudaStreamSynchronize(e->stream);
                if (!check_roce_synced(e, "batch_decode_sync")) return BE_ERR_COMM_FAILED;
                cudaMemcpy(&cur_toks[b], e->d_argmax, 4, cudaMemcpyDeviceToHost);
                seq_lens[b] += 1u;
            }
            continue;
        }
        cudaMemcpyAsync(e->d_tok_in, cur_toks.data(), B * 4, cudaMemcpyHostToDevice, e->stream);
#if defined(__CUDACC__)
        if (!forward_batched_decode_slots(e, nullptr, seq_lens.data(), e->d_tok_in, B, true)) {
            return BE_ERR_COMM_FAILED;
        }
        const uint32_t lm_chunk = (e->cert_head_ready || B <= 16u || e->exact_prefill_parity) ? 16u : 32u;
        for (uint32_t b0 = 0u; b0 < B; b0 += lm_chunk) {
            const uint32_t wb = std::min<uint32_t>(lm_chunk, B - b0);
            run_lm_head_argmax(e, e->d_norm + static_cast<size_t>(b0) * H, wb);
            if (e->roce_fault) return BE_ERR_COMM_FAILED;
            cudaMemcpyAsync(cur_toks.data() + b0, e->d_argmax, wb * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        }
        cudaStreamSynchronize(e->stream);
        if (!check_roce_synced(e, "batch_decode_sync")) return BE_ERR_COMM_FAILED;
        for (uint32_t b = 0u; b < B; ++b) seq_lens[b] += 1u;
#else
        if (!forward_batched_decode_slots(e, nullptr, seq_lens.data(), e->d_tok_in, B, false)) {
            return BE_ERR_COMM_FAILED;
        }
        for (uint32_t b = 0; b < B; ++b) {
            k_eng_rmsnorm_rows<<<1, 256, 0, e->stream>>>(e->d_x + static_cast<size_t>(b) * H, e->d_final_norm, e->d_norm, 1u, H, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
            run_lm_head_argmax(e, e->d_norm, 1u); // Also joins a head split over several Sparks.
            if (e->roce_fault) return BE_ERR_COMM_FAILED;
            cudaStreamSynchronize(e->stream);
            if (!check_roce_synced(e, "batch_decode_sync")) return BE_ERR_COMM_FAILED;
            cudaMemcpy(&cur_toks[b], e->d_argmax, 4, cudaMemcpyDeviceToHost);
            seq_lens[b] += 1u;
        }
#endif
    }
    auto t1 = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    if (out_agg_tok_s) *out_agg_tok_s = (sec > 0.0) ? (static_cast<double>(B * gen_steps) / sec) : 0.0;
    return BE_OK;
}

static bool forward_batched_decode_slots(
    be_engine* e,
    const uint32_t* slot_ids,
    const uint32_t* seq_lens,
    const int32_t* d_toks,
    uint32_t B,
    bool compute_final_norm)
{
    if (!e || !seq_lens || !d_toks || B == 0u || B > e->alloc_m_rows ||
        B > e->opts.max_batch_size || B > be_engine::kMaxSparkBatchSlots) {
        return false;
    }
    const uint32_t H = e->info.hidden_size;
    const uint32_t HD = e->info.head_dim;
    const uint32_t max_seq = e->opts.max_seq_len;
    const float attn_scale = (e->direct_attn_scale > 0.0f)
        ? e->direct_attn_scale
        : (e->attn_scale_mult / sqrtf(static_cast<float>(HD)));

    if (e->embed_tokens.kind == MAT_JANG_AFFINE) {
        k_eng_embed_affine<<<dim3((H + 255) / 256, B), 256, 0, e->stream>>>(
            reinterpret_cast<const uint32_t*>(e->embed_tokens.d_w),
            reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_s),
            reinterpret_cast<const __nv_bfloat16*>(e->embed_tokens.d_b),
            d_toks, e->d_x, B, H, e->embed_tokens.bits, e->embed_tokens.gs, e->embed_tokens.wpr, e->embed_scale);
    } else {
        uint32_t dt = (e->embed_tokens.kind == MAT_F32) ? 0u : ((e->embed_tokens.kind == MAT_BF16) ? 1u : 2u);
        k_eng_embed_dense<<<dim3((H + 255) / 256, B), 256, 0, e->stream>>>(
            e->embed_tokens.d_w, d_toks, e->d_x, B, H, dt, e->embed_scale);
    }
    if (e->embed_rmsnorm) {
        k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(e->d_x, nullptr, e->d_x, B, H, e->rms_eps, 0u);
    }

    const uint32_t uo = e->rmsnorm_unit_offset ? 1u : 0u;
    bool prev_fused_next_norm = false;
    bool x_q8_ready = false;
    bool x_q8_is_h32 = false;

    for (uint32_t li = 0u; li < e->layers.size(); ++li) {
        auto& L = e->layers[li];
        if (L.kind != LAYER_ATTN) continue;
        const bool has_sep_agate = e->has_attn_gate && L.agate_proj.kind != MAT_NONE;

        if (!prev_fused_next_norm) {
            x_q8_ready = false;
            bool ran_mega_in = false;
#if defined(__CUDACC__)
            bool attn_h32 = false;
            if (B <= 16u && e->d_xq8 && H <= e->xq8_max_k && dp4a_attn_block_mode(L, has_sep_agate, attn_h32)) {
                bloodengine::spark::dp4a::launch_dp4a_rmsnorm_q8_g64(
                    e->d_x, L.d_in_norm, e->d_xq8, e->d_xsc, e->d_xsum, B, H,
                    e->rms_eps, uo, attn_h32 ? 1u : 0u, e->stream, true);
                x_q8_ready  = true;
                x_q8_is_h32 = attn_h32;
                ran_mega_in = true;
            }
#endif
            if (!ran_mega_in) {
                k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(e->d_x, L.d_in_norm, e->d_norm, B, H, e->rms_eps, uo);
            }
        }
        prev_fused_next_norm = false;

#if defined(__CUDACC__)
        if (B <= 16u && x_q8_ready && !x_q8_is_h32 && dp4a_qkva_ok(L, has_sep_agate)) {
            bloodengine::spark::dp4a::launch_dp4a_affine_qkva_fused_g64(
                reinterpret_cast<const uint32_t*>(L.q_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.q_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.q_proj.d_b), e->d_q, L.q_proj.N, L.q_proj.bits, L.q_proj.wpr,
                reinterpret_cast<const uint32_t*>(L.k_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.k_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.k_proj.d_b), e->d_k, L.k_proj.N, L.k_proj.bits, L.k_proj.wpr,
                reinterpret_cast<const uint32_t*>(L.v_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.v_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.v_proj.d_b), e->d_v, L.v_proj.N, L.v_proj.bits, L.v_proj.wpr,
                has_sep_agate ? reinterpret_cast<const uint32_t*>(L.agate_proj.d_w) : nullptr,
                has_sep_agate ? reinterpret_cast<const __nv_bfloat16*>(L.agate_proj.d_s) : nullptr,
                has_sep_agate ? reinterpret_cast<const __nv_bfloat16*>(L.agate_proj.d_b) : nullptr,
                has_sep_agate ? e->d_agate : nullptr,
                has_sep_agate ? L.agate_proj.N : 0u,
                has_sep_agate ? L.agate_proj.bits : 4u,
                has_sep_agate ? L.agate_proj.wpr : 0u,
                e->d_xq8, e->d_xsc, e->d_xsum, B, H, L.q_proj.gs, e->stream, true);
        } else if (B <= 16u && x_q8_ready) {
            auto run_q8_proj = [&](const BeMatrix& w, float* d_y) {
                if (!x_q8_is_h32) {
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __nv_bfloat16*>(w.d_s), reinterpret_cast<const __nv_bfloat16*>(w.d_b),
                        e->d_xq8, e->d_xsc, e->d_xsum, d_y, B, w.N, w.K, w.bits, w.gs, w.wpr, e->stream, true);
                } else {
                    bloodengine::spark::dp4a::launch_dp4a_jangh2_linear_g64(
                        reinterpret_cast<const uint32_t*>(w.d_w), reinterpret_cast<const __half*>(w.d_s),
                        e->d_xq8, e->d_xsc, d_y, B, w.N, w.K, w.wpr, e->stream, true);
                }
                if (w.d_bias) {
                    size_t tot = static_cast<size_t>(B) * w.N;
                    k_eng_add_bias_rows<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(d_y, w.d_bias, B, w.N);
                }
            };
            run_q8_proj(L.q_proj, e->d_q);
            run_q8_proj(L.k_proj, e->d_k);
            run_q8_proj(L.v_proj, e->d_v);
            if (has_sep_agate) run_q8_proj(L.agate_proj, e->d_agate);
        } else
#endif
        {
            run_linear(e, L.q_proj, e->d_norm, e->d_q, B);
            run_linear(e, L.k_proj, e->d_norm, e->d_k, B);
            run_linear(e, L.v_proj, e->d_norm, e->d_v, B);
            if (has_sep_agate) run_linear(e, L.agate_proj, e->d_norm, e->d_agate, B);
        }
        x_q8_ready = false;

        if (e->has_qk_norm || L.d_q_norm) {
            k_eng_head_rmsnorm<<<dim3(e->q_heads_loc, B), 32, 0, e->stream>>>(e->d_q, L.d_q_norm, B, e->q_heads_loc, HD, e->rms_eps, uo);
        }
        if (e->has_qk_norm || L.d_k_norm) {
            k_eng_head_rmsnorm<<<dim3(e->kv_heads_loc, B), 32, 0, e->stream>>>(e->d_k, L.d_k_norm, B, e->kv_heads_loc, HD, e->rms_eps, uo);
        }

        const uint32_t gph = HD >> 5u;
        const uint32_t rdim = e->rope_dim ? e->rope_dim : HD;
        const bool do_rope = (L.rope_theta > 0.0f || L.d_rope_inv_freq != nullptr);
#if defined(__CUDACC__)
        for (uint32_t w0 = 0u; w0 < B; w0 += 32u) {
            const uint32_t wb = std::min<uint32_t>(32u, B - w0);
            SparkBatchRaggedPosDesc pdesc{};
            for (uint32_t bi = 0u; bi < wb; ++bi) {
                const uint32_t p = seq_lens[w0 + bi];
                pdesc.pos[bi]       = p;
                pdesc.slot[bi]      = slot_ids ? slot_ids[w0 + bi] : (w0 + bi);
                pdesc.eff_theta[bi] = do_rope ? spark_layer_eff_rope_theta(L, rdim, p + 1u) : 0.0f;
            }
            if (do_rope) {
                be_launch_pdl(e->stream, dim3(e->q_heads_loc, wb), dim3(128u), 0, true,
                    k_spark_batch_rope_rows,
                    e->d_q + static_cast<size_t>(w0) * e->q_heads_loc * HD,
                    L.d_rope_inv_freq, pdesc, wb, e->q_heads_loc, HD, rdim,
                    L.rope_scale, L.rope_mscale, L.interleaved_rope ? 1u : 0u);
                be_launch_pdl(e->stream, dim3(e->kv_heads_loc, wb), dim3(128u), 0, true,
                    k_spark_batch_rope_rows,
                    e->d_k + static_cast<size_t>(w0) * e->kv_heads_loc * HD,
                    L.d_rope_inv_freq, pdesc, wb, e->kv_heads_loc, HD, rdim,
                    L.rope_scale, L.rope_mscale, L.interleaved_rope ? 1u : 0u);
            }
            be_launch_pdl(e->stream, dim3(e->kv_heads_loc * gph, wb), dim3(32u), 0, true,
                k_spark_batch_kv_append_fp8,
                e->d_k + static_cast<size_t>(w0) * e->kv_heads_loc * HD,
                e->d_v + static_cast<size_t>(w0) * e->kv_heads_loc * HD,
                reinterpret_cast<uint8_t*>(L.d_k_cache), L.d_k_scale,
                reinterpret_cast<uint8_t*>(L.d_v_cache), L.d_v_scale,
                pdesc, wb, e->kv_heads_loc, HD, max_seq);
        }
#else
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t p = seq_lens[b];
            const uint32_t s = slot_ids ? slot_ids[b] : b;
            if (do_rope) {
                const float eff_th = spark_layer_eff_rope_theta(L, rdim, p + 1u);
                k_eng_rope_rows<<<dim3(e->q_heads_loc, 1), 128, 0, e->stream>>>(
                    e->d_q + static_cast<size_t>(b) * e->q_heads_loc * HD, L.d_rope_inv_freq, 1u, e->q_heads_loc, HD, rdim, p, nullptr, eff_th, L.rope_scale, L.rope_mscale, L.interleaved_rope ? 1u : 0u);
                k_eng_rope_rows<<<dim3(e->kv_heads_loc, 1), 128, 0, e->stream>>>(
                    e->d_k + static_cast<size_t>(b) * e->kv_heads_loc * HD, L.d_rope_inv_freq, 1u, e->kv_heads_loc, HD, rdim, p, nullptr, eff_th, L.rope_scale, L.rope_mscale, L.interleaved_rope ? 1u : 0u);
            }
            k_eng_kv_append_fp8<<<dim3(e->kv_heads_loc * gph, 1), 32, 0, e->stream>>>(
                e->d_k + static_cast<size_t>(b) * e->kv_heads_loc * HD,
                e->d_v + static_cast<size_t>(b) * e->kv_heads_loc * HD,
                reinterpret_cast<uint8_t*>(L.d_k_cache), L.d_k_scale,
                reinterpret_cast<uint8_t*>(L.d_v_cache), L.d_v_scale,
                1u, p, nullptr, e->kv_heads_loc, HD, max_seq, s);
        }
#endif

        for (uint32_t w0 = 0u; w0 < B; w0 += 32u) {
            const uint32_t wb = std::min<uint32_t>(32u, B - w0);
            if (!slot_ids) {
                Fp8RaggedBatchDesc bd{};
                bd.q = e->d_q + static_cast<size_t>(w0) * e->q_heads_loc * HD;
                bd.k_fp8 = reinterpret_cast<const uint8_t*>(L.d_k_cache);
                bd.k_scale = L.d_k_scale;
                bd.v_fp8 = reinterpret_cast<const uint8_t*>(L.d_v_cache);
                bd.v_scale = L.d_v_scale;
                bd.out = e->d_attn + static_cast<size_t>(w0) * e->q_heads_loc * HD;
                bd.batch_size = wb;
                bd.num_q_heads = e->q_heads_loc;
                bd.num_kv_heads = e->kv_heads_loc;
                bd.head_dim = HD;
                bd.max_seq_stride = max_seq;
                bd.inv_sqrt_d = attn_scale;
                bd.logit_softcap = e->attn_softcap;
                bd.window_size = L.is_sliding ? L.window : 0u;
                for (uint32_t bi = 0u; bi < wb; ++bi) {
                    bd.seq_lens[bi] = seq_lens[w0 + bi] + 1u;
                    bd.slot_ids[bi] = w0 + bi;
                }
                k_spark_fp8_sdpa_ragged_batch<<<dim3(e->q_heads_loc, wb), 32, 0, e->stream>>>(bd);
            } else {
                Fp8RaggedBatchDesc bd{};
                bd.q = e->d_q + static_cast<size_t>(w0) * e->q_heads_loc * HD;
                bd.k_fp8 = reinterpret_cast<const uint8_t*>(L.d_k_cache);
                bd.k_scale = L.d_k_scale;
                bd.v_fp8 = reinterpret_cast<const uint8_t*>(L.d_v_cache);
                bd.v_scale = L.d_v_scale;
                bd.out = e->d_attn + static_cast<size_t>(w0) * e->q_heads_loc * HD;
                bd.batch_size = wb;
                bd.num_q_heads = e->q_heads_loc;
                bd.num_kv_heads = e->kv_heads_loc;
                bd.head_dim = HD;
                bd.max_seq_stride = max_seq;
                bd.inv_sqrt_d = attn_scale;
                bd.logit_softcap = e->attn_softcap;
                bd.window_size = L.is_sliding ? L.window : 0u;
                for (uint32_t bi = 0u; bi < wb; ++bi) {
                    bd.seq_lens[bi] = seq_lens[w0 + bi] + 1u;
                    bd.slot_ids[bi] = slot_ids[w0 + bi];
                }
                k_spark_fp8_sdpa_ragged_batch<<<dim3(e->q_heads_loc, wb), 32, 0, e->stream>>>(bd);
            }
        }

        if (has_sep_agate) {
            size_t tot = static_cast<size_t>(B) * e->q_heads_loc * HD;
            k_eng_sigmoid_mul_f32<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, e->stream>>>(e->d_attn, e->d_agate, tot);
        }
        run_linear(e, L.o_proj, e->d_attn, e->d_o, B);
        if (!roce_allreduce_hidden(e, e->d_o, B, H)) return false;

        bool ran_res1_q8 = false;
#if defined(__CUDACC__)
        {
            const float* post_attn_w = (e->has_sandwich_norm && L.d_post_attn_norm && L.d_pre_ff_norm) ? L.d_post_attn_norm : nullptr;
            const float* next_ff_w   = (e->has_sandwich_norm && L.d_post_attn_norm && L.d_pre_ff_norm) ? L.d_pre_ff_norm : L.d_post_attn_norm;
            bool mlp_h32 = false;
            if (B <= 16u && next_ff_w && e->d_xq8 && H <= e->xq8_max_k && dp4a_mlp_block_mode(L, mlp_h32)) {
                be_launch_pdl(e->stream, dim3(B), dim3(256u), 0, true,
                    k_eng_sandwich_res_rmsnorm_q8_g64,
                    e->d_x, e->d_o, post_attn_w, next_ff_w, static_cast<float*>(nullptr),
                    e->d_xq8, e->d_xsc, e->d_xsum, B, H,
                    e->residual_mult, e->post_norm_eps, e->rms_eps, uo, mlp_h32 ? 1u : 0u);
                x_q8_ready  = true;
                x_q8_is_h32 = mlp_h32;
                ran_res1_q8 = true;
            }
        }
#endif
        if (!ran_res1_q8) {
            if (e->has_sandwich_norm && L.d_post_attn_norm && L.d_pre_ff_norm) {
                k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(e->d_o, L.d_post_attn_norm, e->d_o, B, H, e->post_norm_eps, uo);
                k_eng_add_scaled_f32<<<static_cast<unsigned>((static_cast<size_t>(B) * H + 255) / 256), 256, 0, e->stream>>>(e->d_x, e->d_o, e->residual_mult, static_cast<size_t>(B) * H);
                k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(e->d_x, L.d_pre_ff_norm, e->d_norm, B, H, e->rms_eps, uo);
            } else {
                k_eng_add_scaled_f32<<<static_cast<unsigned>((static_cast<size_t>(B) * H + 255) / 256), 256, 0, e->stream>>>(e->d_x, e->d_o, e->residual_mult, static_cast<size_t>(B) * H);
                k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(e->d_x, L.d_post_attn_norm, e->d_norm, B, H, e->rms_eps, uo);
            }
        }

        bool ran_dp4a_mlp = false;
#if defined(__CUDACC__)
        bool mlp_h32 = false;
        if (B <= 16u && e->d_xq8 && e->d_act_q8 &&
            L.gate_proj.K <= e->xq8_max_k && L.gate_proj.N <= e->act_q8_max_k &&
            dp4a_mlp_block_mode(L, mlp_h32)) {
            if (mlp_h32) {
                if (!x_q8_ready || !x_q8_is_h32) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, L.gate_proj.K, 1e-6f, 0u, 0u, 1u, e->stream, true);
                }
                const bool down_is_h32 = dp4a_jangh2_ok(L.down_proj) && !L.down_proj.d_bias && ((L.gate_proj.N & 31u) == 0u);
                const bool down_is_aff = dp4a_affine_ok(L.down_proj) && !L.down_proj.d_bias;
                const bool down_q8 = down_is_h32 || down_is_aff;
                bloodengine::spark::dp4a::launch_dp4a_jangh2_fused_gu_swiglu_h32_q8(
                    reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __half*>(L.gate_proj.d_s),
                    reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __half*>(L.up_proj.d_s),
                    e->d_xq8, e->d_xsc,
                    down_q8 ? nullptr : e->d_act,
                    down_q8 ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                    B, L.gate_proj.N, L.gate_proj.K, L.gate_proj.wpr,
                    e->mlp_act, 10.0f, down_is_h32, e->stream, true);
                if (down_is_h32) {
                    bloodengine::spark::dp4a::launch_dp4a_jangh2_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.down_proj.d_w), reinterpret_cast<const __half*>(L.down_proj.d_s),
                        e->d_act_q8, e->d_act_sc, e->d_down, B, L.down_proj.N, L.down_proj.K, L.down_proj.wpr, e->stream, true);
                } else if (down_is_aff) {
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.down_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_b),
                        e->d_act_q8, e->d_act_sc, e->d_act_sum, e->d_down,
                        B, L.down_proj.N, L.down_proj.K, L.down_proj.bits, L.down_proj.gs, L.down_proj.wpr, e->stream, true);
                } else {
                    run_linear(e, L.down_proj, e->d_act, e->d_down, B);
                }
                ran_dp4a_mlp = true;
            } else {
                if (!x_q8_ready || x_q8_is_h32) {
                    bloodengine::spark::dp4a::launch_dp4a_quant_f32_to_q8_g64(
                        e->d_norm, nullptr, e->d_xq8, e->d_xsc, e->d_xsum, B, L.gate_proj.K, 1e-6f, 0u, 0u, 0u, e->stream, true);
                }
                const bool down_is_aff = dp4a_affine_ok(L.down_proj) && !L.down_proj.d_bias;
                bloodengine::spark::dp4a::launch_dp4a_affine_fused_gu_swiglu_g64(
                    reinterpret_cast<const uint32_t*>(L.gate_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.gate_proj.d_b),
                    reinterpret_cast<const uint32_t*>(L.up_proj.d_w),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_s),   reinterpret_cast<const __nv_bfloat16*>(L.up_proj.d_b),
                    e->d_xq8, e->d_xsc, e->d_xsum,
                    down_is_aff ? nullptr : e->d_act,
                    down_is_aff ? e->d_act_q8 : nullptr, e->d_act_sc, e->d_act_sum,
                    B, L.gate_proj.N, L.gate_proj.K, L.gate_proj.bits, L.up_proj.bits,
                    L.gate_proj.gs, L.gate_proj.wpr, L.up_proj.wpr, e->mlp_act, 10.0f, e->stream, true);
                if (down_is_aff) {
                    bloodengine::spark::dp4a::launch_dp4a_affine_linear_g64(
                        reinterpret_cast<const uint32_t*>(L.down_proj.d_w), reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_s), reinterpret_cast<const __nv_bfloat16*>(L.down_proj.d_b),
                        e->d_act_q8, e->d_act_sc, e->d_act_sum, e->d_down,
                        B, L.down_proj.N, L.down_proj.K, L.down_proj.bits, L.down_proj.gs, L.down_proj.wpr, e->stream, true);
                } else {
                    run_linear(e, L.down_proj, e->d_act, e->d_down, B);
                }
                ran_dp4a_mlp = true;
            }
        }
#endif
        x_q8_ready = false;
        if (!ran_dp4a_mlp) {
            run_linear(e, L.gate_proj, e->d_norm, e->d_gate, B);
            run_linear(e, L.up_proj,   e->d_norm, e->d_up, B);
            size_t mid = static_cast<size_t>(B) * e->inter_loc;
            k_eng_mlp_act_f32<<<static_cast<unsigned>((mid + 255) / 256), 256, 0, e->stream>>>(e->d_gate, e->d_up, e->d_act, mid, e->mlp_act, 10.0f);
            run_linear(e, L.down_proj, e->d_act, e->d_down, B);
        }

        if (!roce_allreduce_hidden(e, e->d_down, B, H)) return false;

        bool ran_res2_q8 = false;
#if defined(__CUDACC__)
        if (B <= 16u && (li + 1u < e->layers.size()) && e->d_xq8 && H <= e->xq8_max_k) {
            const CausalLayer& LN = e->layers[li + 1u];
            const float* post_ff_w = (e->has_sandwich_norm && L.d_post_ff_norm) ? L.d_post_ff_norm : nullptr;
            const float* next_in_w = LN.d_in_norm;
            const bool ln_sep_ag = !LN.fused_q_gate && e->has_attn_gate && LN.agate_proj.kind != MAT_NONE;
            bool next_h32 = false;
            if (next_in_w && dp4a_attn_block_mode(LN, ln_sep_ag, next_h32)) {
                be_launch_pdl(e->stream, dim3(B), dim3(256u), 0, true,
                    k_eng_sandwich_res_rmsnorm_q8_g64,
                    e->d_x, e->d_down, post_ff_w, next_in_w, static_cast<float*>(nullptr),
                    e->d_xq8, e->d_xsc, e->d_xsum, B, H,
                    e->residual_mult, e->post_norm_eps, e->rms_eps, uo, next_h32 ? 1u : 0u);
                prev_fused_next_norm = true;
                x_q8_ready  = true;
                x_q8_is_h32 = next_h32;
                ran_res2_q8 = true;
            }
        }
#endif
        if (!ran_res2_q8) {
            if (e->has_sandwich_norm && L.d_post_ff_norm) {
                k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(e->d_down, L.d_post_ff_norm, e->d_down, B, H, e->post_norm_eps, uo);
            }
            k_eng_add_scaled_f32<<<static_cast<unsigned>((static_cast<size_t>(B) * H + 255) / 256), 256, 0, e->stream>>>(e->d_x, e->d_down, e->residual_mult, static_cast<size_t>(B) * H);
        }
    }

    if (compute_final_norm) {
        k_eng_rmsnorm_rows<<<B, 256, 0, e->stream>>>(e->d_x, e->d_final_norm, e->d_norm, B, H, e->rms_eps, uo);
    }
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids ? slot_ids[b] : b;
        if (s < be_engine::kMaxSparkBatchSlots) e->slot_recurrent_pos[s] = seq_lens[b] + 1u;
    }
    return !e->roce_fault;
}

static size_t calc_step_rec_bytes(const be_engine* e, bool* out_has_rec_layers) {
    bool has_rec = false;
    size_t rec_bytes = 0u;
    for (const auto& L : e->layers) {
        if (L.kind == LAYER_SHORTCONV && L.d_sc_state && L.sc_k > 1u) {
            has_rec = true;
            rec_bytes += static_cast<size_t>(e->info.hidden_size) * (L.sc_k - 1u) * 4u;
        } else if (L.kind == LAYER_GDN && L.d_gdn_ssm_st) {
            has_rec = true;
            const uint32_t cdim = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
            if (L.d_gdn_conv_st && L.gdn_conv_k > 1u) {
                rec_bytes += static_cast<size_t>(cdim) * (L.gdn_conv_k - 1u) * 4u;
            }
            rec_bytes += static_cast<size_t>(L.gdn_hv) * L.gdn_dk * L.gdn_dv * 4u;
        }
    }
    if (out_has_rec_layers) *out_has_rec_layers = has_rec;
    return rec_bytes;
}

static bool prepare_step_rec_snap(be_engine* e, bool* out_has_rec, bool* out_rec_spec_ok) {
    *out_has_rec = false;
    *out_rec_spec_ok = true;
    bool has_rec_layers = false;
    const size_t rec_bytes = calc_step_rec_bytes(e, &has_rec_layers);
    if (!has_rec_layers || rec_bytes == 0u) return true;

    if (!e->d_step_rec_snap && !e->step_rec_snap_failed) {
        if (cudaMalloc(&e->d_step_rec_snap, rec_bytes) != cudaSuccess || !e->d_step_rec_snap) {
            e->d_step_rec_snap = nullptr;
            e->step_rec_snap_bytes = 0u;
            e->step_rec_snap_failed = true;
            fprintf(stderr, "Spark: warning: not enough memory for recurrent rollback snapshot; disabling speculation\n");
        } else {
            e->step_rec_snap_bytes = rec_bytes;
        }
    }

    bool rec_ok = (e->d_step_rec_snap != nullptr) && (e->step_rec_snap_bytes >= rec_bytes);
    if (e->roce && e->opts.tp_world_size > 1u) {
        const uint64_t vote[8] = { rec_ok ? 1ULL : 0ULL };
        int agree = 0;
        if (be_roce_agree_ctrl_64b(e->roce, vote, &agree) != BE_OK) {
            return false;
        }
        if (!agree) rec_ok = false;
    }
    *out_rec_spec_ok = rec_ok;
    *out_has_rec = rec_ok;
    return true;
}

static bool copy_step_rec_snap(be_engine* e, bool to_snap) {
    if (!e->d_step_rec_snap) return false;
    bool copied = true;
    size_t off = 0u;
    for (auto& L : e->layers) {
        if (L.kind == LAYER_SHORTCONV && L.d_sc_state && L.sc_k > 1u) {
            const size_t nb = static_cast<size_t>(e->info.hidden_size) * (L.sc_k - 1u) * 4u;
            if (to_snap) copied &= (cudaMemcpyAsync(e->d_step_rec_snap + off, L.d_sc_state, nb, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess);
            else         copied &= (cudaMemcpyAsync(L.d_sc_state, e->d_step_rec_snap + off, nb, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess);
            off += nb;
        } else if (L.kind == LAYER_GDN && L.d_gdn_ssm_st) {
            const uint32_t cdim = L.gdn_hk * L.gdn_dk * 2u + L.gdn_hv * L.gdn_dv;
            if (L.d_gdn_conv_st && L.gdn_conv_k > 1u) {
                const size_t nb = static_cast<size_t>(cdim) * (L.gdn_conv_k - 1u) * 4u;
                if (to_snap) copied &= (cudaMemcpyAsync(e->d_step_rec_snap + off, L.d_gdn_conv_st, nb, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess);
                else         copied &= (cudaMemcpyAsync(L.d_gdn_conv_st, e->d_step_rec_snap + off, nb, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess);
                off += nb;
            }
            const size_t sb = static_cast<size_t>(L.gdn_hv) * L.gdn_dk * L.gdn_dv * 4u;
            if (to_snap) copied &= (cudaMemcpyAsync(e->d_step_rec_snap + off, L.d_gdn_ssm_st, sb, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess);
            else         copied &= (cudaMemcpyAsync(L.d_gdn_ssm_st, e->d_step_rec_snap + off, sb, cudaMemcpyDeviceToDevice, e->stream) == cudaSuccess);
            off += sb;
        }
    }
    return copied;
}

extern "C" int32_t be_engine_prefill_greedy(
    be_engine_t *e,
    const int32_t *token_ids,
    uint32_t seq_len,
    uint32_t start_pos,
    uint32_t enable_spec,
    int32_t *out_first_token,
    double *out_prefill_ms)
{
    if (out_first_token) *out_first_token = -1;
    if (out_prefill_ms) *out_prefill_ms = 0.0;
    if (!e || e->is_bert || !token_ids || seq_len == 0u ||
        start_pos >= e->opts.max_seq_len || seq_len > e->opts.max_seq_len - start_pos ||
        !out_first_token) {
        return BE_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < seq_len; ++i) {
        if (token_ids[i] < 0 || static_cast<uint32_t>(token_ids[i]) >= e->info.vocab_size) {
            return BE_ERR_INVALID_ARG;
        }
    }

    e->roce_fault = false;
    if (!check_roce_synced(e, "prefill_greedy_entry")) return BE_ERR_COMM_FAILED;
    e->step_rec_snap_failed = false;
    e->step_frontier_checked = false;

    const bool use_df2 = (enable_spec != 0u) && e->df2.loaded;
    if (use_df2) {
        if (start_pos > 0u && e->df2_restored_pos == start_pos) {
            /* Preserve warm restored DFlash2 circular-ring KV window! */
            e->df2.kv_len = start_pos;
        } else {
            /* Re-anchor drafter ring-KV cleanly at start_pos (kv_len=0 for cold prefill or uncached drafter suffix). */
            e->df2.reset_kv();
        }
        e->df2_restored_pos = 0u;
        e->df2.reset_active_vocab();
        const uint32_t df_max_k = std::min(15u, e->df2.block_size > 1u ? (e->df2.block_size - 1u) : 15u);
        e->df2.ctrl.reset(e->opts.draft_k > 0u ? std::min(e->opts.draft_k, df_max_k) : df_max_k);
        e->df2.note_tokens(token_ids, seq_len);
    }

    if (start_pos == 0u) {
        e->step_history.assign(token_ids, token_ids + seq_len);
    } else {
        if (e->step_history.size() > start_pos) e->step_history.resize(start_pos);
        e->step_history.insert(e->step_history.end(), token_ids, token_ids + seq_len);
    }

    e->prof_reset_phase();
    const auto t_pf0 = std::chrono::steady_clock::now();
    uint32_t rem = seq_len;
    uint32_t off = 0u;
    while (rem > 0u) {
        if (spark_is_cancelled(e)) {
            if (e->roce_fault) return BE_ERR_COMM_FAILED;
            return BE_ERR_CANCELLED;
        }
        const uint32_t eff_max_m = e->exact_prefill_parity ? std::min<uint32_t>(e->max_m, 16u) : e->max_m;
        const uint32_t chunk = std::min(rem, eff_max_m);
        const bool is_last = (rem == chunk);
        const uint32_t cur_pos = start_pos + off;
        const bool need_df_chunk = use_df2 && (off + chunk + e->df2.sliding_window > seq_len);
        if (!put_tokens(e, token_ids + off, chunk)) return BE_ERR_DISPATCH_FAILED;
        if (!forward_causal_internal(e, e->d_tok_in, chunk, cur_pos, nullptr, 0u, is_last, need_df_chunk, token_ids + off)) {
            return BE_ERR_COMM_FAILED;
        }
        if (e->frontier_kind == 3u && e->ling33_rt && enable_spec != 0u && e->ling33_rt->has_native_spec()) {
            e->ling33_rt->dspark_commit_taps(e, cur_pos, chunk);
        } else if (e->frontier_kind == 5u && e->glm54_rt && enable_spec != 0u && e->glm54_rt->has_native_spec()) {
            e->glm54_rt->commit_taps(e, cur_pos, chunk);
        } else if (e->frontier_kind == 6u && e->kimi31_rt && enable_spec != 0u && e->kimi31_rt->has_native_spec()) {
            e->kimi31_rt->dflash_commit_taps(e, cur_pos, chunk);
        } else if (e->frontier_kind == 8u && e->inkling2_rt && enable_spec != 0u && e->inkling2_rt->has_native_spec()) {
            e->inkling2_rt->mtp_commit_taps(e, cur_pos, chunk);
        }
        if (need_df_chunk) {
            df2_commit_taps(e, chunk);
            if (e->roce_fault) return BE_ERR_COMM_FAILED;
        } else if (use_df2) {
            e->df2.kv_len += chunk;
        }
        off += chunk;
        rem -= chunk;
    }

    int32_t first_tok = 0;
    if (!get_tokens(e, &first_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
    e->prof_flush_synced();
    if (!check_roce_synced(e, "prefill_greedy_sync")) return BE_ERR_COMM_FAILED;
    if (use_df2) e->df2.note_token(first_tok);
    e->step_history.push_back(first_tok);

    *out_first_token = first_tok;
    if (out_prefill_ms) {
        *out_prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
    }
    return BE_OK;
}

extern "C" int32_t be_engine_decode_step_greedy(
    be_engine_t *e,
    int32_t cur_token,
    uint32_t pos,
    uint32_t enable_spec,
    uint32_t max_burst,
    int32_t *out_tokens,
    uint32_t *out_count,
    uint32_t *out_drafted,
    uint32_t *out_accepted)
{
    if (out_count) *out_count = 0u;
    if (out_drafted) *out_drafted = 0u;
    if (out_accepted) *out_accepted = 0u;
    if (!e || e->is_bert || !out_tokens || !out_count || max_burst == 0u ||
        cur_token < 0 || static_cast<uint32_t>(cur_token) >= e->info.vocab_size ||
        pos >= e->opts.max_seq_len) {
        return BE_ERR_INVALID_ARG;
    }

    e->roce_fault = false;
    if (!check_roce_synced(e, "decode_step_greedy_entry")) return BE_ERR_COMM_FAILED;

    const uint32_t max_b = std::min<uint32_t>(max_burst, 16u);
    const bool spec_room = (enable_spec != 0u) && (max_b >= 2u) && (pos + 2u < e->opts.max_seq_len);
    const uint32_t ctx_rem = (e->opts.max_seq_len > pos + 1u) ? (e->opts.max_seq_len - 1u - pos) : 0u;
    const uint32_t budget = std::min<uint32_t>(max_b, ctx_rem);

    /* 1. Native 5-Layer DFlash2 Block-Diffusion + Prompt-Lookup Hybrid SpecDec */
    if (enable_spec != 0u && e->df2.loaded) {
        bool has_rec = false;
        bool rec_spec_ok = true;
        if (!prepare_step_rec_snap(e, &has_rec, &rec_spec_ok)) return BE_ERR_COMM_FAILED;

        if (rec_spec_ok) {
            uint32_t K = 0u;
            if (spec_room && budget >= 2u) {
                K = e->df2.ctrl.choose_depth(budget, e->opts.draft_k);
                if (K >= budget) K = budget - 1u;
                if (e->roce && e->opts.tp_world_size > 1u && e->opts.draft_k == 0u) {
                    uint32_t ctrl_k[16]{};
                    ctrl_k[0] = K;
                    check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, ctrl_k), "df2_step_k_sync");
                    if (e->roce_fault) return BE_ERR_COMM_FAILED;
                    K = ctrl_k[0];
                    if (K >= budget) K = budget - 1u;
                }
            }

            bool used_lookup = false;
            double draft_ms = 0.0;
            std::vector<int32_t> draft;
            e->graph_record_ms = 0.0;

            if (K > 0u && e->opts.draft_k == 0u && budget > 1u && !e->step_history.empty()) {
                const uint32_t lk_cap = std::min<uint32_t>(15u, budget - 1u);
                const uint32_t lk = e->df2.ctrl.try_prompt_lookup(e->step_history, lk_cap, draft);
                if (lk >= 4u) {
                    K = lk;
                    used_lookup = true;
                }
            }
            if (K > 0u && !used_lookup) {
                const auto td0 = std::chrono::steady_clock::now();
                e->prof_mark(be_engine::PB_DRAFT);
                df2_propose(e, cur_token, K, draft);
                e->prof_mark(be_engine::PB_NONE);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                draft_ms -= e->graph_record_ms;
                K = static_cast<uint32_t>(draft.size());
                if (K >= budget) {
                    K = (budget > 1u) ? (budget - 1u) : 0u;
                    draft.resize(K);
                }
            }

            if (K > 0u) {
                const auto tv0 = std::chrono::steady_clock::now();
                const double draft_record_ms = e->graph_record_ms;
                const uint32_t W = K + 1u;
                e->h_tok_pin[0] = cur_token;
                for (uint32_t j = 0u; j < K; ++j) e->h_tok_pin[j + 1u] = draft[j];
                e->h_pos_pin[0] = static_cast<int32_t>(pos);

                if (has_rec && !copy_step_rec_snap(e, true)) return BE_ERR_DISPATCH_FAILED;

                const bool can_vgraph = (e->opts.use_cuda_graph != 0u) && !e->prof_enabled &&
                                        (e->info.num_experts == 0u) && (W >= 2u && W <= 16u);
                if (can_vgraph && !e->verify_graph_ready[W]) {
                    (void)e->df2.ensure_taps(W);
                    if (!put_position(e, e->h_pos_pin) || !put_tokens(e, e->h_tok_pin, W) ||
                        cudaStreamSynchronize(e->stream) != cudaSuccess) {
                        return BE_ERR_DISPATCH_FAILED;
                    }
                    const auto tg0 = std::chrono::steady_clock::now();
                    const uint64_t l0 = e->cur_launches;
                    if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                        if (!forward_causal_internal(e, e->d_tok_in, W, 0u, e->d_pos_dev, 0u, false, true)) {
                            cudaGraph_t bad_g = nullptr;
                            cudaStreamEndCapture(e->stream, &bad_g);
                            if (bad_g) cudaGraphDestroy(bad_g);
                            return BE_ERR_COMM_FAILED;
                        }
                        const uint32_t nloops = std::max(e->num_loops, 1u);
                        const float* head_in = e->d_x;
                        if (nloops == 1u || e->skip_loop_final_norm) {
                            k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(
                                e->d_x, e->d_final_norm, e->d_norm, W, e->info.hidden_size, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
                            e->cur_launches++;
                            head_in = e->d_norm;
                        }
                        run_lm_head_argmax(e, head_in, W);
                        if (e->roce_fault) {
                            cudaGraph_t bad_g = nullptr;
                            cudaStreamEndCapture(e->stream, &bad_g);
                            if (bad_g) cudaGraphDestroy(bad_g);
                            return BE_ERR_COMM_FAILED;
                        }
                        if (cudaStreamEndCapture(e->stream, &e->verify_graphs[W]) == cudaSuccess &&
                            cudaGraphInstantiate(&e->verify_execs[W], e->verify_graphs[W], nullptr, nullptr, 0) == cudaSuccess) {
                            e->verify_graph_launches[W] = e->cur_launches - l0;
                            e->verify_graph_ready[W] = true;
                        }
                    }
                    e->cur_launches = l0;
                    e->graph_record_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
                }

                if (can_vgraph && e->verify_graph_ready[W]) {
                    if (!put_position(e, e->h_pos_pin) ||
                        !put_tokens(e, e->h_tok_pin, W) ||
                        cudaGraphLaunch(e->verify_execs[W], e->stream) != cudaSuccess) {
                        return BE_ERR_DISPATCH_FAILED;
                    }
                    e->cur_launches += e->verify_graph_launches[W];
                } else {
                    if (!put_tokens(e, e->h_tok_pin, W)) return BE_ERR_DISPATCH_FAILED;
                    e->prof_in_verify = true;
                    if (!forward_causal_internal(e, e->d_tok_in, W, pos, nullptr, 0u, false, true)) {
                        e->prof_in_verify = false;
                        return BE_ERR_COMM_FAILED;
                    }
                    e->prof_mark(be_engine::PB_VERIFY);
                    const uint32_t nloops = std::max(e->num_loops, 1u);
                    const float* head_in = e->d_x;
                    if (nloops == 1u || e->skip_loop_final_norm) {
                        k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(
                            e->d_x, e->d_final_norm, e->d_norm, W, e->info.hidden_size, e->rms_eps, e->rmsnorm_unit_offset ? 1u : 0u);
                        e->cur_launches++;
                        head_in = e->d_norm;
                    }
                    run_lm_head_argmax(e, head_in, W);
                    e->prof_mark(be_engine::PB_NONE);
                    e->prof_in_verify = false;
                    if (e->roce_fault) return BE_ERR_COMM_FAILED;
                }

                if (!get_tokens(e, e->h_out_pin, W)) return BE_ERR_DISPATCH_FAILED;
                e->prof_flush_synced();
                if (!check_roce_synced(e, "decode_step_verify_sync")) return BE_ERR_COMM_FAILED;

                const int32_t* preds = e->h_out_pin;
                const double verify_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count()
                                       - (e->graph_record_ms - draft_record_ms);
                uint32_t accepted = 0u;
                uint32_t n_emit = 0u;
                for (uint32_t j = 0u; j <= K; ++j) {
                    const int32_t pred = preds[j];
                    if (j < K && pred == draft[j]) {
                        ++accepted;
                        e->df2.note_token(pred);
                        out_tokens[n_emit++] = pred;
                        e->step_history.push_back(pred);
                    } else {
                        e->df2.note_token(pred);
                        out_tokens[n_emit++] = pred;
                        e->step_history.push_back(pred);
                        break;
                    }
                }
                if (accepted < K && has_rec) {
                    if (!copy_step_rec_snap(e, false) || !put_tokens(e, e->h_tok_pin, accepted + 1u)) {
                        return BE_ERR_DISPATCH_FAILED;
                    }
                    if (!forward_causal_internal(e, e->d_tok_in, accepted + 1u, pos, nullptr, 0u, false, true)) {
                        return BE_ERR_COMM_FAILED;
                    }
                }
                df2_commit_taps(e, accepted + 1u);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                e->df2.ctrl.observe_spec(K, accepted, draft_ms, verify_ms, used_lookup);

                *out_count = n_emit;
                if (out_drafted) *out_drafted = K;
                if (out_accepted) *out_accepted = accepted;
                return BE_OK;
            }

            /* Parked / 1-token DFlash2 AR step: still commit 1 tap so ring-KV stays synchronized. */
            const auto ta0 = std::chrono::steady_clock::now();
            if (!put_tokens(e, &cur_token, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!forward_causal_internal(e, e->d_tok_in, 1u, pos, nullptr, 0u, true, true, &cur_token)) {
                return BE_ERR_COMM_FAILED;
            }
            df2_commit_taps(e, 1u);
            if (e->roce_fault) return BE_ERR_COMM_FAILED;
            int32_t next_tok = 0;
            if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
            e->prof_flush_synced();
            if (!check_roce_synced(e, "decode_step_df2_ar_sync")) return BE_ERR_COMM_FAILED;
            const double ar_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
            e->df2.ctrl.observe_ar(ar_ms);
            e->df2.note_token(next_tok);
            e->step_history.push_back(next_tok);
            out_tokens[0] = next_tok;
            *out_count = 1u;
            return BE_OK;
        }
        /* Recurrent snapshot OOM: fall through cleanly to CUDA-graphed M=1 AR below. */
    }

    /* 2. Frontier 6-Family Native SpecDec (Qwen4 MTP, Hy4.1 DFly2.1, Ling-3.3 DSpark, DS4.1 DSpark, GLM-5.4 DFlash2, Kimi-K3.1 DFlash2) */
    if (enable_spec != 0u && e->frontier_kind != 0u) {
        // Each emitted token accounts for one committed input (anchor plus
        // accepted drafts). Never publish the width of the verification pass.
        auto commit_rows = [&](uint32_t count) {
            *out_count = count;
            e->slot_recurrent_pos[0] = pos + count;
        };
        e->slot_recurrent_pos[0] = 0u;
        if (!e->step_frontier_checked) {
            if (!prepare_frontier_rollback(e, &e->step_frontier_ok)) return BE_ERR_COMM_FAILED;
            e->step_frontier_checked = true;
        }
        if (e->frontier_kind == 1u && e->qwen4_rt && e->qwen4_rt->has_native_spec() && spec_room && e->step_frontier_ok) {
            int32_t emitted[2] = { 0, 0 };
            uint32_t n_emit = 0u;
            bool accepted = false;
            if (!e->qwen4_rt->generate_mtp_spec(e, cur_token, pos, emitted, n_emit, accepted,
                                                BE_EOS_FROM_CONFIG)) {
                return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_DISPATCH_FAILED;
            }
            if (!check_roce_synced(e, "qwen4_step_sync")) return BE_ERR_COMM_FAILED;
            if (n_emit > max_b) n_emit = max_b;
            if (n_emit > 0u) {
                for (uint32_t k = 0u; k < n_emit; ++k) {
                    out_tokens[k] = emitted[k];
                    e->step_history.push_back(emitted[k]);
                }
                commit_rows(n_emit);
                if (out_drafted) *out_drafted = 1u;
                if (out_accepted) *out_accepted = accepted ? 1u : 0u;
                return BE_OK;
            }
        } else if (e->frontier_kind == 2u && e->hy41_rt && e->hy41_rt->has_native_spec()) {
            std::vector<int32_t> draft, verify_in;
            const uint32_t max_k = (e->opts.draft_k > 0u) ? std::min<uint32_t>(e->opts.draft_k, 7u) : 5u;
            const uint32_t K = (spec_room && budget > 1u) ? std::min(max_k, budget - 1u) : 0u;
            if (K > 0u && e->hy41_rt->dfly_propose(e, cur_token, pos, K, draft) && !draft.empty()) {
                const uint32_t kd = std::min<uint32_t>(static_cast<uint32_t>(draft.size()), budget - 1u);
                const uint32_t W = kd + 1u;
                verify_in.reserve(W);
                verify_in.push_back(cur_token);
                for (uint32_t j = 0u; j < kd; ++j) verify_in.push_back(draft[j]);
                if (!put_tokens(e, verify_in.data(), W)) return BE_ERR_DISPATCH_FAILED;
                if (!e->hy41_rt->forward_rows(e, e->d_tok_in, verify_in.data(), W, pos, nullptr, false)) {
                    return BE_ERR_COMM_FAILED;
                }
                run_lm_head_argmax(e, e->d_x, W);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                int32_t preds[17]{};
                if (!get_tokens(e, preds, W)) return BE_ERR_DISPATCH_FAILED;
                if (!check_roce_synced(e, "hy41_step_verify_sync")) return BE_ERR_COMM_FAILED;
                uint32_t acc = 0u;
                uint32_t n_emit = 0u;
                for (uint32_t j = 0u; j <= kd; ++j) {
                    const int32_t p = preds[j];
                    if (j < kd && p == draft[j]) {
                        ++acc;
                        out_tokens[n_emit++] = p;
                        e->step_history.push_back(p);
                    } else {
                        out_tokens[n_emit++] = p;
                        e->step_history.push_back(p);
                        break;
                    }
                }
                commit_rows(n_emit);
                if (out_drafted) *out_drafted = kd;
                if (out_accepted) *out_accepted = acc;
                return BE_OK;
            }
            if (!put_tokens(e, &cur_token, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!e->hy41_rt->forward_rows(e, e->d_tok_in, &cur_token, 1u, pos, nullptr, true)) return BE_ERR_COMM_FAILED;
            int32_t next_tok = 0;
            if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!check_roce_synced(e, "hy41_step_ar_sync")) return BE_ERR_COMM_FAILED;
            e->step_history.push_back(next_tok);
            out_tokens[0] = next_tok;
            commit_rows(1u);
            return BE_OK;
        } else if (e->frontier_kind == 3u && e->ling33_rt && e->ling33_rt->has_native_spec()) {
            std::vector<int32_t> draft, verify_in;
            uint32_t K = (spec_room && budget > 1u) ? e->ling33_rt->choose_spec_depth(budget, e->opts.draft_k) : 0u;
            if (K >= budget) K = (budget > 1u) ? (budget - 1u) : 0u;
            if (spec_room && e->roce && e->opts.tp_world_size > 1u && e->opts.draft_k == 0u) {
                uint32_t ctrl_k[16]{};
                ctrl_k[0] = K;
                check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, ctrl_k), "l33_step_k_sync");
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                K = ctrl_k[0];
                if (K >= budget) K = (budget > 1u) ? (budget - 1u) : 0u;
            }
            if (K > 0u && e->step_frontier_ok && e->ling33_rt->dspark_propose(e, cur_token, pos, K, draft) && !draft.empty()) {
                const uint32_t kd = std::min<uint32_t>(static_cast<uint32_t>(draft.size()), budget - 1u);
                const uint32_t W = kd + 1u;
                verify_in.reserve(W);
                verify_in.push_back(cur_token);
                for (uint32_t j = 0u; j < kd; ++j) verify_in.push_back(draft[j]);
                if (!e->ling33_rt->save_recurrent_state(e, W)) return BE_ERR_DISPATCH_FAILED;
                if (!put_tokens(e, verify_in.data(), W)) return BE_ERR_DISPATCH_FAILED;
                if (!e->ling33_rt->forward_rows(e, e->d_tok_in, verify_in.data(), W, pos, nullptr, false, /*all_rows_argmax=*/true)) {
                    return BE_ERR_COMM_FAILED;
                }
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                int32_t preds[17]{};
                if (!get_tokens(e, preds, W)) return BE_ERR_DISPATCH_FAILED;
                if (!check_roce_synced(e, "l33_step_verify_sync")) return BE_ERR_COMM_FAILED;
                uint32_t acc = 0u;
                uint32_t n_emit = 0u;
                for (uint32_t j = 0u; j <= kd; ++j) {
                    const int32_t p = preds[j];
                    if (j < kd && p == draft[j]) {
                        ++acc;
                        out_tokens[n_emit++] = p;
                        e->step_history.push_back(p);
                    } else {
                        out_tokens[n_emit++] = p;
                        e->step_history.push_back(p);
                        break;
                    }
                }
                if (acc < kd) {
                    if (!e->ling33_rt->restore_recurrent_state(e)) return BE_ERR_DISPATCH_FAILED;
                    if (!put_tokens(e, verify_in.data(), acc + 1u)) return BE_ERR_DISPATCH_FAILED;
                    if (!e->ling33_rt->forward_rows(e, e->d_tok_in, verify_in.data(), acc + 1u, pos, nullptr, false)) {
                        return BE_ERR_COMM_FAILED;
                    }
                }
                e->ling33_rt->dspark_commit_taps(e, pos, acc + 1u);
                e->ling33_rt->observe_spec(kd, acc);
                commit_rows(n_emit);
                if (out_drafted) *out_drafted = kd;
                if (out_accepted) *out_accepted = acc;
                return BE_OK;
            }
            if (e->roce_fault) return BE_ERR_COMM_FAILED;
            if (!put_tokens(e, &cur_token, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!e->ling33_rt->forward_rows(e, e->d_tok_in, &cur_token, 1u, pos, nullptr, true)) return BE_ERR_COMM_FAILED;
            e->ling33_rt->dspark_commit_taps(e, pos, 1u);
            int32_t next_tok = 0;
            if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!check_roce_synced(e, "l33_step_ar_sync")) return BE_ERR_COMM_FAILED;
            e->step_history.push_back(next_tok);
            out_tokens[0] = next_tok;
            commit_rows(1u);
            return BE_OK;
        } else if (e->frontier_kind == 4u && e->ds41_rt && e->ds41_rt->has_native_spec() && spec_room) {
            int32_t emitted[16]{};
            uint32_t n_emit = 0u, n_draft = 0u, n_acc = 0u;
            int32_t bonus = cur_token;
            if (!e->ds41_rt->dspark_step(e, cur_token, pos, budget, -1, emitted, n_emit, n_draft, n_acc, bonus, &e->step_history)) {
                return BE_ERR_COMM_FAILED;
            }
            if (!check_roce_synced(e, "ds41_step_sync")) return BE_ERR_COMM_FAILED;
            if (n_emit > max_b) n_emit = max_b;
            if (n_emit > 0u) {
                for (uint32_t k = 0u; k < n_emit; ++k) {
                    out_tokens[k] = emitted[k];
                    e->step_history.push_back(emitted[k]);
                }
                commit_rows(n_emit);
                if (out_drafted) *out_drafted = n_draft;
                if (out_accepted) *out_accepted = n_acc;
                return BE_OK;
            }
        } else if (e->frontier_kind == 8u && e->inkling2_rt && e->inkling2_rt->has_native_spec() && spec_room && e->step_frontier_ok) {
            int32_t emitted[8]{};
            uint32_t n_emit = 0u, n_draft = 0u, n_acc = 0u;
            const uint32_t max_em = std::min<uint32_t>(8u, std::min<uint32_t>(max_b, budget));
            if (!e->inkling2_rt->generate_mtp_spec(e, cur_token, pos, max_em, -1, emitted, n_emit, n_draft, n_acc)) {
                return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_DISPATCH_FAILED;
            }
            if (n_emit > 0u) {
                for (uint32_t k = 0u; k < n_emit; ++k) {
                    out_tokens[k] = emitted[k];
                    e->step_history.push_back(emitted[k]);
                }
                commit_rows(n_emit);
                if (out_drafted) *out_drafted = n_draft;
                if (out_accepted) *out_accepted = n_acc;
                return BE_OK;
            }
        } else if (e->frontier_kind == 5u && e->glm54_rt && e->glm54_rt->has_native_spec()) {
            std::vector<int32_t> draft;
            uint32_t K = (spec_room && budget > 1u) ? e->glm54_rt->choose_spec_depth(budget, e->opts.draft_k) : 0u;
            if (K >= budget) K = (budget > 1u) ? (budget - 1u) : 0u;
            if (spec_room && e->roce && e->opts.tp_world_size > 1u && e->opts.draft_k == 0u) {
                uint32_t ctrl_k[16]{};
                ctrl_k[0] = K;
                check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, ctrl_k), "glm54_step_k_sync");
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                K = ctrl_k[0];
                if (K >= budget) K = (budget > 1u) ? (budget - 1u) : 0u;
            }
            if (K > 0u && e->glm54_rt->propose_spec(e, cur_token, pos, K, draft) && !draft.empty()) {
                if (draft.size() >= budget) draft.resize(budget - 1u);
                int32_t emitted[17]{};
                uint32_t n_emit = 0u, acc = 0u;
                int32_t bonus = cur_token;
                if (!e->glm54_rt->verify_and_commit(e, cur_token, pos, draft, -1, budget, emitted, n_emit, acc, bonus)) {
                    return BE_ERR_COMM_FAILED;
                }
                if (!check_roce_synced(e, "glm54_step_sync")) return BE_ERR_COMM_FAILED;
                if (n_emit > max_b) n_emit = max_b;
                for (uint32_t j = 0u; j < n_emit; ++j) {
                    out_tokens[j] = emitted[j];
                    e->step_history.push_back(emitted[j]);
                }
                commit_rows(n_emit);
                if (out_drafted) *out_drafted = static_cast<uint32_t>(draft.size());
                if (out_accepted) *out_accepted = acc;
                return BE_OK;
            }
            if (!put_tokens(e, &cur_token, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!e->glm54_rt->forward_rows(e, e->d_tok_in, &cur_token, 1u, pos, nullptr, true)) return BE_ERR_COMM_FAILED;
            e->glm54_rt->commit_taps(e, pos, 1u);
            int32_t next_tok = 0;
            if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!check_roce_synced(e, "glm54_step_ar_sync")) return BE_ERR_COMM_FAILED;
            e->step_history.push_back(next_tok);
            out_tokens[0] = next_tok;
            commit_rows(1u);
            return BE_OK;
        } else if (e->frontier_kind == 6u && e->kimi31_rt && e->kimi31_rt->has_native_spec()) {
            std::vector<int32_t> draft, verify_in;
            uint32_t K = (spec_room && budget > 1u) ? e->kimi31_rt->choose_spec_depth(budget, e->opts.draft_k) : 0u;
            if (K >= budget) K = (budget > 1u) ? (budget - 1u) : 0u;
            if (spec_room && e->roce && e->opts.tp_world_size > 1u && e->opts.draft_k == 0u) {
                uint32_t ctrl_k[16]{};
                ctrl_k[0] = K;
                check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, ctrl_k), "k31_step_k_sync");
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                K = ctrl_k[0];
                if (K >= budget) K = (budget > 1u) ? (budget - 1u) : 0u;
            }
            if (K > 0u && e->step_frontier_ok && e->kimi31_rt->dflash_propose(e, cur_token, pos, K, draft) && !draft.empty()) {
                const uint32_t kd = std::min<uint32_t>(static_cast<uint32_t>(draft.size()), budget - 1u);
                const uint32_t W = kd + 1u;
                verify_in.reserve(W);
                verify_in.push_back(cur_token);
                for (uint32_t j = 0u; j < kd; ++j) verify_in.push_back(draft[j]);
                if (!e->kimi31_rt->save_recurrent_state(e, W)) return BE_ERR_DISPATCH_FAILED;
                if (!put_tokens(e, verify_in.data(), W)) return BE_ERR_DISPATCH_FAILED;
                if (!e->kimi31_rt->forward_rows(e, e->d_tok_in, verify_in.data(), W, pos, nullptr, false)) {
                    return BE_ERR_COMM_FAILED;
                }
                k_eng_rmsnorm_rows<<<W, 256, 0, e->stream>>>(
                    e->d_x, e->d_final_norm, e->d_norm, W, e->info.hidden_size, e->rms_eps, 0u);
                run_lm_head_argmax(e, e->d_norm, W);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                int32_t preds[17]{};
                if (!get_tokens(e, preds, W)) return BE_ERR_DISPATCH_FAILED;
                if (!check_roce_synced(e, "k31_step_verify_sync")) return BE_ERR_COMM_FAILED;
                uint32_t acc = 0u;
                uint32_t n_emit = 0u;
                for (uint32_t j = 0u; j <= kd; ++j) {
                    const int32_t p = preds[j];
                    if (j < kd && p == draft[j]) {
                        ++acc;
                        out_tokens[n_emit++] = p;
                        e->step_history.push_back(p);
                    } else {
                        out_tokens[n_emit++] = p;
                        e->step_history.push_back(p);
                        break;
                    }
                }
                if (acc < kd) {
                    if (!e->kimi31_rt->restore_recurrent_state(e)) return BE_ERR_DISPATCH_FAILED;
                    if (!put_tokens(e, verify_in.data(), acc + 1u)) return BE_ERR_DISPATCH_FAILED;
                    if (!e->kimi31_rt->forward_rows(e, e->d_tok_in, verify_in.data(), acc + 1u, pos, nullptr, false)) {
                        return BE_ERR_COMM_FAILED;
                    }
                }
                e->kimi31_rt->dflash_commit_taps(e, pos, acc + 1u);
                e->kimi31_rt->observe_spec(kd, acc);
                commit_rows(n_emit);
                if (out_drafted) *out_drafted = kd;
                if (out_accepted) *out_accepted = acc;
                return BE_OK;
            }
            if (e->roce_fault) return BE_ERR_COMM_FAILED;
            if (!put_tokens(e, &cur_token, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!e->kimi31_rt->forward_rows(e, e->d_tok_in, &cur_token, 1u, pos, nullptr, true)) return BE_ERR_COMM_FAILED;
            e->kimi31_rt->dflash_commit_taps(e, pos, 1u);
            int32_t next_tok = 0;
            if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!check_roce_synced(e, "k31_step_ar_sync")) return BE_ERR_COMM_FAILED;
            e->step_history.push_back(next_tok);
            out_tokens[0] = next_tok;
            commit_rows(1u);
            return BE_OK;
        } else if (e->frontier_kind == 7u && e->mistral5_rt && e->mistral5_rt->has_native_spec() && spec_room && e->step_frontier_ok) {
            int32_t emitted[4]{};
            uint32_t n_emit = 0u, n_draft = 0u, n_acc = 0u;
            const uint32_t max_em = std::min<uint32_t>(4u, std::min<uint32_t>(max_b, budget));
            if (!e->mistral5_rt->generate_mtp_spec(e, cur_token, pos, max_em, -1, emitted, n_emit, n_draft, n_acc)) {
                return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_DISPATCH_FAILED;
            }
            if (n_emit > 0u) {
                for (uint32_t k = 0u; k < n_emit; ++k) {
                    out_tokens[k] = emitted[k];
                    e->step_history.push_back(emitted[k]);
                }
                commit_rows(n_emit);
                if (out_drafted) *out_drafted = n_draft;
                if (out_accepted) *out_accepted = n_acc;
                return BE_OK;
            }
        } else if (e->frontier_kind == 8u && e->inkling2_rt && e->inkling2_rt->has_native_spec() && spec_room && e->step_frontier_ok) {
            int32_t emitted[8]{};
            uint32_t n_emit = 0u, n_draft = 0u, n_acc = 0u;
            const uint32_t max_em = std::min<uint32_t>(8u, std::min<uint32_t>(max_b, budget));
            if (!e->inkling2_rt->generate_mtp_spec(e, cur_token, pos, max_em, -1, emitted, n_emit, n_draft, n_acc)) {
                return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_DISPATCH_FAILED;
            }
            if (n_emit > 0u) {
                for (uint32_t k = 0u; k < n_emit; ++k) {
                    out_tokens[k] = emitted[k];
                    e->step_history.push_back(emitted[k]);
                }
                commit_rows(n_emit);
                if (out_drafted) *out_drafted = n_draft;
                if (out_accepted) *out_accepted = n_acc;
                return BE_OK;
            }
        }
    }

    /* 3. CUDA-Graphed M=1 Greedy AR Decode (4 B D2H GPU argmax, zero logits transfer) */
    // Not for Qwen4, see be_engine_generate: this graph would leave its save position behind.
    const bool use_m1_graph = (e->opts.use_cuda_graph != 0u) && e->can_graph_decode && !e->prof_enabled &&
                              e->frontier_kind != 1u &&
                              (e->info.num_experts == 0u || e->opts.tp_world_size <= 1u);
    e->h_pos_pin[0] = static_cast<int32_t>(pos);
    e->h_tok_pin[0] = cur_token;

    if (use_m1_graph) {
        if (!e->graph_ready) {
            if (!put_position(e, e->h_pos_pin) || !put_tokens(e, e->h_tok_pin, 1u) ||
                cudaStreamSynchronize(e->stream) != cudaSuccess) {
                return BE_ERR_DISPATCH_FAILED;
            }
            const uint64_t l0 = e->cur_launches;
            if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal) == cudaSuccess) {
                if (!forward_causal_internal(e, e->d_tok_in, 1u, 0u, e->d_pos_dev, 0u, true)) {
                    cudaGraph_t bad_g = nullptr;
                    cudaStreamEndCapture(e->stream, &bad_g);
                    if (bad_g) cudaGraphDestroy(bad_g);
                    return BE_ERR_COMM_FAILED;
                }
                k_eng_step_pos<<<1, 1, 0, e->stream>>>(e->d_pos_dev);
                if (cudaMemcpyAsync(e->d_tok_in, e->d_argmax, 4, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) {
                    cudaGraph_t bad_g = nullptr;
                    cudaStreamEndCapture(e->stream, &bad_g);
                    if (bad_g) cudaGraphDestroy(bad_g);
                    return BE_ERR_DISPATCH_FAILED;
                }
                if (cudaStreamEndCapture(e->stream, &e->decode_graph) == cudaSuccess &&
                    cudaGraphInstantiate(&e->decode_exec, e->decode_graph, nullptr, nullptr, 0) == cudaSuccess) {
                    e->graph_node_launches = (e->cur_launches - l0) + 1u;
                    e->graph_ready = true;
                }
            }
            e->cur_launches = l0;
        }
        if (e->graph_ready) {
            if (!put_position(e, e->h_pos_pin) ||
                !put_tokens(e, e->h_tok_pin, 1u) ||
                cudaGraphLaunch(e->decode_exec, e->stream) != cudaSuccess) {
                return BE_ERR_DISPATCH_FAILED;
            }
            e->cur_launches += e->graph_node_launches;
        } else {
            if (!put_tokens(e, e->h_tok_pin, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!forward_causal_internal(e, e->d_tok_in, 1u, pos, nullptr, 0u, true, false, &cur_token)) {
                return BE_ERR_COMM_FAILED;
            }
        }
    } else {
        if (!put_tokens(e, e->h_tok_pin, 1u)) return BE_ERR_DISPATCH_FAILED;
        if (!forward_causal_internal(e, e->d_tok_in, 1u, pos, nullptr, 0u, true, false, &cur_token)) {
            return BE_ERR_COMM_FAILED;
        }
    }

    int32_t next_tok = 0;
    if (!get_tokens(e, &next_tok, 1u)) return BE_ERR_DISPATCH_FAILED;
    e->prof_flush_synced();
    if (!check_roce_synced(e, "decode_step_ar_sync")) return BE_ERR_COMM_FAILED;
    e->step_history.push_back(next_tok);
    out_tokens[0] = next_tok;
    *out_count = 1u;
    return BE_OK;
}

/* ============================================================================
 * Wave 18E+19A: Zero-Spill PDL GPU Sampling, Token-Verified 4K/Row-Delta Prefix
 *               Match/Save, & Multi-Slot (`B=1..64`) Async Ragged Step Execution
 * ============================================================================ */

extern "C" void be_engine_drain_prefix_flusher(be_engine_t *e) {
    if (!e) return;
    e->ssd_flusher.drain();
}

extern "C" void be_engine_set_exact_prefill_parity(be_engine_t *e, uint32_t enable) {
    if (!e) return;
    const bool nxt = (enable != 0u);
    if (e->exact_prefill_parity != nxt) {
        e->exact_prefill_parity = nxt;
        for (uint32_t s = 0u; s < be_engine::kMaxSlotGraphs; ++s) {
            if (e->slot_logits_graph_ready[s]) {
                cudaGraphExecDestroy(e->slot_logits_execs[s]);
                cudaGraphDestroy(e->slot_logits_graphs[s]);
                e->slot_logits_graph_ready[s] = false;
            }
            if (e->slot_greedy_graph_ready[s]) {
                cudaGraphExecDestroy(e->slot_greedy_execs[s]);
                cudaGraphDestroy(e->slot_greedy_graphs[s]);
                e->slot_greedy_graph_ready[s] = false;
            }
        }
    }
}

extern "C" int32_t be_engine_forward_logits_slot(
    be_engine_t *e,
    uint32_t slot_idx,
    const int32_t *token_ids,
    uint32_t seq_len,
    uint32_t start_pos,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len)
{
    if (out_vocab_len) *out_vocab_len = 0u;
    if (!e || e->is_bert || !token_ids || seq_len == 0u || !out_logits_f32 || vocab_cap == 0u || !out_vocab_len ||
        slot_idx >= be_engine_max_batch_slots(e) ||
        slot_idx >= be_engine::kMaxSparkBatchSlots ||
        start_pos >= e->opts.max_seq_len || seq_len > e->opts.max_seq_len - start_pos) {
        return BE_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < seq_len; ++i) {
        if (token_ids[i] < 0 || static_cast<uint32_t>(token_ids[i]) >= e->info.vocab_size) {
            return BE_ERR_INVALID_ARG;
        }
    }
    e->roce_fault = false;
    if (!check_roce_synced(e, "forward_logits_slot_entry")) return BE_ERR_COMM_FAILED;

    const uint32_t eff_max_m = e->exact_prefill_parity ? std::min<uint32_t>(e->max_m, 16u) : e->max_m;
    uint32_t rem = seq_len;
    uint32_t off = 0u;
    while (rem > eff_max_m) {
        const uint32_t chunk = eff_max_m;
        if (!put_tokens(e, token_ids + off, chunk)) return BE_ERR_DISPATCH_FAILED;
        if (!forward_causal_internal(e, e->d_tok_in, chunk, start_pos + off, nullptr, slot_idx, false, false, token_ids + off)) {
            return BE_ERR_COMM_FAILED;
        }
        off += chunk;
        rem -= chunk;
    }

    if (!put_tokens(e, token_ids + off, rem)) return BE_ERR_DISPATCH_FAILED;
    const bool saved_cert = e->cert_head_ready;
    e->cert_head_ready = false;
    e->need_all_logits = true;
    const bool ran = forward_causal_internal(e, e->d_tok_in, rem, start_pos + off, nullptr, slot_idx, true, false, token_ids + off);
    e->cert_head_ready = saved_cert;
    e->need_all_logits = false;
    if (!ran || e->roce_fault) return BE_ERR_COMM_FAILED;

    const float* d_src_logits = e->d_logits;
#if defined(__CUDACC__)
    if (e->lm_head_sharded_b16 && e->opts.tp_world_size > 1u) {
        if (!spark_ensure_logits_full_tp_scratch(e)) {
            return BE_ERR_ALLOC_FAILED;
        }
        const uint32_t ctas = std::min<uint32_t>(256u, (e->info.vocab_size + 255u) >> 8u);
        bloodengine::spark::sampling::samp_launch_pdl(
            e->stream, dim3(ctas), dim3(256u), true,
            k_spark_unshuffle_b16_logits,
            e->d_logits, e->d_logits_full_tp, e->lm_head.N, e->info.vocab_size,
            e->opts.tp_rank, e->opts.tp_world_size);
        if (!e->roce || !check_roce_rc(e, be_roce_allreduce_f32(e->roce, e->d_logits_full_tp, e->info.vocab_size, e->stream), "tp_fwd_logits_slot")) {
            return BE_ERR_COMM_FAILED;
        }
        d_src_logits = e->d_logits_full_tp;
    }
#endif
    const uint32_t copy_n = std::min<uint32_t>(e->info.vocab_size, vocab_cap);
    if (cudaMemcpyAsync(out_logits_f32, d_src_logits, static_cast<size_t>(copy_n) * sizeof(float),
                        cudaMemcpyDeviceToHost, e->stream) != cudaSuccess ||
        cudaStreamSynchronize(e->stream) != cudaSuccess ||
        !check_roce_synced(e, "forward_logits_slot_sync")) {
        return BE_ERR_COMM_FAILED;
    }
    *out_vocab_len = copy_n;
    return BE_OK;
}

static bool spark_write_caller_logprobs(
    const be_sampling_desc_v2_t* sampling,
    const bloodengine::spark::sampling::SparkGpuSampleResult& res,
    uint32_t emit_idx = 0u) noexcept
{
    if (!sampling) return true;
    if (sampling->want_logprobs != 0u && sampling->out_sampled_logprobs_ptr != 0ULL) {
        float* dst_lp = reinterpret_cast<float*>(static_cast<uintptr_t>(sampling->out_sampled_logprobs_ptr));
        dst_lp[emit_idx] = res.sampled_logprob;
    }
    if (sampling->top_logprobs > 0u && sampling->out_top_logprobs_ptr != 0ULL) {
        const uint32_t k = std::min<uint32_t>(sampling->top_logprobs, BE_MAX_TOP_LOGPROBS_V2);
        auto* dst_top = reinterpret_cast<be_token_logprob_v2_t*>(static_cast<uintptr_t>(sampling->out_top_logprobs_ptr))
                      + static_cast<size_t>(emit_idx) * k;
        for (uint32_t r = 0u; r < k; ++r) {
            dst_top[r] = res.top_logprobs[r];
        }
    }
    return true;
}

static bool spark_forward_and_sample_slot(
    be_engine* e,
    uint32_t slot_idx,
    const int32_t* d_toks,
    const int32_t* h_toks,
    uint32_t M,
    uint32_t start_pos,
    bool capture_taps,
    const be_sampling_desc_v2_t* sampling,
    const int32_t* fallback_gen_hist,
    uint32_t fallback_gen_len,
    uint64_t step_pos,
    bloodengine::spark::sampling::SparkGpuSampleResult* out_res,
    bool sync_out = true)
{
    using namespace bloodengine::spark::sampling;
    if (!e || !d_toks || M == 0u || !out_res) return false;

    const bool can_slot_graph = w26d_samp_graph_enabled() &&
        (M == 1u) && !capture_taps && (slot_idx < be_engine::kMaxSlotGraphs) &&
        (d_toks == e->d_tok_in) && (e->opts.use_cuda_graph != 0u) && e->can_graph_decode &&
        !e->prof_enabled && (e->frontier_kind == 0u) && !e->strata_offload_active &&
        (e->info.num_experts == 0u || e->opts.tp_world_size <= 1u) &&
        (e->h_pos_pin != nullptr) && (e->d_pos_dev != nullptr);

    if (sampling_is_unconstrained_greedy(sampling)) {
        if (can_slot_graph) {
            e->h_pos_pin[0] = static_cast<int32_t>(start_pos);
            if (!e->slot_greedy_graph_ready[slot_idx]) {
                if (!put_position(e, e->h_pos_pin) || cudaStreamSynchronize(e->stream) != cudaSuccess) return false;
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool ok_c = forward_causal_internal(e, e->d_tok_in, 1u, 0u, e->d_pos_dev, slot_idx, true, false, nullptr);
                    cudaGraph_t g = nullptr;
                    if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && g != nullptr) {
                        if (ok_c && cudaGraphInstantiate(&e->slot_greedy_execs[slot_idx], g, nullptr, nullptr, 0) == cudaSuccess) {
                            e->slot_greedy_graphs[slot_idx]      = g;
                            e->slot_greedy_graph_ready[slot_idx] = true;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
            }
            if (e->slot_greedy_graph_ready[slot_idx]) {
                if (!put_position(e, e->h_pos_pin) ||
                    cudaGraphLaunch(e->slot_greedy_execs[slot_idx], e->stream) != cudaSuccess) {
                    return false;
                }
            } else {
                if (!forward_causal_internal(e, d_toks, M, start_pos, nullptr, slot_idx, true, capture_taps, h_toks)) {
                    return false;
                }
            }
        } else {
            if (!forward_causal_internal(e, d_toks, M, start_pos, nullptr, slot_idx, true, capture_taps, h_toks)) {
                return false;
            }
        }
        if (sync_out) {
            int32_t tok = -1;
            if (!get_tokens(e, &tok, 1u) || !check_roce_synced(e, "sample_greedy_sync")) return false;
            std::memset(out_res, 0, sizeof(*out_res));
            out_res->sampled_token_id     = tok;
            out_res->sampled_logprob      = 0.0f;
            out_res->top_count            = 0u;
            out_res->surviving_candidates = 1u;
        }
        return true;
    }

    /* Full exact logits required for T > 0, penalties, logit_bias, FSM bitmask, or online logprobs! */
    const bool saved_cert = e->cert_head_ready;
    e->cert_head_ready = false;
    e->need_all_logits = true;
    bool ran = false;
    if (can_slot_graph) {
        e->h_pos_pin[0] = static_cast<int32_t>(start_pos);
        if (!e->slot_logits_graph_ready[slot_idx]) {
            if (put_position(e, e->h_pos_pin) && cudaStreamSynchronize(e->stream) == cudaSuccess) {
                if (cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    const bool ok_c = forward_causal_internal(e, e->d_tok_in, 1u, 0u, e->d_pos_dev, slot_idx, true, false, nullptr);
                    cudaGraph_t g = nullptr;
                    if (cudaStreamEndCapture(e->stream, &g) == cudaSuccess && g != nullptr) {
                        if (ok_c && cudaGraphInstantiate(&e->slot_logits_execs[slot_idx], g, nullptr, nullptr, 0) == cudaSuccess) {
                            e->slot_logits_graphs[slot_idx]      = g;
                            e->slot_logits_graph_ready[slot_idx] = true;
                        } else {
                            cudaGraphDestroy(g);
                        }
                    }
                }
            }
        }
        if (e->slot_logits_graph_ready[slot_idx]) {
            ran = put_position(e, e->h_pos_pin) &&
                  (cudaGraphLaunch(e->slot_logits_execs[slot_idx], e->stream) == cudaSuccess);
        } else {
            ran = forward_causal_internal(e, d_toks, M, start_pos, nullptr, slot_idx, true, capture_taps, h_toks);
        }
    } else {
        ran = forward_causal_internal(e, d_toks, M, start_pos, nullptr, slot_idx, true, capture_taps, h_toks);
    }
    e->cert_head_ready = saved_cert;
    e->need_all_logits = false;
    if (!ran || e->roce_fault) return false;

    const float* d_src_logits = e->d_logits;
#if defined(__CUDACC__)
    if (e->lm_head_sharded_b16 && e->opts.tp_world_size > 1u) {
        if (!spark_ensure_logits_full_tp_scratch(e)) {
            return false;
        }
        const uint32_t ctas = std::min<uint32_t>(256u, (e->info.vocab_size + 255u) >> 8u);
        samp_launch_pdl(
            e->stream, dim3(ctas), dim3(256u), true,
            k_spark_unshuffle_b16_logits,
            e->d_logits, e->d_logits_full_tp, e->lm_head.N, e->info.vocab_size,
            e->opts.tp_rank, e->opts.tp_world_size);
        if (!e->roce || !check_roce_rc(e, be_roce_allreduce_f32(e->roce, e->d_logits_full_tp, e->info.vocab_size, e->stream), "tp_samp_logits")) {
            return false;
        }
        d_src_logits = e->d_logits_full_tp;
    }

    if (spark_enqueue_gpu_sample(
            e, d_src_logits, e->info.vocab_size, sampling,
            fallback_gen_hist, fallback_gen_len, step_pos,
            out_res, sync_out, true) != cudaSuccess) {
        return false;
    }
    if (sync_out) {
        if (!check_roce_synced(e, "gpu_sampler_sync")) return false;
        if (e->roce && e->opts.tp_world_size > 1u) {
            int32_t ctrl[16]{};
            ctrl[0] = out_res->sampled_token_id;
            if (!check_roce_rc(e, be_roce_bcast_ctrl_64b(e->roce, ctrl), "tp_samp_bcast")) return false;
            out_res->sampled_token_id = ctrl[0];
        }
        spark_write_caller_logprobs(sampling, *out_res, 0u);
    }
    return true;
#else
    (void)d_src_logits;
    cudaStreamSynchronize(e->stream);
    spark_sample_logits_host(
        e->d_logits, e->info.vocab_size, sampling,
        fallback_gen_hist, fallback_gen_len, step_pos, out_res);
    if (sync_out) {
        spark_write_caller_logprobs(sampling, *out_res, 0u);
    }
    return true;
#endif
}

extern "C" int32_t be_engine_match_and_restore_prefix_slot(
    be_engine_t *e,
    uint32_t slot_idx,
    const int32_t *prompt_ids,
    uint32_t prompt_len,
    const char *explicit_key_hex,
    uint32_t *out_restored_tokens,
    uint64_t *out_ssd_read_bytes,
    double *out_load_ms)
{
    if (out_restored_tokens) *out_restored_tokens = 0u;
    if (out_ssd_read_bytes)  *out_ssd_read_bytes  = 0ULL;
    if (out_load_ms)         *out_load_ms         = 0.0;
    if (!e || e->is_bert || !out_restored_tokens ||
        slot_idx >= be_engine_max_batch_slots(e) ||
        slot_idx >= be_engine::kMaxSparkBatchSlots) {
        return BE_ERR_INVALID_ARG;
    }
    /* Strict Rule (P0-1): restored_tokens MUST NEVER equal or exceed prompt_len!
     * Token-verified matching ALSO requires non-null prompt_ids! */
    if (!prompt_ids || prompt_len <= 1u || prompt_len > e->opts.max_seq_len) {
        return BE_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < prompt_len; ++i) {
        if (prompt_ids[i] < 0 || static_cast<uint32_t>(prompt_ids[i]) >= e->info.vocab_size) {
            return BE_ERR_INVALID_ARG;
        }
    }
    if (!e->prefix_model) return BE_OK;

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t max_restore = prompt_len - 1u; /* strictly < prompt_len! */
    const bool has_rec = spark_has_recurrent_or_frontier_state(e);
    uint32_t restored = 0u;
    uint64_t read_bytes = 0ULL;
    bool df2_ok = false;

    if (!e->has_ssd_cache) {
        if (slot_idx == 0u) {
            const uint64_t key = spark_explicit_or_token_key(e->prefix_model, prompt_ids, max_restore, explicit_key_hex);
            const std::string fpath = spark_fallback_prefix_file_path(e->prefix_model, key);
            double ms = 0.0;
            uint32_t got = 0u;
            if (load_prefix(e, fpath.c_str(), &got, &ms, prompt_ids, prompt_len) == BE_OK &&
                got > 0u && got <= max_restore) {
                restored = got;
                read_bytes = 4096ULL + be_ssd_align_up(prefix_bytes(e, got) + (has_rec ? spark_state_tail_bytes(e, got) : 0u));
            }
        }
    } else {
        e->ssd_flusher.drain();

        /* 1. If an explicit key was requested, probe it first and strictly clamp `target_n <= max_restore`! */
        if (explicit_key_hex && explicit_key_hex[0] != '\0') {
            const uint64_t exp_k = spark_explicit_or_token_key(e->prefix_model, prompt_ids, max_restore, explicit_key_hex);
            const uint32_t sidx  = be_ssd_find_by_key(&e->ssd_cache, exp_k);
            if (sidx != BE_SSD_NONE) {
                const be_ssd_slot_meta_t& sm = e->ssd_cache.slots[sidx];
                if (sm.active && sm.model_tag == e->prefix_model && sm.token_count > 0u && sm.token_count <= prompt_len) {
                    const uint32_t target_n = std::min<uint32_t>(sm.token_count, max_restore);
                    if (spark_restore_pool_chain_slot(e, slot_idx, exp_k, sm.token_count, target_n, prompt_ids, &read_bytes)) {
                        restored = target_n;
                    }
                }
            }
        }

        /* 2. Automatic longest-prefix token-verified scan across `max_restore`, active turn lengths, & 256-tok boundaries! */
        if (restored == 0u) {
            std::vector<uint32_t> cand_lens;
            cand_lens.reserve(64u + e->ssd_cache.active_entries);
            cand_lens.push_back(max_restore);
            if (!has_rec) {
                for (uint32_t b = 256u; b < max_restore; b += 256u) cand_lens.push_back(b);
            }
            if (e->ssd_cache.slots) {
                for (uint32_t si = 0u; si < e->ssd_cache.max_slots; ++si) {
                    const be_ssd_slot_meta_t& sm = e->ssd_cache.slots[si];
                    if (sm.active && sm.model_tag == e->prefix_model && sm.token_count > 0u && sm.token_count < max_restore) {
                        cand_lens.push_back(sm.token_count);
                    }
                }
            }
            std::sort(cand_lens.begin(), cand_lens.end());
            cand_lens.erase(std::unique(cand_lens.begin(), cand_lens.end()), cand_lens.end());

            std::vector<uint64_t> cand_keys(cand_lens.size(), 0ULL);
            {
                const uint8_t* raw_p = reinterpret_cast<const uint8_t*>(prompt_ids);
                uint64_t h = 14695981039346656037ULL;
                size_t ci = 0u;
                for (uint32_t t = 0u; t < max_restore; ++t) {
                    const uint8_t* tp = raw_p + static_cast<size_t>(t) * sizeof(*prompt_ids);
                    for (size_t b = 0u; b < sizeof(*prompt_ids); ++b) {
                        h ^= static_cast<uint64_t>(tp[b]);
                        h *= 1099511628211ULL;
                    }
                    const uint32_t len_now = t + 1u;
                    while (ci < cand_lens.size() && cand_lens[ci] == len_now) {
                        cand_keys[ci++] = e->prefix_model ^ h;
                    }
                }
            }

            for (size_t ri = cand_lens.size(); ri > 0u; --ri) {
                const uint32_t cand_n = cand_lens[ri - 1u];
                const uint64_t cand_k = cand_keys[ri - 1u];
                const uint32_t sidx   = be_ssd_find_by_key(&e->ssd_cache, cand_k);
                if (sidx == BE_SSD_NONE) continue;
                if (e->ssd_cache.slots[sidx].model_tag != e->prefix_model ||
                    e->ssd_cache.slots[sidx].token_count != cand_n) {
                    continue;
                }
                if (spark_restore_pool_chain_slot(e, slot_idx, cand_k, cand_n, cand_n, prompt_ids, &read_bytes)) {
                    restored = cand_n;
                    break;
                }
            }

            /* 3. Pure-attention over-saved entry clamp (`saved_tokens >= prompt_len` -> clamp strictly to `prompt_len - 1`)! */
            if (restored == 0u && !has_rec && e->ssd_cache.slots) {
                const uint64_t full_k = spark_explicit_or_token_key(e->prefix_model, prompt_ids, prompt_len, nullptr);
                const uint32_t sidx   = be_ssd_find_by_key(&e->ssd_cache, full_k);
                if (sidx != BE_SSD_NONE &&
                    e->ssd_cache.slots[sidx].active &&
                    e->ssd_cache.slots[sidx].model_tag == e->prefix_model &&
                    e->ssd_cache.slots[sidx].token_count == prompt_len &&
                    !spark_has_swa_window_exceeded(e, prompt_len)) {
                    if (spark_restore_pool_chain_slot(e, slot_idx, full_k, prompt_len, max_restore, prompt_ids, &read_bytes)) {
                        restored = max_restore;
                    }
                }
            }
        }

        /* Restore warm DFlash2 companion circular-ring KV when slot 0 hits! */
        if (restored > 0u && slot_idx == 0u && spark_df2_prefix_enabled(e) && e->df2.loaded) {
            const size_t df2_pay = df2_prefix_bytes(e, restored);
            if (df2_pay > 0u) {
                uint8_t* df2_buf = e->ssd_flusher.acquire_df2_staging(df2_pay);
                if (df2_buf) {
                    uint64_t c_lo = 0ULL, c_hi = 0ULL;
                    be_ssd_hash_tokens_128(prompt_ids, restored, e->prefix_model, &c_lo, &c_hi);
                    constexpr uint64_t kDf2Salt = 0x4446324B56504658ULL;
                    const uint64_t tok_k = spark_explicit_or_token_key(e->prefix_model, prompt_ids, restored, nullptr);
                    const uint64_t df2_key = tok_k ^ kDf2Salt;
                    const uint64_t df2_model = e->prefix_model ^ df2_prefix_sig(e->df2) ^ kDf2Salt;
                    size_t dbytes = 0u;
                    uint32_t dtoks = 0u;
                    if (be_ssd_cache_get_tagged(&e->ssd_cache, df2_key, df2_model, c_lo, c_hi, restored,
                                                df2_buf, df2_pay, &dbytes, &dtoks) == 0 &&
                        dbytes == df2_pay && dtoks == restored &&
                        spark_check_bf16_finite(reinterpret_cast<const uint16_t*>(df2_buf), df2_pay / sizeof(uint16_t)) &&
                        copy_df2_prefix(e, restored, df2_buf, true)) {
                        e->df2.kv_len = restored;
                        e->df2_restored_pos = restored;
                        read_bytes += dbytes;
                        df2_ok = true;
                    }
                }
            }
        }
        e->ssd_flusher.refresh_stats_after_fg_op();
    }

    if (slot_idx == 0u && !df2_ok) {
        e->df2_restored_pos = 0u;
    }
    if (e->roce && e->opts.tp_world_size > 1u) {
        const uint64_t vote[8] = { restored, prompt_len, df2_ok ? 1ULL : 0ULL };
        int agree = 0;
        if (be_roce_agree_ctrl_64b(e->roce, vote, &agree) != BE_OK) return BE_ERR_COMM_FAILED;
        if (!agree) {
            (void)be_engine_reset_slot_state(e, slot_idx);
            restored = 0u;
            read_bytes = 0ULL;
        }
    }

    *out_restored_tokens = restored;
    if (out_ssd_read_bytes) *out_ssd_read_bytes = read_bytes;
    if (out_load_ms) {
        *out_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return BE_OK;
}

extern "C" int32_t be_engine_save_prefix_verified_slot(
    be_engine_t *e,
    uint32_t slot_idx,
    const int32_t *token_ids,
    uint32_t seq_len,
    uint32_t base_hit_seq,
    const char *explicit_key_hex,
    uint64_t *out_ssd_write_bytes,
    double *out_save_ms)
{
    if (!e || e->is_bert || !token_ids || seq_len == 0u || seq_len > e->opts.max_seq_len ||
        slot_idx >= be_engine_max_batch_slots(e) ||
        slot_idx >= be_engine::kMaxSparkBatchSlots) {
        return BE_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < seq_len; ++i) {
        if (token_ids[i] < 0 || static_cast<uint32_t>(token_ids[i]) >= e->info.vocab_size) {
            return BE_ERR_INVALID_ARG;
        }
    }
    const bool save_df2 = (slot_idx == 0u) && spark_df2_prefix_enabled(e) && e->df2.loaded && (e->df2.kv_len == seq_len);
    return spark_save_delta_pool_slot(
        e, slot_idx, token_ids, seq_len, base_hit_seq, explicit_key_hex,
        save_df2, out_ssd_write_bytes, out_save_ms);
}

extern "C" int32_t be_engine_prefill_sampled_slot(
    be_engine_t *e,
    uint32_t slot_idx,
    const int32_t *token_ids,
    uint32_t seq_len,
    uint32_t start_pos,
    uint32_t enable_spec,
    uint32_t auto_save_prefix_m1,
    const int32_t *full_prompt_ids,
    uint32_t full_prompt_len,
    const be_sampling_desc_v2_t *sampling,
    int32_t *out_first_token,
    double *out_prefill_ms,
    uint64_t *out_ssd_write_bytes)
{
    if (out_first_token)     *out_first_token     = -1;
    if (out_prefill_ms)      *out_prefill_ms      = 0.0;
    if (out_ssd_write_bytes) *out_ssd_write_bytes = 0ULL;
    if (!e || e->is_bert || !token_ids || seq_len == 0u || !out_first_token ||
        slot_idx >= be_engine_max_batch_slots(e) ||
        slot_idx >= be_engine::kMaxSparkBatchSlots ||
        start_pos >= e->opts.max_seq_len || seq_len > e->opts.max_seq_len - start_pos) {
        return BE_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < seq_len; ++i) {
        if (token_ids[i] < 0 || static_cast<uint32_t>(token_ids[i]) >= e->info.vocab_size) {
            return BE_ERR_INVALID_ARG;
        }
    }

    e->roce_fault = false;
    if (!check_roce_synced(e, "prefill_sampled_slot_entry")) return BE_ERR_COMM_FAILED;

    be_cancel_cb_t cancel_cb = (sampling && sampling->cancel_cb_ptr != 0ULL)
        ? reinterpret_cast<be_cancel_cb_t>(static_cast<uintptr_t>(sampling->cancel_cb_ptr))
        : nullptr;
    void* cancel_ctx = (sampling && sampling->cancel_cb_ptr != 0ULL)
        ? reinterpret_cast<void*>(static_cast<uintptr_t>(sampling->cancel_ctx_ptr))
        : nullptr;

    const bool greedy_unconstrained = bloodengine::spark::sampling::sampling_is_unconstrained_greedy(sampling);
    const bool use_df2 = (slot_idx == 0u) && (enable_spec != 0u) && greedy_unconstrained && e->df2.loaded;
    if (slot_idx == 0u && e->df2.loaded) {
        if (use_df2) {
            /* kv_len == start_pos: the next part of a prompt this chat is still reading. */
            if (start_pos > 0u && (e->df2_restored_pos == start_pos || e->df2.kv_len == start_pos)) {
                e->df2.kv_len = start_pos;
            } else {
                e->df2.reset_kv();
            }
            e->df2.reset_active_vocab();
            const uint32_t df_max_k = std::min(15u, e->df2.block_size > 1u ? (e->df2.block_size - 1u) : 15u);
            e->df2.ctrl.reset(e->opts.draft_k > 0u ? std::min(e->opts.draft_k, df_max_k) : df_max_k);
            if (full_prompt_ids && full_prompt_len == start_pos + seq_len) {
                e->df2.note_tokens(full_prompt_ids, full_prompt_len);
            } else {
                e->df2.note_tokens(token_ids, seq_len);
            }
        }
        e->df2_restored_pos = 0u;
    }

    if (slot_idx == 0u) {
        if (start_pos == 0u) {
            e->step_history.assign(token_ids, token_ids + seq_len);
        } else {
            if (e->step_history.size() > start_pos) e->step_history.resize(start_pos);
            e->step_history.insert(e->step_history.end(), token_ids, token_ids + seq_len);
        }
    }

    const uint32_t total_prompt_len = start_pos + seq_len;
    const uint32_t boundary_seq     = (total_prompt_len > 1u) ? (total_prompt_len - 1u) : 0u;
    const int32_t* pfx_tokens       = (full_prompt_ids && full_prompt_len >= total_prompt_len)
                                      ? full_prompt_ids
                                      : ((start_pos == 0u) ? token_ids : nullptr);
    const bool has_rec              = spark_has_recurrent_or_frontier_state(e);
    const bool df2_ring_wraps       = use_df2 && spark_df2_prefix_enabled(e) &&
                                      (e->df2.kv_cap > 0u) && (total_prompt_len > e->df2.kv_cap);
    const bool want_auto_save       = (auto_save_prefix_m1 != 0u) && e->prefix_model &&
                                      (pfx_tokens != nullptr) && (seq_len >= 2u) && (boundary_seq > start_pos);
    const bool do_boundary_save     = want_auto_save && (has_rec || df2_ring_wraps);
    const uint32_t eff_max_m        = e->exact_prefill_parity ? std::min<uint32_t>(e->max_m, 16u) : e->max_m;

    const auto t_pf0 = std::chrono::steady_clock::now();
    uint64_t written_ssd = 0ULL;

    auto run_prefix_chunks = [&](uint32_t off_lo, uint32_t off_hi) -> int32_t {
        uint32_t rem = off_hi - off_lo;
        uint32_t off = off_lo;
        while (rem > 0u) {
            if (spark_is_cancelled(e, cancel_cb, cancel_ctx)) {
                return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_CANCELLED;
            }
            const uint32_t chunk = std::min(rem, eff_max_m);
            const uint32_t cur_pos = start_pos + off;
            const bool need_df_chunk = use_df2 && (off + chunk + e->df2.sliding_window > seq_len);
            if (!put_tokens(e, token_ids + off, chunk)) return BE_ERR_DISPATCH_FAILED;
            if (!forward_causal_internal(e, e->d_tok_in, chunk, cur_pos, nullptr, slot_idx, false, need_df_chunk, token_ids + off)) {
                return BE_ERR_COMM_FAILED;
            }
            if (slot_idx == 0u && greedy_unconstrained && enable_spec != 0u) {
                if (e->frontier_kind == 3u && e->ling33_rt && e->ling33_rt->has_native_spec()) {
                    e->ling33_rt->dspark_commit_taps(e, cur_pos, chunk);
                } else if (e->frontier_kind == 5u && e->glm54_rt && e->glm54_rt->has_native_spec()) {
                    e->glm54_rt->commit_taps(e, cur_pos, chunk);
                } else if (e->frontier_kind == 6u && e->kimi31_rt && e->kimi31_rt->has_native_spec()) {
                    e->kimi31_rt->dflash_commit_taps(e, cur_pos, chunk);
                } else if (e->frontier_kind == 8u && e->inkling2_rt && e->inkling2_rt->has_native_spec()) {
                    e->inkling2_rt->mtp_commit_taps(e, cur_pos, chunk);
                }
            }
            if (need_df_chunk) {
                df2_commit_taps(e, chunk);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
            } else if (use_df2) {
                e->df2.kv_len += chunk;
            }
            off += chunk;
            rem -= chunk;
        }
        return BE_OK;
    };

    bloodengine::spark::sampling::SparkGpuSampleResult sres{};
    if (do_boundary_save) {
        /* Execute `[0 .. seq_len - 1)` first so KV + recurrent/frontier state are at exact `prompt_len - 1`,
         * persist incremental row-delta `[start_pos .. prompt_len - 1)`, then execute final token `[seq_len - 1]`
         * as M=1 so cold prefill and repeated-prompt warm restore are 0-ULP bit-identical! */
        const int32_t rc_a = run_prefix_chunks(0u, seq_len - 1u);
        if (rc_a != BE_OK) return rc_a;

        const bool save_df2 = use_df2 && spark_df2_prefix_enabled(e) && (e->df2.kv_len == boundary_seq);
        (void)spark_save_delta_pool_slot(
            e, slot_idx, pfx_tokens, boundary_seq, start_pos, nullptr, save_df2, &written_ssd, nullptr);

        if (spark_is_cancelled(e, cancel_cb, cancel_ctx)) {
            return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_CANCELLED;
        }
        const uint32_t last_off = seq_len - 1u;
        const uint32_t last_pos = start_pos + last_off;
        if (!put_tokens(e, token_ids + last_off, 1u)) return BE_ERR_DISPATCH_FAILED;
        if (!spark_forward_and_sample_slot(
                e, slot_idx, e->d_tok_in, token_ids + last_off, 1u, last_pos, use_df2,
                sampling, nullptr, 0u, static_cast<uint64_t>(last_pos), &sres, true)) {
            return BE_ERR_COMM_FAILED;
        }
        if (slot_idx == 0u && greedy_unconstrained && enable_spec != 0u) {
            if (e->frontier_kind == 3u && e->ling33_rt && e->ling33_rt->has_native_spec()) {
                e->ling33_rt->dspark_commit_taps(e, last_pos, 1u);
            } else if (e->frontier_kind == 5u && e->glm54_rt && e->glm54_rt->has_native_spec()) {
                e->glm54_rt->commit_taps(e, last_pos, 1u);
            } else if (e->frontier_kind == 6u && e->kimi31_rt && e->kimi31_rt->has_native_spec()) {
                e->kimi31_rt->dflash_commit_taps(e, last_pos, 1u);
            } else if (e->frontier_kind == 8u && e->inkling2_rt && e->inkling2_rt->has_native_spec()) {
                e->inkling2_rt->mtp_commit_taps(e, last_pos, 1u);
            }
        }
        if (use_df2) {
            df2_commit_taps(e, 1u);
            if (e->roce_fault) return BE_ERR_COMM_FAILED;
        }
    } else {
        if (seq_len > 1u) {
            const uint32_t last_chunk = ((seq_len - 1u) % eff_max_m) + 1u;
            const uint32_t prefix_part = seq_len - last_chunk;
            if (prefix_part > 0u) {
                const int32_t rc_p = run_prefix_chunks(0u, prefix_part);
                if (rc_p != BE_OK) return rc_p;
            }
            if (spark_is_cancelled(e, cancel_cb, cancel_ctx)) {
                return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_CANCELLED;
            }
            const uint32_t cur_pos = start_pos + prefix_part;
            const bool need_df_chunk = use_df2 && (prefix_part + last_chunk + e->df2.sliding_window > seq_len);
            if (!put_tokens(e, token_ids + prefix_part, last_chunk)) return BE_ERR_DISPATCH_FAILED;
            if (!spark_forward_and_sample_slot(
                    e, slot_idx, e->d_tok_in, token_ids + prefix_part, last_chunk, cur_pos, need_df_chunk,
                    sampling, nullptr, 0u, static_cast<uint64_t>(start_pos + seq_len - 1u), &sres, true)) {
                return BE_ERR_COMM_FAILED;
            }
            if (slot_idx == 0u && greedy_unconstrained && enable_spec != 0u) {
                if (e->frontier_kind == 3u && e->ling33_rt && e->ling33_rt->has_native_spec()) {
                    e->ling33_rt->dspark_commit_taps(e, cur_pos, last_chunk);
                } else if (e->frontier_kind == 5u && e->glm54_rt && e->glm54_rt->has_native_spec()) {
                    e->glm54_rt->commit_taps(e, cur_pos, last_chunk);
                } else if (e->frontier_kind == 6u && e->kimi31_rt && e->kimi31_rt->has_native_spec()) {
                    e->kimi31_rt->dflash_commit_taps(e, cur_pos, last_chunk);
                } else if (e->frontier_kind == 8u && e->inkling2_rt && e->inkling2_rt->has_native_spec()) {
                    e->inkling2_rt->mtp_commit_taps(e, cur_pos, last_chunk);
                }
            }
            if (need_df_chunk) {
                df2_commit_taps(e, last_chunk);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
            } else if (use_df2) {
                e->df2.kv_len += last_chunk;
            }
        } else {
            if (spark_is_cancelled(e, cancel_cb, cancel_ctx)) {
                return e->roce_fault ? BE_ERR_COMM_FAILED : BE_ERR_CANCELLED;
            }
            if (!put_tokens(e, token_ids, 1u)) return BE_ERR_DISPATCH_FAILED;
            if (!spark_forward_and_sample_slot(
                    e, slot_idx, e->d_tok_in, token_ids, 1u, start_pos, use_df2,
                    sampling, nullptr, 0u, static_cast<uint64_t>(start_pos), &sres, true)) {
                return BE_ERR_COMM_FAILED;
            }
            if (slot_idx == 0u && greedy_unconstrained && enable_spec != 0u) {
                if (e->frontier_kind == 3u && e->ling33_rt && e->ling33_rt->has_native_spec()) {
                    e->ling33_rt->dspark_commit_taps(e, start_pos, 1u);
                } else if (e->frontier_kind == 5u && e->glm54_rt && e->glm54_rt->has_native_spec()) {
                    e->glm54_rt->commit_taps(e, start_pos, 1u);
                } else if (e->frontier_kind == 6u && e->kimi31_rt && e->kimi31_rt->has_native_spec()) {
                    e->kimi31_rt->dflash_commit_taps(e, start_pos, 1u);
                } else if (e->frontier_kind == 8u && e->inkling2_rt && e->inkling2_rt->has_native_spec()) {
                    e->inkling2_rt->mtp_commit_taps(e, start_pos, 1u);
                }
            }
            if (use_df2) {
                df2_commit_taps(e, 1u);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
            }
        }
        if (want_auto_save) {
            /* Pure-attention (non-wrapping DFlash2 ring): KV rows `[start_pos .. boundary_seq)` are untouched by
             * the final prompt token, so enqueue pinned async delta save AFTER unsplit prefill (`0-ULP` Turn-1
             * parity with `BE_PREFIX_CACHE_OFF` and zero extra M=1 kernel launch!). */
            const bool save_df2 = use_df2 && spark_df2_prefix_enabled(e) && (e->df2.kv_len >= boundary_seq);
            (void)spark_save_delta_pool_slot(
                e, slot_idx, pfx_tokens, boundary_seq, start_pos, nullptr, save_df2, &written_ssd, nullptr);
        }
    }

    if (use_df2) e->df2.note_token(sres.sampled_token_id);
    if (slot_idx == 0u) e->step_history.push_back(sres.sampled_token_id);

    *out_first_token = sres.sampled_token_id;
    if (out_ssd_write_bytes) *out_ssd_write_bytes = written_ssd;
    if (out_prefill_ms) {
        *out_prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf0).count();
    }
    return BE_OK;
}

extern "C" int32_t be_engine_decode_sampled_slot(
    be_engine_t *e,
    uint32_t slot_idx,
    int32_t cur_token,
    uint32_t pos,
    uint32_t enable_spec,
    uint32_t max_burst,
    const be_sampling_desc_v2_t *sampling,
    const int32_t *fallback_gen_hist,
    uint32_t fallback_gen_len,
    int32_t *out_tokens,
    uint32_t *out_count,
    uint32_t *out_drafted,
    uint32_t *out_accepted)
{
    if (out_count)    *out_count    = 0u;
    if (out_drafted)  *out_drafted  = 0u;
    if (out_accepted) *out_accepted = 0u;
    if (!e || e->is_bert || !out_tokens || !out_count || max_burst == 0u ||
        slot_idx >= be_engine_max_batch_slots(e) ||
        slot_idx >= be_engine::kMaxSparkBatchSlots ||
        cur_token < 0 || static_cast<uint32_t>(cur_token) >= e->info.vocab_size ||
        pos >= e->opts.max_seq_len) {
        return BE_ERR_INVALID_ARG;
    }

    const bool greedy_unconstrained = bloodengine::spark::sampling::sampling_is_unconstrained_greedy(sampling);
    if (slot_idx == 0u && greedy_unconstrained) {
        return be_engine_decode_step_greedy(
            e, cur_token, pos, enable_spec, max_burst,
            out_tokens, out_count, out_drafted, out_accepted);
    }

    e->roce_fault = false;
    if (!check_roce_synced(e, "decode_sampled_slot_entry")) return BE_ERR_COMM_FAILED;

    /* Wave 27B: Lossless Leviathan et al. Rejection-Sampled Native MTP at T > 0 (Qwen4)! */
    if (slot_idx == 0u && !greedy_unconstrained && enable_spec != 0u && max_burst >= 2u &&
        e->frontier_kind == 1u && e->qwen4_rt && e->qwen4_rt->has_native_spec() &&
        !e->roce && e->opts.tp_world_size <= 1u && pos + 2u < e->opts.max_seq_len) {
        if (spark_sampled_mtp_eligible(sampling)) {
            if (!e->step_frontier_checked) {
                if (!prepare_frontier_rollback(e, &e->step_frontier_ok)) return BE_ERR_COMM_FAILED;
                e->step_frontier_checked = true;
            }
            if (e->step_frontier_ok) {
                int32_t emitted[2] = { 0, 0 };
                uint32_t n_emit = 0u;
                bool accepted = false;
                if (e->qwen4_rt->generate_mtp_spec_sampled(
                        e, cur_token, pos, sampling,
                        fallback_gen_hist, fallback_gen_len,
                        emitted, n_emit, accepted)) {
                    if (n_emit > max_burst) n_emit = max_burst;
                    if (n_emit > 0u) {
                        for (uint32_t k = 0u; k < n_emit; ++k) {
                            out_tokens[k] = emitted[k];
                            e->step_history.push_back(emitted[k]);
                        }
                        *out_count = n_emit;
                        e->slot_recurrent_pos[0] = pos + n_emit;
                        if (out_drafted)  *out_drafted  = 1u;
                        if (out_accepted) *out_accepted = accepted ? 1u : 0u;
                        return BE_OK;
                    }
                }
            }
        } else if (!e->logged_tpos_spec_bypass) {
            fprintf(stderr,
                    "[serve] %s T>0 request uses constraints (FSM/logprobs/top_a) incompatible with MTP SpecDec; running CUDA-graphed GPU-sampled AR\n",
                    e->info.arch_name);
            e->logged_tpos_spec_bypass = true;
        }
    }

    if (!put_tokens(e, &cur_token, 1u)) return BE_ERR_DISPATCH_FAILED;

    bloodengine::spark::sampling::SparkGpuSampleResult sres{};
    if (!spark_forward_and_sample_slot(
            e, slot_idx, e->d_tok_in, &cur_token, 1u, pos, false,
            sampling, fallback_gen_hist, fallback_gen_len,
            static_cast<uint64_t>(pos), &sres, true)) {
        return BE_ERR_COMM_FAILED;
    }

    out_tokens[0] = sres.sampled_token_id;
    *out_count = 1u;
    if (slot_idx == 0u) e->step_history.push_back(sres.sampled_token_id);
    return BE_OK;
}

static bool spark_ensure_batch_io_scratch(be_engine* e, size_t total_in_toks, bool need_full_tp) {
    if (total_in_toks > e->batch_tok_pin_cap) {
        if (e->h_batch_tok_pin) cudaFreeHost(e->h_batch_tok_pin);
        const size_t cap = std::max<size_t>(total_in_toks, 256ULL);
        if (cudaHostAlloc(&e->h_batch_tok_pin, cap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            e->h_batch_tok_pin = nullptr;
            e->batch_tok_pin_cap = 0u;
            return false;
        }
        e->batch_tok_pin_cap = cap;
    }
    if (total_in_toks > e->d_batch_tok_cap) {
        if (e->d_batch_tok_in) cudaFree(e->d_batch_tok_in);
        const size_t cap = std::max<size_t>(total_in_toks, 256ULL);
        if (cudaMalloc(&e->d_batch_tok_in, cap * sizeof(int32_t)) != cudaSuccess) {
            e->d_batch_tok_in = nullptr;
            e->d_batch_tok_cap = 0u;
            return false;
        }
        e->d_batch_tok_cap = cap;
    }
    if (!e->h_batch_out_pin) {
        if (cudaHostAlloc(&e->h_batch_out_pin,
                          static_cast<size_t>(be_engine::kMaxSparkBatchSlots) * sizeof(int32_t),
                          cudaHostAllocDefault) != cudaSuccess) {
            e->h_batch_out_pin = nullptr;
            return false;
        }
    }
    if (need_full_tp && (!e->d_logits_full_tp || e->logits_full_tp_cap < e->info.vocab_size)) {
        if (e->d_logits_full_tp) cudaFree(e->d_logits_full_tp);
        if (cudaMalloc(&e->d_logits_full_tp,
                       static_cast<size_t>(e->info.vocab_size) * sizeof(float)) != cudaSuccess) {
            e->d_logits_full_tp = nullptr;
            e->logits_full_tp_cap = 0u;
            return false;
        }
        e->logits_full_tp_cap = e->info.vocab_size;
    }
    return true;
}

extern "C" int32_t be_engine_step_multi_slot_async(
    be_engine_t *e,
    const be_spark_batch_slot_req_t *reqs,
    uint32_t num_reqs,
    void *done_cuda_event,
    int32_t *out_tokens_pinned,
    float *out_logprobs_pinned)
{
    const uint32_t max_slots = be_engine_max_batch_slots(e);
    if (!e || e->is_bert || !reqs || num_reqs == 0u ||
        num_reqs > be_engine::kMaxSparkBatchSlots ||
        num_reqs > max_slots ||
        !out_tokens_pinned) {
        return BE_ERR_INVALID_ARG;
    }
    if (num_reqs > 1u && spark_frontier_max_batch_slots(e) <= 1u) {
        return BE_ERR_UNAVAILABLE;
    }

    size_t total_in_toks = 0u;
    for (uint32_t b = 0u; b < num_reqs; ++b) {
        const auto& r = reqs[b];
        if (!r.tokens || r.token_count == 0u ||
            r.slot_idx >= max_slots ||
            r.slot_idx >= be_engine::kMaxSparkBatchSlots ||
            r.start_pos >= e->opts.max_seq_len ||
            r.token_count > e->opts.max_seq_len - r.start_pos) {
            return BE_ERR_INVALID_ARG;
        }
        for (uint32_t t = 0u; t < r.token_count; ++t) {
            if (r.tokens[t] < 0 || static_cast<uint32_t>(r.tokens[t]) >= e->info.vocab_size) {
                return BE_ERR_INVALID_ARG;
            }
        }
        total_in_toks += r.token_count;
    }

    e->roce_fault = false;
    if (!check_roce_synced(e, "multi_slot_step_entry")) return BE_ERR_COMM_FAILED;

    const bool need_full_tp = e->lm_head_sharded_b16 && (e->opts.tp_world_size > 1u);
    if (!spark_ensure_batch_io_scratch(e, total_in_toks, need_full_tp)) {
        return BE_ERR_ALLOC_FAILED;
    }

    size_t flat_off = 0u;
    for (uint32_t b = 0u; b < num_reqs; ++b) {
        std::memcpy(e->h_batch_tok_pin + flat_off, reqs[b].tokens, static_cast<size_t>(reqs[b].token_count) * sizeof(int32_t));
        flat_off += reqs[b].token_count;
    }
    if (cudaMemcpyAsync(e->d_batch_tok_in, e->h_batch_tok_pin, total_in_toks * sizeof(int32_t),
                        cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
        return BE_ERR_DISPATCH_FAILED;
    }

#if defined(__CUDACC__)
    /* True Batched Continuous Decode Fast Path (`B = 1..128`, ragged arbitrary `slot_idx` & `start_pos`,
     * covering generic dense models AND Hy4.1-Flash `B = 1..16` ragged MLA+NVFP4!):
     * Reads model weights ONCE across all `B` concurrent slots with shared batched `lm_head`,
     * single-launch batched argmax + coalesced D2H DMA, and full GPU sampler support. */
    const bool hy41_batched_ok = (e->frontier_kind == 2u && e->hy41_rt &&
                                  e->hy41_rt->supports_multi_slot() &&
                                  num_reqs <= 16u);
    bool can_batched_decode = (num_reqs >= 1u) && (num_reqs <= e->alloc_m_rows) &&
                              (hy41_batched_ok ||
                               (batch_decode_covers(e) && (e->opts.kv_mode == BE_KV_FP8_DEFAULT)));
    if (can_batched_decode) {
        uint64_t slot_mask[2] = { 0ULL, 0ULL };
        for (uint32_t b = 0u; b < num_reqs; ++b) {
            if (reqs[b].token_count != 1u) { can_batched_decode = false; break; }
            const uint32_t sid = reqs[b].slot_idx;
            const uint64_t bit = 1ULL << (sid & 63u);
            if ((slot_mask[sid >> 6u] & bit) != 0ULL) { can_batched_decode = false; break; }
            slot_mask[sid >> 6u] |= bit;
        }
    }
    if (can_batched_decode) {
        uint32_t slot_ids[be_engine::kMaxSparkBatchSlots]{};
        uint32_t seq_lens[be_engine::kMaxSparkBatchSlots]{};
        be_sampling_desc_v2_t local_samps[be_engine::kMaxSparkBatchSlots]{};
        const be_sampling_desc_v2_t* eff_samps[be_engine::kMaxSparkBatchSlots]{};
        bool is_greedy[be_engine::kMaxSparkBatchSlots]{};
        bool all_greedy = true;

        for (uint32_t b = 0u; b < num_reqs; ++b) {
            const auto& r = reqs[b];
            slot_ids[b] = r.slot_idx;
            seq_lens[b] = r.start_pos;
            const be_sampling_desc_v2_t* es = r.sampling;
            if (r.use_rng_override != 0u) {
                if (r.sampling) local_samps[b] = *r.sampling;
                else            local_samps[b].abi_version = BLOODENGINE_ABI_V2;
                local_samps[b].rng_seed = r.rng_seed_override;
                es = &local_samps[b];
            }
            eff_samps[b] = es;
            is_greedy[b] = bloodengine::spark::sampling::sampling_is_unconstrained_greedy(es);
            if (!is_greedy[b]) all_greedy = false;
        }

        const bool fwd_ok = hy41_batched_ok
            ? e->hy41_rt->forward_batched_decode_slots(
                  e, slot_ids, seq_lens, e->d_batch_tok_in, e->h_batch_tok_pin, num_reqs, true)
            : forward_batched_decode_slots(e, slot_ids, seq_lens, e->d_batch_tok_in, num_reqs, true);
        if (!fwd_ok) {
            return BE_ERR_COMM_FAILED;
        }

        const uint32_t H = e->info.hidden_size;
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        const uint32_t v_loc = head.N;

        if (all_greedy) {
            const uint32_t lm_chunk = (e->cert_head_ready || num_reqs <= 16u || e->exact_prefill_parity) ? 16u : 32u;
            for (uint32_t b0 = 0u; b0 < num_reqs; b0 += lm_chunk) {
                const uint32_t wb = std::min<uint32_t>(lm_chunk, num_reqs - b0);
                run_lm_head_argmax(e, e->d_norm + static_cast<size_t>(b0) * H, wb);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                if (cudaMemcpyAsync(&out_tokens_pinned[b0], e->d_argmax,
                                    static_cast<size_t>(wb) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                    return BE_ERR_DISPATCH_FAILED;
                }
            }
            if (out_logprobs_pinned) {
                for (uint32_t b = 0u; b < num_reqs; ++b) out_logprobs_pinned[b] = 0.0f;
            }
        } else {
            const uint32_t lm_chunk = (num_reqs <= 16u || e->exact_prefill_parity) ? 16u : 32u;
            for (uint32_t b0 = 0u; b0 < num_reqs; b0 += lm_chunk) {
                const uint32_t wb = std::min<uint32_t>(lm_chunk, num_reqs - b0);
                run_linear(e, head, e->d_norm + static_cast<size_t>(b0) * H, e->d_logits, wb, false);
                if (e->output_mult != 1.0f || e->final_softcap > 0.0f) {
                    const size_t tot_v = static_cast<size_t>(wb) * v_loc;
                    k_eng_final_logits_post<<<static_cast<unsigned>((tot_v + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        e->d_logits, static_cast<uint32_t>(tot_v), e->output_mult, e->final_softcap);
                }
                bool chunk_has_greedy = false;
                for (uint32_t bi = 0u; bi < wb; ++bi) {
                    if (is_greedy[b0 + bi]) { chunk_has_greedy = true; break; }
                }
                if (chunk_has_greedy) {
                    if (e->lm_head_sharded_b16 && e->roce && e->opts.tp_world_size > 1u) {
                        k_eng_argmax_sharded_b16_u64<<<wb, 256, 0, e->stream>>>(
                            e->d_logits, wb, v_loc, e->opts.tp_rank, e->opts.tp_world_size, e->d_argmax_pairs);
                        if (!check_roce_rc(e, be_roce_argmax_allgather_u64(
                                e->roce, e->d_argmax_pairs, e->d_argmax, wb, e->stream), "batch_lm_argmax")) {
                            return BE_ERR_COMM_FAILED;
                        }
                    } else {
                        k_eng_argmax_rows_f32<<<wb, 256, 0, e->stream>>>(e->d_logits, wb, v_loc, e->d_argmax);
                    }
                    if (cudaMemcpyAsync(&out_tokens_pinned[b0], e->d_argmax,
                                        static_cast<size_t>(wb) * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                        return BE_ERR_DISPATCH_FAILED;
                    }
                }
                for (uint32_t bi = 0u; bi < wb; ++bi) {
                    const uint32_t b = b0 + bi;
                    if (is_greedy[b]) {
                        if (out_logprobs_pinned) out_logprobs_pinned[b] = 0.0f;
                        continue;
                    }
                    const auto& r = reqs[b];
                    const float* row_logits = e->d_logits + static_cast<size_t>(bi) * v_loc;
                    const float* d_src_logits = row_logits;
                    if (e->lm_head_sharded_b16 && e->opts.tp_world_size > 1u) {
                        const uint32_t ctas = std::min<uint32_t>(256u, (e->info.vocab_size + 255u) >> 8u);
                        bloodengine::spark::sampling::samp_launch_pdl(
                            e->stream, dim3(ctas), dim3(256u), true,
                            k_spark_unshuffle_b16_logits,
                            row_logits, e->d_logits_full_tp, e->lm_head.N, e->info.vocab_size,
                            e->opts.tp_rank, e->opts.tp_world_size);
                        if (!e->roce || !check_roce_rc(e, be_roce_allreduce_f32(e->roce, e->d_logits_full_tp, e->info.vocab_size, e->stream), "tp_batch_logits")) {
                            return BE_ERR_COMM_FAILED;
                        }
                        d_src_logits = e->d_logits_full_tp;
                    }
                    const uint64_t step_pos = static_cast<uint64_t>(r.start_pos);
                    const int32_t* d_tok_p = nullptr;
                    const float*   d_lp_p  = nullptr;
                    const be_token_logprob_v2_t* d_top_p = nullptr;
                    if (spark_enqueue_gpu_sample(
                            e, d_src_logits, e->info.vocab_size, eff_samps[b],
                            r.gen_hist, r.gen_hist_len, step_pos,
                            nullptr, /*sync_out=*/false, /*enable_pdl=*/true,
                            &d_tok_p, &d_lp_p, &d_top_p) != cudaSuccess) {
                        return BE_ERR_DISPATCH_FAILED;
                    }
                    if (cudaMemcpyAsync(&out_tokens_pinned[b], d_tok_p,
                                        sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                        return BE_ERR_DISPATCH_FAILED;
                    }
                    if (out_logprobs_pinned) {
                        if (cudaMemcpyAsync(&out_logprobs_pinned[b], d_lp_p,
                                            sizeof(float), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                            return BE_ERR_DISPATCH_FAILED;
                        }
                    }
                    if (eff_samps[b] && eff_samps[b]->want_logprobs != 0u && eff_samps[b]->out_sampled_logprobs_ptr != 0ULL) {
                        float* dst_lp = reinterpret_cast<float*>(static_cast<uintptr_t>(eff_samps[b]->out_sampled_logprobs_ptr));
                        (void)cudaMemcpyAsync(dst_lp, d_lp_p,
                                              sizeof(float), cudaMemcpyDeviceToHost, e->stream);
                    }
                    if (eff_samps[b] && eff_samps[b]->top_logprobs > 0u && eff_samps[b]->out_top_logprobs_ptr != 0ULL) {
                        const uint32_t k = std::min<uint32_t>(eff_samps[b]->top_logprobs, BE_MAX_TOP_LOGPROBS_V2);
                        auto* dst_top = reinterpret_cast<be_token_logprob_v2_t*>(static_cast<uintptr_t>(eff_samps[b]->out_top_logprobs_ptr));
                        (void)cudaMemcpyAsync(dst_top, d_top_p,
                                              static_cast<size_t>(k) * sizeof(be_token_logprob_v2_t),
                                              cudaMemcpyDeviceToHost, e->stream);
                    }
                }
            }
        }

        if (done_cuda_event != nullptr) {
            if (cudaEventRecord(static_cast<cudaEvent_t>(done_cuda_event), e->stream) != cudaSuccess) {
                return BE_ERR_DISPATCH_FAILED;
            }
        } else {
            if (cudaStreamSynchronize(e->stream) != cudaSuccess) return BE_ERR_DISPATCH_FAILED;
        }
        return BE_OK;
    }
#endif

    flat_off = 0u;
    for (uint32_t b = 0u; b < num_reqs; ++b) {
        const auto& r = reqs[b];
        const int32_t* d_slot_toks = e->d_batch_tok_in + flat_off;
        const int32_t* h_slot_toks = r.tokens;
        flat_off += r.token_count;

        be_sampling_desc_v2_t local_samp{};
        const be_sampling_desc_v2_t* eff_samp = r.sampling;
        if (r.use_rng_override != 0u) {
            if (r.sampling) local_samp = *r.sampling;
            else            local_samp.abi_version = BLOODENGINE_ABI_V2;
            local_samp.rng_seed = r.rng_seed_override;
            eff_samp = &local_samp;
        }

        const uint32_t eff_max_m = e->exact_prefill_parity ? std::min<uint32_t>(e->max_m, 16u) : e->max_m;
        uint32_t rem = r.token_count;
        uint32_t off = 0u;
        while (rem > eff_max_m) {
            const uint32_t chunk = eff_max_m;
            if (!forward_causal_internal(e, d_slot_toks + off, chunk, r.start_pos + off, nullptr,
                                         r.slot_idx, false, false, h_slot_toks + off)) {
                return BE_ERR_COMM_FAILED;
            }
            off += chunk;
            rem -= chunk;
        }

        const uint64_t step_pos = static_cast<uint64_t>(r.start_pos + r.token_count - 1u);
        if (bloodengine::spark::sampling::sampling_is_unconstrained_greedy(eff_samp)) {
            if (!forward_causal_internal(e, d_slot_toks + off, rem, r.start_pos + off, nullptr,
                                         r.slot_idx, true, false, h_slot_toks + off)) {
                return BE_ERR_COMM_FAILED;
            }
            if (cudaMemcpyAsync(&out_tokens_pinned[b], e->d_argmax, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                return BE_ERR_DISPATCH_FAILED;
            }
            if (out_logprobs_pinned) out_logprobs_pinned[b] = 0.0f;
        } else {
#if defined(__CUDACC__)
            const bool saved_cert = e->cert_head_ready;
            e->cert_head_ready = false;
            e->need_all_logits = true;
            const bool ran = forward_causal_internal(e, d_slot_toks + off, rem, r.start_pos + off, nullptr,
                                                     r.slot_idx, true, false, h_slot_toks + off);
            e->cert_head_ready = saved_cert;
            e->need_all_logits = false;
            if (!ran || e->roce_fault) return BE_ERR_COMM_FAILED;

            const float* d_src_logits = e->d_logits;
            if (e->lm_head_sharded_b16 && e->opts.tp_world_size > 1u) {
                const uint32_t ctas = std::min<uint32_t>(256u, (e->info.vocab_size + 255u) >> 8u);
                bloodengine::spark::sampling::samp_launch_pdl(
                    e->stream, dim3(ctas), dim3(256u), true,
                    k_spark_unshuffle_b16_logits,
                    e->d_logits, e->d_logits_full_tp, e->lm_head.N, e->info.vocab_size,
                    e->opts.tp_rank, e->opts.tp_world_size);
                if (!e->roce || !check_roce_rc(e, be_roce_allreduce_f32(e->roce, e->d_logits_full_tp, e->info.vocab_size, e->stream), "tp_batch_logits")) {
                    return BE_ERR_COMM_FAILED;
                }
                d_src_logits = e->d_logits_full_tp;
            }
            const int32_t* d_tok_p = nullptr;
            const float*   d_lp_p  = nullptr;
            const be_token_logprob_v2_t* d_top_p = nullptr;
            if (spark_enqueue_gpu_sample(
                    e, d_src_logits, e->info.vocab_size, eff_samp,
                    r.gen_hist, r.gen_hist_len, step_pos,
                    nullptr, /*sync_out=*/false, /*enable_pdl=*/true,
                    &d_tok_p, &d_lp_p, &d_top_p) != cudaSuccess) {
                return BE_ERR_DISPATCH_FAILED;
            }
            if (cudaMemcpyAsync(&out_tokens_pinned[b], d_tok_p,
                                sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                return BE_ERR_DISPATCH_FAILED;
            }
            if (out_logprobs_pinned) {
                if (cudaMemcpyAsync(&out_logprobs_pinned[b], d_lp_p,
                                    sizeof(float), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                    return BE_ERR_DISPATCH_FAILED;
                }
            }
            if (eff_samp && eff_samp->want_logprobs != 0u && eff_samp->out_sampled_logprobs_ptr != 0ULL) {
                float* dst_lp = reinterpret_cast<float*>(static_cast<uintptr_t>(eff_samp->out_sampled_logprobs_ptr));
                (void)cudaMemcpyAsync(dst_lp, d_lp_p,
                                      sizeof(float), cudaMemcpyDeviceToHost, e->stream);
            }
            if (eff_samp && eff_samp->top_logprobs > 0u && eff_samp->out_top_logprobs_ptr != 0ULL) {
                const uint32_t k = std::min<uint32_t>(eff_samp->top_logprobs, BE_MAX_TOP_LOGPROBS_V2);
                auto* dst_top = reinterpret_cast<be_token_logprob_v2_t*>(static_cast<uintptr_t>(eff_samp->out_top_logprobs_ptr));
                (void)cudaMemcpyAsync(dst_top, d_top_p,
                                      static_cast<size_t>(k) * sizeof(be_token_logprob_v2_t),
                                      cudaMemcpyDeviceToHost, e->stream);
            }
#else
            bloodengine::spark::sampling::SparkGpuSampleResult hres{};
            if (!spark_forward_and_sample_slot(
                    e, r.slot_idx, d_slot_toks + off, h_slot_toks + off, rem, r.start_pos + off,
                    false, eff_samp, r.gen_hist, r.gen_hist_len, step_pos, &hres, true)) {
                return BE_ERR_COMM_FAILED;
            }
            out_tokens_pinned[b] = hres.sampled_token_id;
            if (out_logprobs_pinned) out_logprobs_pinned[b] = hres.sampled_logprob;
#endif
        }
    }

#if defined(__CUDACC__)
    if (done_cuda_event != nullptr) {
        if (cudaEventRecord(static_cast<cudaEvent_t>(done_cuda_event), e->stream) != cudaSuccess) {
            return BE_ERR_DISPATCH_FAILED;
        }
    } else {
        if (cudaStreamSynchronize(e->stream) != cudaSuccess) return BE_ERR_DISPATCH_FAILED;
    }
#else
    (void)done_cuda_event;
    cudaStreamSynchronize(e->stream);
#endif
    return BE_OK;
}

extern "C" int32_t be_engine_step_multi_slot_sampled(
    be_engine_t *e,
    const be_spark_batch_sampled_slot_t *slots,
    uint32_t num_slots,
    int32_t *out_tokens)
{
    using namespace bloodengine::spark::certified_sampler;

    const uint32_t max_slots = be_engine_max_batch_slots(e);
    if (!e || e->is_bert || !slots || num_slots == 0u ||
        num_slots > be_engine::kMaxSparkBatchSlots ||
        num_slots > max_slots ||
        !out_tokens) {
        return BE_ERR_INVALID_ARG;
    }
    if (num_slots > 1u && spark_frontier_max_batch_slots(e) <= 1u) {
        return BE_ERR_UNAVAILABLE;
    }

    uint64_t slot_mask[2] = { 0ULL, 0ULL };
    bool is_greedy[be_engine::kMaxSparkBatchSlots]{};
    bool all_greedy = true;

    for (uint32_t b = 0u; b < num_slots; ++b) {
        const auto& s = slots[b];
        if (s.slot_idx >= max_slots ||
            s.slot_idx >= be_engine::kMaxSparkBatchSlots ||
            s.start_pos >= e->opts.max_seq_len ||
            s.token_id < 0 || static_cast<uint32_t>(s.token_id) >= e->info.vocab_size) {
            return BE_ERR_INVALID_ARG;
        }
        const uint64_t bit = 1ULL << (s.slot_idx & 63u);
        if ((slot_mask[s.slot_idx >> 6u] & bit) != 0ULL) {
            return BE_ERR_INVALID_ARG;
        }
        slot_mask[s.slot_idx >> 6u] |= bit;

        if (!std::isfinite(s.temperature) || s.temperature < 0.0f) return BE_ERR_INVALID_ARG;
        const float eff_top_p = (s.temperature <= 0.0f && s.top_p == 0.0f) ? 1.0f : s.top_p;
        if (!std::isfinite(eff_top_p) || eff_top_p <= 0.0f || eff_top_p > 1.0f) return BE_ERR_INVALID_ARG;
        if (!std::isfinite(s.min_p) || s.min_p < 0.0f || s.min_p > 1.0f) return BE_ERR_INVALID_ARG;

        is_greedy[b] = (s.temperature <= 0.0f) || (s.top_k == 1u);
        if (!is_greedy[b]) all_greedy = false;
    }

    e->roce_fault = false;
    if (!check_roce_synced(e, "multi_slot_sampled_entry")) return BE_ERR_COMM_FAILED;

    const bool need_full_tp = e->lm_head_sharded_b16 && (e->opts.tp_world_size > 1u);
    if (!spark_ensure_batch_io_scratch(e, num_slots, need_full_tp)) {
        return BE_ERR_ALLOC_FAILED;
    }

    for (uint32_t b = 0u; b < num_slots; ++b) {
        e->h_batch_tok_pin[b] = slots[b].token_id;
    }
    if (cudaMemcpyAsync(e->d_batch_tok_in, e->h_batch_tok_pin,
                        static_cast<size_t>(num_slots) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, e->stream) != cudaSuccess) {
        return BE_ERR_DISPATCH_FAILED;
    }

#if defined(__CUDACC__)
    const bool hy41_batched_ok = (e->frontier_kind == 2u && e->hy41_rt &&
                                  e->hy41_rt->supports_multi_slot() &&
                                  num_slots <= 16u);
    const bool can_batched_decode = (num_slots <= e->alloc_m_rows) &&
                                    (hy41_batched_ok ||
                                     (batch_decode_covers(e) && (e->opts.kv_mode == BE_KV_FP8_DEFAULT)));
    if (can_batched_decode) {
        uint32_t slot_ids[be_engine::kMaxSparkBatchSlots]{};
        uint32_t seq_lens[be_engine::kMaxSparkBatchSlots]{};
        for (uint32_t b = 0u; b < num_slots; ++b) {
            slot_ids[b] = slots[b].slot_idx;
            seq_lens[b] = slots[b].start_pos;
        }

        const bool fwd_ok = hy41_batched_ok
            ? e->hy41_rt->forward_batched_decode_slots(
                  e, slot_ids, seq_lens, e->d_batch_tok_in, e->h_batch_tok_pin, num_slots, true)
            : forward_batched_decode_slots(e, slot_ids, seq_lens, e->d_batch_tok_in, num_slots, true);
        if (!fwd_ok) {
            return BE_ERR_COMM_FAILED;
        }

        const uint32_t H = e->info.hidden_size;
        const BeMatrix& head = e->tie_embeddings ? e->embed_tokens : e->lm_head;
        const uint32_t v_loc = head.N;

        if (all_greedy) {
            const uint32_t lm_chunk = (e->cert_head_ready || num_slots <= 16u || e->exact_prefill_parity) ? 16u : 32u;
            for (uint32_t b0 = 0u; b0 < num_slots; b0 += lm_chunk) {
                const uint32_t wb = std::min<uint32_t>(lm_chunk, num_slots - b0);
                run_lm_head_argmax(e, e->d_norm + static_cast<size_t>(b0) * H, wb);
                if (e->roce_fault) return BE_ERR_COMM_FAILED;
                if (cudaMemcpyAsync(&e->h_batch_out_pin[b0], e->d_argmax,
                                    static_cast<size_t>(wb) * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                    return BE_ERR_DISPATCH_FAILED;
                }
            }
        } else {
            const uint32_t lm_chunk = (num_slots <= 16u || e->exact_prefill_parity) ? 16u : 32u;
            for (uint32_t b0 = 0u; b0 < num_slots; b0 += lm_chunk) {
                const uint32_t wb = std::min<uint32_t>(lm_chunk, num_slots - b0);
                run_linear(e, head, e->d_norm + static_cast<size_t>(b0) * H, e->d_logits, wb, false);
                if (e->output_mult != 1.0f || e->final_softcap > 0.0f) {
                    const size_t tot_v = static_cast<size_t>(wb) * v_loc;
                    k_eng_final_logits_post<<<static_cast<unsigned>((tot_v + 255ULL) / 256ULL), 256, 0, e->stream>>>(
                        e->d_logits, static_cast<uint32_t>(tot_v), e->output_mult, e->final_softcap);
                }
                bool chunk_has_greedy = false;
                for (uint32_t bi = 0u; bi < wb; ++bi) {
                    if (is_greedy[b0 + bi]) { chunk_has_greedy = true; break; }
                }
                if (chunk_has_greedy) {
                    if (e->lm_head_sharded_b16 && e->roce && e->opts.tp_world_size > 1u) {
                        k_eng_argmax_sharded_b16_u64<<<wb, 256, 0, e->stream>>>(
                            e->d_logits, wb, v_loc, e->opts.tp_rank, e->opts.tp_world_size, e->d_argmax_pairs);
                        if (!check_roce_rc(e, be_roce_argmax_allgather_u64(
                                e->roce, e->d_argmax_pairs, e->d_argmax, wb, e->stream),
                                "batch_sampled_argmax")) {
                            return BE_ERR_COMM_FAILED;
                        }
                    } else {
                        k_eng_argmax_rows_f32<<<wb, 256, 0, e->stream>>>(e->d_logits, wb, v_loc, e->d_argmax);
                    }
                    if (cudaMemcpyAsync(&e->h_batch_out_pin[b0], e->d_argmax,
                                        static_cast<size_t>(wb) * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                        return BE_ERR_DISPATCH_FAILED;
                    }
                }
                for (uint32_t bi = 0u; bi < wb; ++bi) {
                    const uint32_t b = b0 + bi;
                    if (is_greedy[b]) continue;
                    const auto& s = slots[b];
                    const float* row_logits = e->d_logits + static_cast<size_t>(bi) * v_loc;
                    const float* d_src_logits = row_logits;
                    if (e->lm_head_sharded_b16 && e->opts.tp_world_size > 1u) {
                        const uint32_t ctas = std::min<uint32_t>(256u, (e->info.vocab_size + 255u) >> 8u);
                        bloodengine::spark::sampling::samp_launch_pdl(
                            e->stream, dim3(ctas), dim3(256u), true,
                            k_spark_unshuffle_b16_logits,
                            row_logits, e->d_logits_full_tp, e->lm_head.N, e->info.vocab_size,
                            e->opts.tp_rank, e->opts.tp_world_size);
                        if (!e->roce || !check_roce_rc(
                                e, be_roce_allreduce_f32(e->roce, e->d_logits_full_tp, e->info.vocab_size, e->stream),
                                "tp_batch_sampled_logits")) {
                            return BE_ERR_COMM_FAILED;
                        }
                        d_src_logits = e->d_logits_full_tp;
                    }
                    const CertSampleConfig ccfg = make_cert_config(
                        e->info.vocab_size, 0u,
                        s.temperature, s.top_p, s.top_k, s.min_p, 0u,
                        s.seed, s.session_id, static_cast<uint64_t>(s.start_pos), 0u);
                    if (e->cert_sampler.enqueue_sample(
                            d_src_logits, nullptr, ccfg, e->stream, nullptr,
                            /*sync_stream=*/false, /*enable_pdl=*/true) != cudaSuccess) {
                        return BE_ERR_DISPATCH_FAILED;
                    }
                    if (cudaMemcpyAsync(&e->h_batch_out_pin[b], &e->cert_sampler.d_result->sampled_token_id,
                                        sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                        return BE_ERR_DISPATCH_FAILED;
                    }
                }
            }
        }

        if (cudaStreamSynchronize(e->stream) != cudaSuccess) return BE_ERR_DISPATCH_FAILED;
        if (!check_roce_synced(e, "multi_slot_sampled_sync")) return BE_ERR_COMM_FAILED;
        std::memcpy(out_tokens, e->h_batch_out_pin, static_cast<size_t>(num_slots) * sizeof(int32_t));
        return BE_OK;
    }
#endif

    /* General per-slot fallback for non-dense / MoE / hybrid / non-FP8-KV models. */
    for (uint32_t b = 0u; b < num_slots; ++b) {
        const auto& s = slots[b];
        if (is_greedy[b]) {
            if (!forward_causal_internal(e, e->d_batch_tok_in + b, 1u, s.start_pos, nullptr,
                                         s.slot_idx, true, false, &s.token_id)) {
                return BE_ERR_COMM_FAILED;
            }
            if (cudaMemcpyAsync(&e->h_batch_out_pin[b], e->d_argmax, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                return BE_ERR_DISPATCH_FAILED;
            }
        } else {
            const bool saved_cert = e->cert_head_ready;
            e->cert_head_ready = false;
            e->need_all_logits = true;
            const bool ran = forward_causal_internal(e, e->d_batch_tok_in + b, 1u, s.start_pos, nullptr,
                                                     s.slot_idx, true, false, &s.token_id);
            e->cert_head_ready = saved_cert;
            e->need_all_logits = false;
            if (!ran || e->roce_fault) return BE_ERR_COMM_FAILED;

            const CertSampleConfig ccfg = make_cert_config(
                e->info.vocab_size, 0u,
                s.temperature, s.top_p, s.top_k, s.min_p, 0u,
                s.seed, s.session_id, static_cast<uint64_t>(s.start_pos), 0u);
#if defined(__CUDACC__)
            const float* d_src_logits = e->d_logits;
            if (e->lm_head_sharded_b16 && e->opts.tp_world_size > 1u) {
                const uint32_t ctas = std::min<uint32_t>(256u, (e->info.vocab_size + 255u) >> 8u);
                bloodengine::spark::sampling::samp_launch_pdl(
                    e->stream, dim3(ctas), dim3(256u), true,
                    k_spark_unshuffle_b16_logits,
                    e->d_logits, e->d_logits_full_tp, e->lm_head.N, e->info.vocab_size,
                    e->opts.tp_rank, e->opts.tp_world_size);
                if (!e->roce || !check_roce_rc(
                        e, be_roce_allreduce_f32(e->roce, e->d_logits_full_tp, e->info.vocab_size, e->stream),
                        "tp_slot_sampled_logits")) {
                    return BE_ERR_COMM_FAILED;
                }
                d_src_logits = e->d_logits_full_tp;
            }
            if (e->cert_sampler.enqueue_sample(
                    d_src_logits, nullptr, ccfg, e->stream, nullptr,
                    /*sync_stream=*/false, /*enable_pdl=*/true) != cudaSuccess) {
                return BE_ERR_DISPATCH_FAILED;
            }
            if (cudaMemcpyAsync(&e->h_batch_out_pin[b], &e->cert_sampler.d_result->sampled_token_id,
                                sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream) != cudaSuccess) {
                return BE_ERR_DISPATCH_FAILED;
            }
#else
            cudaStreamSynchronize(e->stream);
            CertSampleResult hres{};
            spark_certified_sample_host_ref(e->d_logits, nullptr, ccfg, &hres);
            e->h_batch_out_pin[b] = hres.sampled_token_id;
#endif
        }
    }

    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return BE_ERR_DISPATCH_FAILED;
    if (!check_roce_synced(e, "multi_slot_sampled_fb_sync")) return BE_ERR_COMM_FAILED;
    std::memcpy(out_tokens, e->h_batch_out_pin, static_cast<size_t>(num_slots) * sizeof(int32_t));
    return BE_OK;
}

extern "C" uint32_t be_engine_has_verified_prefix_pool(const be_engine_t *e) {
    if (!e || !e->prefix_model) return 0u;
    return 1u;
}

extern "C" int32_t be_engine_peek_prefix_key_tokens(
    be_engine_t *e, const char *explicit_key_hex, uint32_t *out_saved_tokens)
{
    if (out_saved_tokens) *out_saved_tokens = 0u;
    if (!e || !out_saved_tokens || !explicit_key_hex || explicit_key_hex[0] == '\0') {
        return BE_ERR_INVALID_ARG;
    }
    if (!e->prefix_model) return BE_ERR_UNAVAILABLE;
    const uint64_t exp_k = spark_explicit_or_token_key(e->prefix_model, nullptr, 0u, explicit_key_hex);
    if (e->has_ssd_cache) {
        e->ssd_flusher.drain();
        const uint32_t sidx = be_ssd_find_by_key(&e->ssd_cache, exp_k);
        if (sidx == BE_SSD_NONE) return BE_ERR_IO_FAILED;
        const be_ssd_slot_meta_t& sm = e->ssd_cache.slots[sidx];
        if (!sm.active || sm.model_tag != e->prefix_model || sm.token_count == 0u) return BE_ERR_IO_FAILED;
        *out_saved_tokens = sm.token_count;
        return BE_OK;
    }
    const std::string fpath = spark_fallback_prefix_file_path(e->prefix_model, exp_k);
    SsdKvHeader hdr{};
    if (!read_file_slice_dio(fpath, 0u, &hdr, sizeof(hdr), false)) return BE_ERR_IO_FAILED;
    if ((hdr.magic != 0x42454B33u && hdr.magic != 0x42454B34u) ||
        hdr.model != e->prefix_model || hdr.seq_len == 0u || hdr.seq_len > e->opts.max_seq_len) {
        return BE_ERR_ABI_MISMATCH;
    }
    *out_saved_tokens = hdr.seq_len;
    return BE_OK;
}

extern "C" int32_t be_spark_ring_io_alloc(
    uint32_t max_slots, void **out_start_ev, void **out_done_ev,
    int32_t **out_toks_pin, float **out_lps_pin)
{
    if (!out_start_ev || !out_done_ev || !out_toks_pin || !out_lps_pin || max_slots == 0u) {
        return BE_ERR_INVALID_ARG;
    }
    *out_start_ev = nullptr;
    *out_done_ev  = nullptr;
    *out_toks_pin = nullptr;
    *out_lps_pin  = nullptr;
#if defined(__CUDACC__)
    cudaEvent_t sev = nullptr, dev = nullptr;
    int32_t* tpin = nullptr;
    float* lpin = nullptr;
    if (cudaEventCreate(&sev) != cudaSuccess) return BE_ERR_ALLOC_FAILED;
    if (cudaEventCreate(&dev) != cudaSuccess) {
        cudaEventDestroy(sev);
        return BE_ERR_ALLOC_FAILED;
    }
    if (cudaHostAlloc(&tpin, static_cast<size_t>(max_slots) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&lpin, static_cast<size_t>(max_slots) * sizeof(float),   cudaHostAllocDefault) != cudaSuccess) {
        if (tpin) cudaFreeHost(tpin);
        if (lpin) cudaFreeHost(lpin);
        cudaEventDestroy(dev);
        cudaEventDestroy(sev);
        return BE_ERR_ALLOC_FAILED;
    }
    std::memset(tpin, 0, static_cast<size_t>(max_slots) * sizeof(int32_t));
    std::memset(lpin, 0, static_cast<size_t>(max_slots) * sizeof(float));
    *out_start_ev = static_cast<void*>(sev);
    *out_done_ev  = static_cast<void*>(dev);
    *out_toks_pin = tpin;
    *out_lps_pin  = lpin;
    return BE_OK;
#else
    int32_t* tpin = static_cast<int32_t*>(std::calloc(max_slots, sizeof(int32_t)));
    float*   lpin = static_cast<float*>(std::calloc(max_slots, sizeof(float)));
    if (!tpin || !lpin) {
        std::free(tpin);
        std::free(lpin);
        return BE_ERR_ALLOC_FAILED;
    }
    *out_toks_pin = tpin;
    *out_lps_pin  = lpin;
    return BE_OK;
#endif
}

extern "C" void be_spark_ring_io_free(
    void *start_ev, void *done_ev, int32_t *toks_pin, float *lps_pin)
{
#if defined(__CUDACC__)
    if (done_ev)  { (void)cudaEventSynchronize(static_cast<cudaEvent_t>(done_ev));  cudaEventDestroy(static_cast<cudaEvent_t>(done_ev)); }
    if (start_ev) { cudaEventDestroy(static_cast<cudaEvent_t>(start_ev)); }
    if (toks_pin) cudaFreeHost(toks_pin);
    if (lps_pin)  cudaFreeHost(lps_pin);
#else
    (void)start_ev;
    (void)done_ev;
    std::free(toks_pin);
    std::free(lps_pin);
#endif
}

extern "C" int32_t be_spark_ring_event_sync(void *start_ev, void *done_ev, double *out_elapsed_us) {
#if defined(__CUDACC__)
    if (!done_ev) return BE_OK;
    if (cudaEventSynchronize(static_cast<cudaEvent_t>(done_ev)) != cudaSuccess) {
        return BE_ERR_DISPATCH_FAILED;
    }
    if (out_elapsed_us && start_ev) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(start_ev), static_cast<cudaEvent_t>(done_ev)) == cudaSuccess &&
            std::isfinite(ms) && ms >= 0.0f) {
            *out_elapsed_us = static_cast<double>(ms) * 1000.0;
        }
    }
    return BE_OK;
#else
    (void)start_ev;
    (void)done_ev;
    (void)out_elapsed_us;
    return BE_OK;
#endif
}

extern "C" int32_t be_spark_record_stream_event(be_engine_t *e, void *ev) {
#if defined(__CUDACC__)
    if (!e || !ev) return BE_OK;
    return (cudaEventRecord(static_cast<cudaEvent_t>(ev), e->stream) == cudaSuccess)
        ? BE_OK : BE_ERR_DISPATCH_FAILED;
#else
    (void)e;
    (void)ev;
    return BE_OK;
#endif
}

extern "C" int32_t be_engine_selftest_codecs(void) {
    /* 1. JANGT 1.5b (b2=3, K=128, W=6, O=2) GPU vs FP64 CPU reference */
    const uint32_t K = 128, N = 16, W = 6, O = 2;
    BeJangtParams jp{};
    be_jangt_resolve_rate(K, W, &jp);
    std::vector<uint32_t> h_pk(N * W);
    std::vector<float> h_sc(N), h_su(K), h_x(K), h_y(N, 0.0f);
    std::vector<int32_t> h_oc = { 13, 97 };
    std::vector<uint16_t> h_wo(N * O);
    for (uint32_t i = 0; i < N * W; ++i) h_pk[i] = 0x9E3779B9u * (i + 1u) ^ (i * 7919u);
    for (uint32_t r = 0; r < N; ++r) h_sc[r] = 0.05f + 0.01f * static_cast<float>(r);
    for (uint32_t k = 0; k < K; ++k) { h_su[k] = (k & 1u) ? -1.0f : 1.0f; h_x[k] = sinf(static_cast<float>(k) * 0.17f); }
    for (uint32_t i = 0; i < N * O; ++i) { __half h = __float2half(0.25f * cosf(static_cast<float>(i))); memcpy(&h_wo[i], &h, 2); }

    uint32_t* d_pk = nullptr; float *d_sc = nullptr, *d_su = nullptr, *d_x = nullptr, *d_xr = nullptr, *d_y = nullptr;
    int32_t* d_oc = nullptr; __half* d_wo = nullptr;
    cudaMalloc(&d_pk, N * W * 4); cudaMalloc(&d_sc, N * 4); cudaMalloc(&d_su, K * 4);
    cudaMalloc(&d_oc, O * 4);     cudaMalloc(&d_wo, N * O * 2);
    cudaMalloc(&d_x,  K * 4);     cudaMalloc(&d_xr, K * 4); cudaMalloc(&d_y, N * 4);
    cudaMemcpy(d_pk, h_pk.data(), N * W * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc, h_sc.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_su, h_su.data(), K * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_oc, h_oc.data(), O * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wo, h_wo.data(), N * O * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x,  h_x.data(),  K * 4, cudaMemcpyHostToDevice);

    k_eng_jangt_rot128<<<dim3(K / 128u, 1u), 32>>>(d_x, d_su, nullptr, d_oc, d_xr, 1u, K, O);
    k_eng_gemv_jangt<<<dim3((N + 3u) / 4u, 1u), 128>>>(d_pk, d_sc, d_oc, d_wo, d_x, d_xr, d_y, 1u, N, K, W, O, jp);
    cudaDeviceSynchronize();
    cudaMemcpy(h_y.data(), d_y, N * 4, cudaMemcpyDeviceToHost);

    double xr_cpu[128];
    for (uint32_t k = 0; k < K; ++k) xr_cpu[k] = (k == 13u || k == 97u) ? 0.0 : (static_cast<double>(h_x[k]) * static_cast<double>(h_su[k]));
    for (uint32_t st = 1; st < 128; st <<= 1) {
        for (uint32_t i = 0; i < 128; i += (st << 1)) for (uint32_t j = 0; j < st; ++j) {
            double a = xr_cpu[i + j], b = xr_cpu[i + j + st];
            xr_cpu[i + j] = a + b; xr_cpu[i + j + st] = a - b;
        }
    }
    for (uint32_t k = 0; k < 128; ++k) xr_cpu[k] *= (1.0 / sqrt(128.0));
    auto f16_host = [](uint16_t u) -> float { __half h; memcpy(&h, &u, 2); return __half2float(h); };
    double max_jt_err = 0.0;
    for (uint32_t r = 0; r < N; ++r) {
        const uint32_t* wr = h_pk.data() + r * W;
        double acc = 0.0;
        for (uint32_t t = 0; t < (K >> 1); ++t) {
            uint32_t off = t * jp.b2 - ((jp.b2 & 1u) * (t & 1u));
            uint32_t wi = off >> 5u, sh = off & 31u;
            uint32_t st = wr[wi] >> sh; if (sh > 20u) st |= wr[wi + 1u] << (32u - sh);
            uint32_t pr = (((st & 0xFFFu) * jp.mul) & 0x8FFF8FFFu) | 0x30003000u;
            float a0 = (f16_host(static_cast<uint16_t>(pr & 0xFFFFu)) - jp.mu0) * jp.inv_sd0;
            float a1 = (f16_host(static_cast<uint16_t>(pr >> 16u)) - jp.mu1) * jp.inv_sd1;
            acc += static_cast<double>(a0) * xr_cpu[2 * t] + static_cast<double>(a1) * xr_cpu[2 * t + 1];
        }
        double ref = acc * static_cast<double>(h_sc[r])
                   + static_cast<double>(h_x[13]) * static_cast<double>(f16_host(h_wo[r * 2 + 0]))
                   + static_cast<double>(h_x[97]) * static_cast<double>(f16_host(h_wo[r * 2 + 1]));
        max_jt_err = std::max(max_jt_err, fabs(static_cast<double>(h_y[r]) - ref));
    }
    cudaFree(d_pk); cudaFree(d_sc); cudaFree(d_su); cudaFree(d_oc); cudaFree(d_wo);
    cudaFree(d_x);  cudaFree(d_xr); cudaFree(d_y);

    /* 2. Parallel Chunked GDN (WY-16, M=40) vs Sequential Recurrent GDN */
    const uint32_t M_g = 40, hk_g = 2, hv_g = 4, dk_g = 128, dv_g = 128;
    const uint32_t cdim_g = 2 * hk_g * dk_g + hv_g * dv_g;
    std::vector<float> hqkv(M_g * cdim_g), hz(M_g * hv_g * dv_g), ha(M_g * hv_g), hb(M_g * hv_g);
    std::vector<float> hal(hv_g, -1.5f), hdt(hv_g, 0.1f), hnw(dv_g, 1.0f);
    for (size_t i = 0; i < hqkv.size(); ++i) hqkv[i] = 0.2f * sinf(static_cast<float>(i) * 0.07f);
    for (size_t i = 0; i < hz.size(); ++i) hz[i] = 0.3f * cosf(static_cast<float>(i) * 0.11f);
    for (size_t i = 0; i < ha.size(); ++i) { ha[i] = -0.5f + 0.1f * sinf(static_cast<float>(i)); hb[i] = -1.0f + 0.2f * cosf(static_cast<float>(i)); }

    float *dqkv = nullptr, *dz = nullptr, *da = nullptr, *db = nullptr, *dal = nullptr, *ddt = nullptr, *dnw = nullptr;
    float *ds1 = nullptr, *ds2 = nullptr, *do1 = nullptr, *do2 = nullptr;
    cudaMalloc(&dqkv, hqkv.size() * 4); cudaMalloc(&dz, hz.size() * 4);
    cudaMalloc(&da, ha.size() * 4);     cudaMalloc(&db, hb.size() * 4);
    cudaMalloc(&dal, hv_g * 4); cudaMalloc(&ddt, hv_g * 4); cudaMalloc(&dnw, dv_g * 4);
    cudaMalloc(&ds1, hv_g * dk_g * dv_g * 4); cudaMalloc(&ds2, hv_g * dk_g * dv_g * 4);
    cudaMalloc(&do1, hz.size() * 4);          cudaMalloc(&do2, hz.size() * 4);
    cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dz, hz.data(), hz.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(da, ha.data(), ha.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dal, hal.data(), hv_g * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), hv_g * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dnw, hnw.data(), dv_g * 4, cudaMemcpyHostToDevice);
    cudaMemset(ds1, 0, hv_g * dk_g * dv_g * 4);
    cudaMemset(ds2, 0, hv_g * dk_g * dv_g * 4);

    size_t smem = static_cast<size_t>(dk_g) * dv_g * 4;
    if (smem > 49152) cudaFuncSetAttribute(k_eng_gdn_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    k_eng_gdn_rows<<<hv_g, dv_g, smem>>>(dqkv, da, db, dz, dal, ddt, dnw, ds1, do1, M_g, hk_g, hv_g, dk_g, dv_g, 1e-6f);
    k_eng_gdn_chunked_wy16<<<hv_g, dv_g>>>(dqkv, dz, da, db, dal, ddt, dnw, ds2, do2, M_g, hk_g, hv_g, dk_g, dv_g, 1e-6f, 0u);

    /* Ensure KDA and 3D MoE JANGT/JANGH are instantiated for ptxas 0-spill verification */
    if (M_g == 999999u) {
        k_eng_kda_rows<<<1, 128>>>(dqkv, dqkv, dqkv, dqkv, da, dz, dal, ddt, dnw, ds1, do1, 1u, 1u, 128u, 1e-6f, -5.0f, 1u);
        k_eng_moe_jangt_rot128<<<1, 32>>>(dqkv, dal, nullptr, nullptr, do1, 1u, 128u, 0u);
        k_eng_moe_gu_jangt<<<1, 128>>>(nullptr, dal, nullptr, nullptr, nullptr, dal, nullptr, nullptr, nullptr, dqkv, dqkv, dqkv, do1, 1u, 128u, 128u, 6u, 0u, 0u, jp);
        k_eng_moe_dn_jangh<<<1, 128>>>(nullptr, nullptr, nullptr, dal, dqkv, do1, 1u, 128u, 128u, 2u, 8u);
    }
    cudaDeviceSynchronize();
    std::vector<float> ho1(hz.size()), ho2(hz.size()), hs1(hv_g * dk_g * dv_g), hs2(hv_g * dk_g * dv_g);
    cudaMemcpy(ho1.data(), do1, ho1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ho2.data(), do2, ho2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hs1.data(), ds1, hs1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hs2.data(), ds2, hs2.size() * 4, cudaMemcpyDeviceToHost);
    double max_wy_err = 0.0, max_st_err = 0.0;
    for (size_t i = 0; i < ho1.size(); ++i) max_wy_err = std::max(max_wy_err, fabs(static_cast<double>(ho1[i]) - static_cast<double>(ho2[i])));
    for (size_t i = 0; i < hs1.size(); ++i) max_st_err = std::max(max_st_err, fabs(static_cast<double>(hs1[i]) - static_cast<double>(hs2[i])));
    cudaFree(dqkv); cudaFree(dz); cudaFree(da); cudaFree(db); cudaFree(dal); cudaFree(ddt); cudaFree(dnw);
    cudaFree(ds1); cudaFree(ds2); cudaFree(do1); cudaFree(do2);

    printf("CUDA_SELFTEST_CODECS jangt_1.5b_err=%.3e gdn_wy16_out_err=%.3e gdn_wy16_state_err=%.3e\n",
           max_jt_err, max_wy_err, max_st_err);
    return (max_jt_err < 1e-5 && max_wy_err < 1e-4 && max_st_err < 1e-4) ? BE_OK : BE_ERR_INTERNAL;
}

extern "C" int32_t be_engine_engram_bench(const char *path, uint32_t test_vram) {
    BeEngramStore s_ssd;
    int r0 = s_ssd.init(path, BE_ENGRAM_MODE_SSD);
    if (r0 != 0) { fprintf(stderr, "Engram SSD init failed rc=%d\n", r0); return BE_ERR_INTERNAL; }
    const uint32_t M_pf = 128;
    std::vector<int32_t> qids(M_pf);
    for (uint32_t i = 0; i < M_pf; ++i) qids[i] = 100 + static_cast<int32_t>((i % 11u) * 17u);
    std::vector<uint16_t> out_ssd_pf(M_pf * BE_ENGRAM_TOK_DIM, 0);
    std::vector<uint16_t> out_ssd_d1(BE_ENGRAM_TOK_DIM, 0);

    const double pc0 = be_engram_linux_cached_mb();
    auto ts0 = std::chrono::steady_clock::now();
    for (const auto& sh : s_ssd.shards) {
        if (s_ssd.gather_bf16(sh.layer_id, qids.data(), M_pf, 1, 2, out_ssd_pf.data()) != 0) return BE_ERR_INTERNAL;
    }
    double pf_ssd_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();

    auto td0 = std::chrono::steady_clock::now();
    if (s_ssd.gather_bf16(s_ssd.shards[0].layer_id, qids.data(), 1u, 1, 2, out_ssd_d1.data()) != 0) return BE_ERR_INTERNAL;
    double dec_ssd_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - td0).count();
    const double pc1 = be_engram_linux_cached_mb();
    const double pc_delta = (pc1 > pc0) ? (pc1 - pc0) : 0.0;

    printf("CUDA_ENGRAM_SSD shards=%u disk=%.3fGiB direct_io=%u res_vram=0.000GiB pf128_all_shards=%.2fms dec1_1shard=%.1fus reads=%llu dedup=%llu page_cache_delta=%.2fMB\n",
           s_ssd.stats.num_shards,
           static_cast<double>(s_ssd.stats.total_disk_bytes) / (1024.0 * 1024.0 * 1024.0),
           s_ssd.shards[0].direct_io ? 1u : 0u,
           pf_ssd_ms, dec_ssd_us,
           static_cast<unsigned long long>(s_ssd.stats.ssd_reads_issued),
           static_cast<unsigned long long>(s_ssd.stats.dedup_page_hits),
           pc_delta);

    if (test_vram) {
        /* Stream shard 0 directly into GPU VRAM via O_DIRECT (0 page-cache bloat!) and run k_eng_engram_vram_gather! */
        const auto& sh0 = s_ssd.shards[0];
        uint16_t* d_tab = nullptr;
        const double vpc0 = be_engram_linux_cached_mb();
        auto tv_ld0 = std::chrono::steady_clock::now();
        if (cudaMalloc(&d_tab, sh0.file_bytes) != cudaSuccess || !d_tab) {
            fprintf(stderr, "cudaMalloc %.3f GiB failed for --engram-vram\n", static_cast<double>(sh0.file_bytes) / (1024.0*1024.0*1024.0));
            return BE_ERR_INTERNAL;
        }
        const size_t chunk = 32u * 1024u * 1024u;
        void* h_stage = nullptr;
        if (posix_memalign(&h_stage, 4096, chunk) != 0) { cudaFree(d_tab); return BE_ERR_INTERNAL; }
        uint64_t off = 0;
        while (off < sh0.file_bytes) {
            uint64_t rem = sh0.file_bytes - off;
            size_t want_io = static_cast<size_t>(rem < chunk ? ((rem + 4095ULL) & ~4095ULL) : chunk);
            size_t copy_b  = static_cast<size_t>(rem < chunk ? rem : chunk);
            ssize_t got = ::pread(sh0.fd, h_stage, want_io, static_cast<off_t>(off));
            if (got <= 0) { free(h_stage); cudaFree(d_tab); return BE_ERR_INTERNAL; }
            cudaMemcpy(reinterpret_cast<uint8_t*>(d_tab) + off, h_stage, copy_b, cudaMemcpyHostToDevice);
            off += copy_b;
        }
        free(h_stage);
        double preload_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv_ld0).count();
        const double vpc1 = be_engram_linux_cached_mb();
        const double vpc_delta = (vpc1 > vpc0) ? (vpc1 - vpc0) : 0.0;

        std::vector<uint64_t> h_rows(M_pf * BE_ENGRAM_NUM_HEADS);
        for (uint32_t m = 0; m < M_pf; ++m) {
            int32_t p2 = (m >= 2u) ? qids[m - 2u] : ((m == 1u) ? 2 : 1);
            int32_t p1 = (m >= 1u) ? qids[m - 1u] : 2;
            for (uint32_t h = 0; h < BE_ENGRAM_NUM_HEADS; ++h) {
                h_rows[m * BE_ENGRAM_NUM_HEADS + h] = be_engram_head_row(p2, p1, qids[m], h, sh0.total_rows);
            }
        }
        uint64_t* d_rows = nullptr;
        uint16_t* d_out  = nullptr;
        cudaMalloc(&d_rows, h_rows.size() * 8);
        cudaMalloc(&d_out,  M_pf * BE_ENGRAM_TOK_DIM * 2);
        cudaMemcpy(d_rows, h_rows.data(), h_rows.size() * 8, cudaMemcpyHostToDevice);
        /* Warmup */
        k_eng_engram_vram_gather<<<M_pf * BE_ENGRAM_NUM_HEADS, 96>>>(d_tab, d_rows, d_out, M_pf * BE_ENGRAM_NUM_HEADS);
        cudaDeviceSynchronize();

        auto tv_pf0 = std::chrono::steady_clock::now();
        k_eng_engram_vram_gather<<<M_pf * BE_ENGRAM_NUM_HEADS, 96>>>(d_tab, d_rows, d_out, M_pf * BE_ENGRAM_NUM_HEADS);
        cudaDeviceSynchronize();
        double pf_vram_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tv_pf0).count();

        auto tv_d0 = std::chrono::steady_clock::now();
        k_eng_engram_vram_gather<<<BE_ENGRAM_NUM_HEADS, 96>>>(d_tab, d_rows, d_out, BE_ENGRAM_NUM_HEADS);
        cudaDeviceSynchronize();
        double dec_vram_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tv_d0).count();

        std::vector<uint16_t> out_vram_d1(BE_ENGRAM_TOK_DIM, 0);
        cudaMemcpy(out_vram_d1.data(), d_out, BE_ENGRAM_TOK_DIM * 2, cudaMemcpyDeviceToHost);
        size_t diffs = 0;
        for (size_t i = 0; i < BE_ENGRAM_TOK_DIM; ++i) if (out_vram_d1[i] != out_ssd_d1[i]) ++diffs;

        printf("CUDA_ENGRAM_VRAM res_vram=%.3fGiB preload=%.1fms (%.2fGiB/s) pf128=%.1fus dec1=%.2fus speedup_dec=%.1fx page_cache_delta=%.2fMB bit_exact_diffs=%zu\n",
               static_cast<double>(sh0.file_bytes) / (1024.0 * 1024.0 * 1024.0),
               preload_ms,
               (static_cast<double>(sh0.file_bytes) / (1024.0 * 1024.0 * 1024.0)) / (preload_ms / 1000.0),
               pf_vram_us, dec_vram_us,
               (dec_vram_us > 0.0 ? dec_ssd_us / dec_vram_us : 0.0),
               vpc_delta, diffs);

        cudaFree(d_rows); cudaFree(d_out); cudaFree(d_tab);
        if (diffs != 0) return BE_ERR_INTERNAL;
    }
    return BE_OK;
}

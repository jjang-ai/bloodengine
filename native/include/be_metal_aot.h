/*
 * be_metal_aot.h — AOT Dual-Target .metallib Loader & Content-Addressed MTLBinaryArchive PSO Cache
 *                  for Apple Silicon Metal Backends (Apple7-Apple9 Metal 3.2 & Apple10 M5 Metal 4.0 NAX).
 *
 * Architecture:
 *   1. FIPS 180-4 SHA-256 fingerprinting (CommonCrypto) over:
 *        (MSL source bytes || metal_lang_version || device.name || macOS build version || fastMathEnabled || arch_tag)
 *      with deterministic cache directory resolution:
 *        $BLOODENGINE_METALLIB_DIR -> ~/.cache/bloodengine/metallib/ -> /tmp/bloodengine_metallib/
 *   2. 3-Tier Instant Library Load Order (be_metal_load_library_fast):
 *        Tier 1: Prebuilt AOT .metallib next to executable or in $BLOODENGINE_AOT_DIR
 *                ({name}_{base|nax}.metallib or combined be_metal_{base|nax}.metallib)
 *                whose companion .sha256 manifest matches the exact current MSL source SHA-256 (0 JIT compile).
 *        Tier 2: Content-addressed cached .metallib in cache dir (<name>_<arch>_<sha256_16>.metallib)
 *                populated on first run (0 runtime MSL parser cost on run #2+).
 *        Tier 3: Runtime newLibraryWithSource:options:error: fallback (respecting Metal 3.2 vs 4.0
 *                and MTLMathModeFast / fastMathEnabled), plus optional asynchronous background AOT
 *                .metallib compilation via posix_spawn(xcrun metal + metallib) so the next startup is instant.
 *   3. Persistent MTLBinaryArchive PSO Cache (BeMetalPsoCache):
 *        Wraps MTLBinaryArchiveDescriptor + newBinaryArchiveWithDescriptor: +
 *        addComputePipelineFunctionsWithDescriptor: + atomic temp-file/rename serializeToURL:.
 *        Caches compiled id<MTLComputePipelineState> by (function_name, function_constants_hash)
 *        in-memory and on-disk, isolating apple10_nax vs apple_m3 keys under BE_EMULATE_NO_NAX=1.
 *   4. Microsecond Startup Latency Telemetry (BeMetalAotStats):
 *        Tracks aot_hits, archive_hits, jit_fallbacks, library_load_us, and pso_build_us.
 *
 * Environment Controls:
 *   BLOODENGINE_AOT_DIR      — Directory containing prebuilt AOT .metallib + .sha256 manifests.
 *   BE_METAL_AOT_DIR         — Alias for BLOODENGINE_AOT_DIR.
 *   BLOODENGINE_METALLIB_DIR — Override directory for content-addressed .metallib & .binarchive caches.
 *   BE_EMULATE_NO_NAX=1      — Disables Apple10 M5 NAX path and isolates cache keys under apple_m3.
 *   BE_METAL_FORCE_JIT=1     — Bypasses AOT .metallib and MTLBinaryArchive caches (forces runtime JIT).
 *   BE_METAL_NO_BG_AOT=1     — Disables background AOT .metallib write after Tier 3 JIT fallback.
 *   BE_METAL_AOT_VERBOSE=1   — Prints diagnostic cache hit/miss and background compile logs to stderr.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#pragma once

#if !defined(__cplusplus)
#error "be_metal_aot.h requires C++17 or Objective-C++17 (-std=c++17)"
#endif

#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

extern char **environ;

/* =========================================================================
 * Constants & Environment Helpers
 * ========================================================================= */

static constexpr uint32_t BE_METAL_LANG_3_2 = 0x00030002u;
static constexpr uint32_t BE_METAL_LANG_4_0 = 0x00040000u;

static inline bool be_metal_env_truthy(const char *var_name) {
    const char *v = std::getenv(var_name);
    if (!v || !v[0]) return false;
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
        std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "no") == 0 ||
        std::strcmp(v, "NO") == 0) {
        return false;
    }
    return true;
}

static inline bool be_metal_emulate_no_nax() {
    return be_metal_env_truthy("BE_EMULATE_NO_NAX");
}

static inline bool be_metal_force_jit() {
    return be_metal_env_truthy("BE_METAL_FORCE_JIT");
}

static inline bool be_metal_bg_aot_disabled() {
    return be_metal_env_truthy("BE_METAL_NO_BG_AOT");
}

static inline bool be_metal_aot_verbose() {
    return be_metal_env_truthy("BE_METAL_AOT_VERBOSE");
}

static inline uint64_t be_metal_now_us() {
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

/* =========================================================================
 * FIPS 180-4 SHA-256 & Source/GPU/OS Fingerprinting
 * ========================================================================= */

static inline void be_metal_sha256_update_large(CC_SHA256_CTX *ctx, const void *data, size_t len) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    constexpr size_t kMaxChunk = 1u << 30; /* 1 GiB per CC_LONG call */
    while (len > 0) {
        const size_t chunk = (len > kMaxChunk) ? kMaxChunk : len;
        CC_SHA256_Update(ctx, p, static_cast<CC_LONG>(chunk));
        p += chunk;
        len -= chunk;
    }
}

static inline void be_metal_sha256_bytes(const void *data, size_t len, uint8_t out_digest[CC_SHA256_DIGEST_LENGTH]) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    if (data && len > 0) {
        be_metal_sha256_update_large(&ctx, data, len);
    }
    CC_SHA256_Final(out_digest, &ctx);
}

static inline std::string be_metal_bytes_to_hex(const uint8_t *bytes, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[i * 2]     = kHex[(bytes[i] >> 4) & 0x0Fu];
        out[i * 2 + 1] = kHex[bytes[i] & 0x0Fu];
    }
    return out;
}

static inline std::string be_metal_sha256_hex(const void *data, size_t len) {
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    be_metal_sha256_bytes(data, len, digest);
    return be_metal_bytes_to_hex(digest, CC_SHA256_DIGEST_LENGTH);
}

static inline std::string be_metal_sha256_hex(const char *str) {
    if (!str) return be_metal_sha256_hex("", 0);
    return be_metal_sha256_hex(str, std::strlen(str));
}

static inline std::string be_metal_sha256_hex(const std::string &str) {
    return be_metal_sha256_hex(str.data(), str.size());
}

static inline std::string be_metal_macos_build_version() {
    static const std::string kBuild = []() -> std::string {
        char buf[128] = {0};
        size_t sz = sizeof(buf) - 1;
        if (sysctlbyname("kern.osversion", buf, &sz, nullptr, 0) == 0 && buf[0] != '\0') {
            return std::string(buf);
        }
        char prod[128] = {0};
        size_t psz = sizeof(prod) - 1;
        if (sysctlbyname("kern.osproductversion", prod, &psz, nullptr, 0) == 0 && prod[0] != '\0') {
            return std::string(prod);
        }
        return std::string("unknown");
    }();
    return kBuild;
}

static inline void be_metal_sha256_feed_field(CC_SHA256_CTX *ctx, const void *data, size_t len) {
    uint64_t le_len = static_cast<uint64_t>(len);
    uint8_t len_bytes[8];
    for (int i = 0; i < 8; ++i) {
        len_bytes[i] = static_cast<uint8_t>((le_len >> (i * 8)) & 0xFFu);
    }
    CC_SHA256_Update(ctx, len_bytes, 8);
    if (data && len > 0) {
        be_metal_sha256_update_large(ctx, data, len);
    }
}

/*
 * Computes the content-addressed SHA-256 fingerprint over:
 *   (MSL source bytes || metal_lang_version || device.name || macOS build version || fastMathEnabled [|| arch_tag] [|| extra_salt])
 */
static inline std::string be_metal_aot_fingerprint(
    const char *msl_source,
    size_t msl_len,
    uint32_t metal_lang_version,
    const char *device_name,
    const char *os_build_version,
    bool fast_math_enabled,
    const char *arch_tag = nullptr,
    const char *extra_salt = nullptr) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);

    static constexpr char kDomain[] = "BE_METAL_AOT_FP_V1";
    CC_SHA256_Update(&ctx, kDomain, static_cast<CC_LONG>(sizeof(kDomain) - 1));

    be_metal_sha256_feed_field(&ctx, msl_source ? msl_source : "", msl_source ? msl_len : 0);

    uint8_t ver_le[4] = {
        static_cast<uint8_t>(metal_lang_version & 0xFFu),
        static_cast<uint8_t>((metal_lang_version >> 8) & 0xFFu),
        static_cast<uint8_t>((metal_lang_version >> 16) & 0xFFu),
        static_cast<uint8_t>((metal_lang_version >> 24) & 0xFFu),
    };
    CC_SHA256_Update(&ctx, ver_le, 4);

    const char *dev = device_name ? device_name : "unknown_gpu";
    be_metal_sha256_feed_field(&ctx, dev, std::strlen(dev));

    const char *osb = os_build_version ? os_build_version : "unknown_os";
    be_metal_sha256_feed_field(&ctx, osb, std::strlen(osb));

    const uint8_t fm = fast_math_enabled ? 1u : 0u;
    CC_SHA256_Update(&ctx, &fm, 1);

    const char *arch = arch_tag ? arch_tag : "";
    be_metal_sha256_feed_field(&ctx, arch, std::strlen(arch));

    if (extra_salt && extra_salt[0]) {
        be_metal_sha256_feed_field(&ctx, extra_salt, std::strlen(extra_salt));
    }

    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    return be_metal_bytes_to_hex(digest, CC_SHA256_DIGEST_LENGTH);
}

/* =========================================================================
 * Filesystem, Path, & Manifest Helpers
 * ========================================================================= */

static inline std::string be_metal_sanitize_name(const char *name) {
    if (!name || !name[0]) return std::string("shader");
    std::string out;
    out.reserve(std::strlen(name));
    for (const unsigned char *p = reinterpret_cast<const unsigned char *>(name); *p; ++p) {
        if (std::isalnum(*p) || *p == '_' || *p == '-') {
            out.push_back(static_cast<char>(*p));
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? std::string("shader") : out;
}

static inline bool be_metal_file_exists(const std::string &path) {
    struct stat st;
    return (::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode));
}

static inline bool be_metal_dir_exists(const std::string &path) {
    struct stat st;
    return (::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
}

static inline bool be_metal_mkdir_p(const std::string &dir) {
    if (dir.empty()) return false;
    if (be_metal_dir_exists(dir)) return true;

    std::string cur;
    cur.reserve(dir.size());
    size_t i = 0;
    if (dir[0] == '/') {
        cur.push_back('/');
        i = 1;
    }
    while (i < dir.size()) {
        size_t slash = dir.find('/', i);
        std::string part = (slash == std::string::npos) ? dir.substr(i) : dir.substr(i, slash - i);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur += part;
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
        if (slash == std::string::npos) break;
        i = slash + 1;
    }
    return be_metal_dir_exists(dir);
}

/*
 * Cache directory resolution order:
 *   1. explicit override_dir (if provided and writable)
 *   2. $BLOODENGINE_METALLIB_DIR
 *   3. ~/.cache/bloodengine/metallib/
 *   4. fallback /tmp/bloodengine_metallib/
 */
static inline std::string be_metal_resolve_cache_dir(const char *override_dir = nullptr) {
    if (override_dir && override_dir[0]) {
        std::string d(override_dir);
        if (be_metal_mkdir_p(d)) return d;
    }
    if (const char *env_dir = std::getenv("BLOODENGINE_METALLIB_DIR"); env_dir && env_dir[0]) {
        std::string d(env_dir);
        if (be_metal_mkdir_p(d)) return d;
    }
    if (const char *home = std::getenv("HOME"); home && home[0]) {
        std::string d = std::string(home) + "/.cache/bloodengine/metallib";
        if (be_metal_mkdir_p(d)) return d;
    }
    std::string fallback("/tmp/bloodengine_metallib");
    (void)be_metal_mkdir_p(fallback);
    return fallback;
}

static inline std::string be_metal_executable_dir() {
    uint32_t sz = 0;
    (void)_NSGetExecutablePath(nullptr, &sz);
    if (sz == 0) return std::string();
    std::vector<char> raw(sz + 1, '\0');
    if (_NSGetExecutablePath(raw.data(), &sz) != 0) return std::string();

    char resolved[PATH_MAX];
    const char *p = ::realpath(raw.data(), resolved) ? resolved : raw.data();
    std::string s(p);
    size_t slash = s.find_last_of('/');
    return (slash == std::string::npos) ? std::string() : s.substr(0, slash);
}

static inline std::vector<std::string> be_metal_resolve_aot_dirs(const char *override_aot_dir = nullptr) {
    std::vector<std::string> dirs;
    auto push_unique = [&](const std::string &d) {
        if (d.empty()) return;
        for (const auto &existing : dirs) {
            if (existing == d) return;
        }
        dirs.push_back(d);
    };

    if (override_aot_dir && override_aot_dir[0]) {
        push_unique(std::string(override_aot_dir));
    }
    if (const char *env_aot = std::getenv("BLOODENGINE_AOT_DIR"); env_aot && env_aot[0]) {
        push_unique(std::string(env_aot));
    }
    if (const char *env_aot_alias = std::getenv("BE_METAL_AOT_DIR"); env_aot_alias && env_aot_alias[0]) {
        push_unique(std::string(env_aot_alias));
    }
    const std::string exe_dir = be_metal_executable_dir();
    if (!exe_dir.empty()) {
        push_unique(exe_dir);
        push_unique(exe_dir + "/metallib");
        push_unique(exe_dir + "/../metallib");
        push_unique(exe_dir + "/../share/bloodengine/metallib");
    }
    Dl_info dli;
    if (::dladdr(reinterpret_cast<const void *>(&be_metal_resolve_aot_dirs), &dli) != 0 &&
        dli.dli_fname && dli.dli_fname[0]) {
        char resolved[PATH_MAX];
        const char *p = ::realpath(dli.dli_fname, resolved) ? resolved : dli.dli_fname;
        std::string s(p);
        size_t slash = s.find_last_of('/');
        if (slash != std::string::npos) {
            const std::string dylib_dir = s.substr(0, slash);
            if (!dylib_dir.empty()) {
                push_unique(dylib_dir);
                push_unique(dylib_dir + "/metallib");
            }
        }
    }
    if (const char *be_home = std::getenv("BLOODENGINE_HOME"); be_home && be_home[0]) {
        push_unique(std::string(be_home) + "/metallib");
    }
    if (const char *home = std::getenv("HOME"); home && home[0]) {
        push_unique(std::string(home) + "/.bloodengine/metallib");
    }
    return dirs;
}

static inline std::string be_metal_ascii_lower(std::string s) {
    for (char &c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

static inline bool be_metal_is_hex64(const std::string &s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

/*
 * Verifies a companion .sha256 file or combined manifest against expected_source_sha256.
 * Supported line formats:
 *   # fast_math=1|0
 *   <64-hex-sha256>
 *   <64-hex-sha256>  <unit_name> [<symbol> <tier> <source_file>]
 */
static inline bool be_metal_verify_sha256_manifest(
    const std::string &manifest_path,
    const std::string &unit_name,
    const std::string &expected_source_sha256,
    bool want_fast_math,
    bool is_combined_bundle) {
    std::ifstream ifs(manifest_path);
    if (!ifs.is_open()) return false;

    const std::string want_hex = be_metal_ascii_lower(expected_source_sha256);
    if (!be_metal_is_hex64(want_hex)) return false;

    int manifest_fast_math = -1; /* -1 = unspecified (assumed 1 / default fast math) */
    bool digest_matched = false;

    std::string line;
    while (std::getline(ifs, line)) {
        /* Trim leading whitespace */
        size_t start = line.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) continue;
        if (line[start] == '#') {
            if (line.find("fast_math=0") != std::string::npos) manifest_fast_math = 0;
            else if (line.find("fast_math=1") != std::string::npos) manifest_fast_math = 1;
            continue;
        }

        std::istringstream iss(line.substr(start));
        std::string tok_hash;
        std::string tok_name;
        if (!(iss >> tok_hash)) continue;
        tok_hash = be_metal_ascii_lower(tok_hash);
        if (!be_metal_is_hex64(tok_hash)) continue;

        if (tok_hash == want_hex) {
            if (!is_combined_bundle) {
                digest_matched = true;
            } else {
                if (iss >> tok_name) {
                    if (tok_name == unit_name || unit_name.empty()) {
                        digest_matched = true;
                    } else {
                        /* Exact 256-bit source digest match guarantees identical compiled MSL */
                        digest_matched = true;
                    }
                } else {
                    digest_matched = true;
                }
            }
        }
    }

    if (!digest_matched) return false;
    if (manifest_fast_math == 0 && want_fast_math) return false;
    if (manifest_fast_math == 1 && !want_fast_math) return false;
    if (manifest_fast_math == -1 && !want_fast_math) return false;
    return true;
}

static inline bool be_metal_read_text_file(const std::string &path, std::string &out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    out = oss.str();
    return true;
}

static inline bool be_metal_write_file_atomic(const std::string &final_path, const void *data, size_t len) {
    static std::atomic<uint64_t> g_seq{1};
    const uint64_t seq = g_seq.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_path = final_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;

    const uint8_t *p = static_cast<const uint8_t *>(data);
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = ::write(fd, p, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            return false;
        }
        p += static_cast<size_t>(n);
        rem -= static_cast<size_t>(n);
    }
    if (::close(fd) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

/* =========================================================================
 * Telemetry & Options Types
 * ========================================================================= */

enum class BeMetalLoadTier : uint8_t {
    None           = 0,
    PrebuiltAot    = 1,
    CachedMetallib = 2,
    RuntimeJit     = 3,
};

static inline const char *be_metal_load_tier_name(BeMetalLoadTier tier) {
    switch (tier) {
        case BeMetalLoadTier::PrebuiltAot:    return "prebuilt_aot";
        case BeMetalLoadTier::CachedMetallib: return "cached_metallib";
        case BeMetalLoadTier::RuntimeJit:     return "runtime_jit";
        default:                              return "none";
    }
}

struct BeMetalAotStats {
    uint64_t aot_hits             = 0; /* Tier 1 prebuilt + Tier 2 cached .metallib hits */
    uint64_t prebuilt_aot_hits    = 0; /* Tier 1 prebuilt AOT .metallib hits */
    uint64_t cached_metallib_hits = 0; /* Tier 2 content-addressed cached .metallib hits */
    uint64_t archive_hits         = 0; /* MTLBinaryArchive PSO hits (0 AGX recompile) */
    uint64_t in_memory_pso_hits   = 0; /* In-process PSO map hits */
    uint64_t pso_misses           = 0; /* PSOs requiring AGX backend compilation */
    uint64_t jit_fallbacks        = 0; /* Tier 3 runtime newLibraryWithSource: fallbacks */
    uint64_t archive_saves        = 0; /* Atomic MTLBinaryArchive disk flushes */
    uint64_t library_load_us      = 0; /* Cumulative microseconds spent loading MTLLibrary */
    uint64_t pso_build_us         = 0; /* Cumulative microseconds spent building PSOs */

    uint64_t total_shader_us() const { return library_load_us + pso_build_us; }

    std::string to_string(const char *tag = "METAL-AOT") const {
        char buf[384];
        std::snprintf(
            buf, sizeof(buf),
            "[%s] lib=%llu us (%.2f ms) pso=%llu us (%.2f ms) total=%.2f ms | "
            "aot_hits=%llu (prebuilt=%llu cached=%llu) archive_hits=%llu mem_hits=%llu "
            "pso_misses=%llu jit_fallbacks=%llu saves=%llu",
            tag ? tag : "METAL-AOT",
            static_cast<unsigned long long>(library_load_us),
            static_cast<double>(library_load_us) / 1000.0,
            static_cast<unsigned long long>(pso_build_us),
            static_cast<double>(pso_build_us) / 1000.0,
            static_cast<double>(total_shader_us()) / 1000.0,
            static_cast<unsigned long long>(aot_hits),
            static_cast<unsigned long long>(prebuilt_aot_hits),
            static_cast<unsigned long long>(cached_metallib_hits),
            static_cast<unsigned long long>(archive_hits),
            static_cast<unsigned long long>(in_memory_pso_hits),
            static_cast<unsigned long long>(pso_misses),
            static_cast<unsigned long long>(jit_fallbacks),
            static_cast<unsigned long long>(archive_saves));
        return std::string(buf);
    }

    void print(const char *tag = "METAL-AOT", FILE *stream = stderr) const {
        if (!stream) return;
        std::string s = to_string(tag);
        std::fprintf(stream, "%s\n", s.c_str());
    }
};

/* =========================================================================
 * Subprocess AOT Compiler Helper (posix_spawn, zero shell injection)
 * ========================================================================= */

namespace be_metal_detail {

static inline bool spawn_and_wait(const std::vector<std::string> &args,
                                  const std::string &developer_dir,
                                  bool quiet) {
    if (args.empty()) return false;

    std::vector<char *> argv;
    argv.reserve(args.size() + 1);
    for (const auto &a : args) {
        argv.push_back(const_cast<char *>(a.c_str()));
    }
    argv.push_back(nullptr);

    std::vector<std::string> env_store;
    std::vector<char *> envp;
    bool replaced_dev = false;
    if (environ) {
        for (char **e = environ; *e != nullptr; ++e) {
            if (!developer_dir.empty() && std::strncmp(*e, "DEVELOPER_DIR=", 14) == 0) {
                env_store.push_back("DEVELOPER_DIR=" + developer_dir);
                replaced_dev = true;
            } else {
                env_store.emplace_back(*e);
            }
        }
    }
    if (!developer_dir.empty() && !replaced_dev) {
        env_store.push_back("DEVELOPER_DIR=" + developer_dir);
    }
    envp.reserve(env_store.size() + 1);
    for (auto &es : env_store) {
        envp.push_back(const_cast<char *>(es.c_str()));
    }
    envp.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (quiet) {
        posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
        posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    }

    pid_t pid = -1;
    int rc = ::posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), envp.data());
    posix_spawn_file_actions_destroy(&actions);
    if (rc != 0 || pid < 0) return false;

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) return false;
    }
    return (WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static inline std::string resolve_xcode_developer_dir() {
    static const std::string kDevDir = []() -> std::string {
        auto has_metal_tool = [](const std::string &cand) -> bool {
            return spawn_and_wait({"/usr/bin/xcrun", "-sdk", "macosx", "--find", "metal"}, cand, true) &&
                   spawn_and_wait({"/usr/bin/xcrun", "-sdk", "macosx", "--find", "metallib"}, cand, true);
        };
        if (const char *env_dev = std::getenv("DEVELOPER_DIR"); env_dev && env_dev[0]) {
            if (has_metal_tool(env_dev)) return std::string(env_dev);
        }
        if (has_metal_tool("")) {
            return std::string("");
        }
        static const char *kCandidates[] = {
            "/Applications/Xcode.app/Contents/Developer",
            "/Applications/Xcode-beta.app/Contents/Developer",
        };
        for (const char *cand : kCandidates) {
            if (be_metal_dir_exists(cand) && has_metal_tool(cand)) {
                return std::string(cand);
            }
        }
        return std::string("__UNAVAILABLE__");
    }();
    return kDevDir;
}

struct BgAotState {
    std::mutex mu;
    std::condition_variable cv;
    uint32_t inflight = 0;
    std::unordered_set<std::string> active_paths;
};

static inline BgAotState &bg_aot_state() {
    static BgAotState *s = new BgAotState();
    return *s;
}

static inline bool compile_msl_to_cached_metallib_sync(
    const std::string &msl_source,
    const std::string &final_metallib_path,
    const std::string &final_fp_path,
    const std::string &full_fingerprint,
    const std::string &source_sha256,
    bool want_nax,
    bool fast_math) {
    const std::string dev_dir = resolve_xcode_developer_dir();
    if (dev_dir == "__UNAVAILABLE__") return false;

    static std::atomic<uint64_t> g_seq{1};
    const uint64_t seq = g_seq.fetch_add(1, std::memory_order_relaxed);
    const std::string base_tmp =
        final_metallib_path + ".bg." + std::to_string(::getpid()) + "." + std::to_string(seq);
    const std::string tmp_metal    = base_tmp + ".metal";
    const std::string tmp_air      = base_tmp + ".air";
    const std::string tmp_metallib = base_tmp + ".metallib";

    auto cleanup = [&]() {
        ::unlink(tmp_metal.c_str());
        ::unlink(tmp_air.c_str());
        ::unlink(tmp_metallib.c_str());
    };

    if (!be_metal_write_file_atomic(tmp_metal, msl_source.data(), msl_source.size())) {
        cleanup();
        return false;
    }

    const bool quiet = !be_metal_aot_verbose();
    std::vector<std::string> metal_cmd = {
        "/usr/bin/xcrun", "-sdk", "macosx", "metal",
        want_nax ? "-std=metal4.0" : "-std=metal3.2",
        want_nax ? "-mmacosx-version-min=26.0" : "-mmacosx-version-min=15.0",
        fast_math ? "-ffast-math" : "-fno-fast-math",
        "-O2", "-c", tmp_metal, "-o", tmp_air
    };
    if (!spawn_and_wait(metal_cmd, dev_dir, quiet)) {
        cleanup();
        return false;
    }

    std::vector<std::string> lib_cmd = {
        "/usr/bin/xcrun", "-sdk", "macosx", "metallib",
        "-o", tmp_metallib, tmp_air
    };
    if (!spawn_and_wait(lib_cmd, dev_dir, quiet)) {
        cleanup();
        return false;
    }

    /* Write companion fingerprint file atomically BEFORE publishing .metallib */
    const std::string fp_body = full_fingerprint + " " + source_sha256 + "\n";
    if (!be_metal_write_file_atomic(final_fp_path, fp_body.data(), fp_body.size())) {
        cleanup();
        return false;
    }
    if (::rename(tmp_metallib.c_str(), final_metallib_path.c_str()) != 0) {
        cleanup();
        return false;
    }
    ::unlink(tmp_metal.c_str());
    ::unlink(tmp_air.c_str());
    return true;
}

static inline void schedule_bg_aot_compile(
    std::string msl_source,
    std::string final_metallib_path,
    std::string final_fp_path,
    std::string full_fingerprint,
    std::string source_sha256,
    bool want_nax,
    bool fast_math) {
    BgAotState &st = bg_aot_state();
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.active_paths.count(final_metallib_path) > 0) return;
        st.active_paths.insert(final_metallib_path);
        st.inflight++;
    }

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
    std::string *p_src  = new std::string(std::move(msl_source));
    std::string *p_lib  = new std::string(std::move(final_metallib_path));
    std::string *p_fp   = new std::string(std::move(final_fp_path));
    std::string *p_full = new std::string(std::move(full_fingerprint));
    std::string *p_sha  = new std::string(std::move(source_sha256));

    dispatch_async(q, ^{
        (void)compile_msl_to_cached_metallib_sync(
            *p_src, *p_lib, *p_fp, *p_full, *p_sha, want_nax, fast_math);

        BgAotState &s = bg_aot_state();
        {
            std::lock_guard<std::mutex> lk(s.mu);
            s.active_paths.erase(*p_lib);
            if (s.inflight > 0) s.inflight--;
        }
        s.cv.notify_all();

        delete p_src;
        delete p_lib;
        delete p_fp;
        delete p_full;
        delete p_sha;
    });
}

} /* namespace be_metal_detail */

/*
 * Optional synchronization barrier for tests or clean shutdown to wait for
 * background AOT .metallib writes scheduled during Tier 3 fallback.
 */
static inline bool be_metal_wait_background_aot(uint32_t timeout_ms = 30000u) {
    be_metal_detail::BgAotState &st = be_metal_detail::bg_aot_state();
    std::unique_lock<std::mutex> lk(st.mu);
    return st.cv.wait_for(
        lk, std::chrono::milliseconds(timeout_ms),
        [&]() { return st.inflight == 0; });
}

/* =========================================================================
 * Objective-C++17 Metal Device, Loader, & Binary Archive PSO Cache
 * ========================================================================= */

#ifdef __OBJC__

static inline bool be_metal_device_supports_nax(id<MTLDevice> dev) {
    if (!dev || be_metal_emulate_no_nax()) return false;
    if (@available(macOS 26.2, iOS 26.2, *)) {
        NSString *arch_name = nil;
        if ([dev respondsToSelector:@selector(architecture)]) {
            id aobj = [dev performSelector:@selector(architecture)];
            if (aobj && [aobj respondsToSelector:@selector(name)]) {
                arch_name = [aobj performSelector:@selector(name)];
            }
        }
        if (arch_name && [arch_name hasPrefix:@"applegpu_g"]) {
            const char *s = [arch_name UTF8String];
            if (s && std::strlen(s) > 10) {
                const int gen = std::atoi(s + 10);
                const bool ends_p = ([arch_name hasSuffix:@"p"] == YES);
                return gen >= (ends_p ? 18 : 17);
            }
        }
    }
    return false;
}

static inline std::string be_metal_arch_tag(id<MTLDevice> dev) {
    return be_metal_device_supports_nax(dev) ? std::string("apple10_nax") : std::string("apple_m3");
}

static inline std::string be_metal_device_name_str(id<MTLDevice> dev) {
    if (!dev || !dev.name) return std::string("unknown_gpu");
    const char *s = [dev.name UTF8String];
    return s ? std::string(s) : std::string("unknown_gpu");
}

static inline std::string be_metal_serialize_macros(NSDictionary<NSString *, NSObject *> *macros) {
    if (!macros || [macros count] == 0) return std::string();
    NSArray<NSString *> *keys = [[macros allKeys] sortedArrayUsingSelector:@selector(compare:)];
    std::string out;
    for (NSString *k in keys) {
        NSObject *v = macros[k];
        const char *ks = [k UTF8String];
        const char *vs = v ? [[v description] UTF8String] : "";
        out.append(ks ? ks : "");
        out.push_back('=');
        out.append(vs ? vs : "");
        out.push_back(';');
    }
    return out;
}

static inline std::string be_metal_aot_fingerprint(
    id<MTLDevice> dev,
    const char *msl_source,
    size_t msl_len,
    uint32_t metal_lang_version,
    bool fast_math_enabled,
    NSDictionary<NSString *, NSObject *> *preprocessor_macros = nil) {
    const std::string dev_name = be_metal_device_name_str(dev);
    const std::string os_build = be_metal_macos_build_version();
    const std::string arch     = be_metal_arch_tag(dev);
    const std::string macro_s  = be_metal_serialize_macros(preprocessor_macros);
    return be_metal_aot_fingerprint(
        msl_source,
        msl_len,
        metal_lang_version,
        dev_name.c_str(),
        os_build.c_str(),
        fast_math_enabled,
        arch.c_str(),
        macro_s.empty() ? nullptr : macro_s.c_str());
}

struct BeMetalLoadOptions {
    bool want_nax               = false; /* false = Metal 3.2 base, true = Metal 4.0 NAX */
    bool fast_math              = true;  /* MTLMathModeFast / fastMathEnabled = YES */
    bool force_jit              = false; /* Bypass AOT & cached .metallib */
    bool background_aot_compile = true;  /* Populate cached .metallib asynchronously on Tier 3 */
    uint32_t metal_lang_version = 0;     /* 0 = auto (0x30002 for base, 0x40000 for NAX) */
    const char *aot_dir         = nullptr;
    const char *cache_dir       = nullptr;
    NSDictionary<NSString *, NSObject *> *preprocessor_macros = nil;
};

struct BeMetalLoadResult {
    id<MTLLibrary> library = nil;
    BeMetalLoadTier tier   = BeMetalLoadTier::None;
    std::string source_sha256;
    std::string fingerprint;
    std::string arch_tag;
    std::string loaded_path;
    uint64_t elapsed_us    = 0;
};

static inline MTLCompileOptions *be_metal_make_compile_options(
    uint32_t lang_version,
    bool fast_math,
    NSDictionary<NSString *, NSObject *> *preprocessor_macros) {
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (lang_version >= BE_METAL_LANG_4_0) {
        opts.languageVersion = static_cast<MTLLanguageVersion>(lang_version);
    } else if (lang_version >= BE_METAL_LANG_3_2) {
        if (@available(macOS 15.0, iOS 18.0, *)) {
            opts.languageVersion = MTLLanguageVersion3_2;
        } else {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
    } else if (lang_version != 0) {
        opts.languageVersion = static_cast<MTLLanguageVersion>(lang_version);
    }

    if (@available(macOS 15.0, iOS 18.0, *)) {
        opts.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = fast_math ? YES : NO;
#pragma clang diagnostic pop
    }

    if (preprocessor_macros && [preprocessor_macros count] > 0) {
        opts.preprocessorMacros = preprocessor_macros;
    }
    return opts;
}

/*
 * 3-Tier Instant Library Loader:
 *   Tier 1: Prebuilt AOT .metallib ({name}_{base|nax}.metallib or be_metal_{base|nax}.metallib)
 *           verified against companion .sha256 source hash (0 JIT compile).
 *   Tier 2: Content-addressed cached .metallib (<name>_<arch>_<sha256_16>.metallib) in cache dir.
 *   Tier 3: Runtime newLibraryWithSource:options:error: fallback + optional background AOT write.
 */
static inline id<MTLLibrary> be_metal_load_library_fast(
    id<MTLDevice> dev,
    const char *name,
    const char *msl_source,
    size_t msl_len,
    const BeMetalLoadOptions &opts,
    BeMetalAotStats *stats = nullptr,
    BeMetalLoadResult *out_result = nullptr,
    NSError **out_error = nil) {
    const uint64_t t0 = be_metal_now_us();

    BeMetalLoadResult res;
    if (!dev || !msl_source || msl_len == 0) {
        if (out_result) *out_result = res;
        return nil;
    }

    /* Strictly honor BE_EMULATE_NO_NAX=1 and hardware capability for NAX requests */
    if (opts.want_nax && !be_metal_device_supports_nax(dev)) {
        if (out_error) {
            *out_error = [NSError errorWithDomain:@"BeMetalAotDomain"
                                             code:1001
                                         userInfo:@{NSLocalizedDescriptionKey: @"Apple10 NAX unavailable or disabled by BE_EMULATE_NO_NAX=1"}];
        }
        if (out_result) *out_result = res;
        return nil;
    }

    const uint32_t lang_ver = (opts.metal_lang_version != 0)
        ? opts.metal_lang_version
        : (opts.want_nax ? BE_METAL_LANG_4_0 : BE_METAL_LANG_3_2);
    const std::string clean_name = be_metal_sanitize_name(name);
    const std::string tier_tag   = opts.want_nax ? std::string("nax") : std::string("base");
    const std::string arch_tag   = be_metal_arch_tag(dev);
    const std::string src_sha256 = be_metal_sha256_hex(msl_source, msl_len);
    const std::string fp_full    = be_metal_aot_fingerprint(
        dev, msl_source, msl_len, lang_ver, opts.fast_math, opts.preprocessor_macros);
    const std::string fp16       = fp_full.substr(0, 16);

    res.source_sha256 = src_sha256;
    res.fingerprint   = fp_full;
    res.arch_tag      = arch_tag;

    const bool force_jit = opts.force_jit || be_metal_force_jit();
    const bool has_macros = (opts.preprocessor_macros != nil && [opts.preprocessor_macros count] > 0);
    const bool verbose = be_metal_aot_verbose();

    /* ---------- Tier 1: Prebuilt AOT .metallib with SHA-256 verification ---------- */
    if (!force_jit && !has_macros) {
        const std::vector<std::string> aot_dirs = be_metal_resolve_aot_dirs(opts.aot_dir);
        for (const std::string &dir : aot_dirs) {
            /* 1a. Per-module prebuilt: {dir}/{name}_{base|nax}.metallib */
            const std::string mod_lib = dir + "/" + clean_name + "_" + tier_tag + ".metallib";
            const std::string mod_sha = dir + "/" + clean_name + "_" + tier_tag + ".sha256";
            if (be_metal_file_exists(mod_lib) &&
                be_metal_verify_sha256_manifest(mod_sha, clean_name, src_sha256, opts.fast_math, false)) {
                NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mod_lib.c_str()]];
                NSError *lerr = nil;
                id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&lerr];
                if (lib) {
                    const uint64_t dt = be_metal_now_us() - t0;
                    res.library     = lib;
                    res.tier        = BeMetalLoadTier::PrebuiltAot;
                    res.loaded_path = mod_lib;
                    res.elapsed_us  = dt;
                    if (stats) {
                        stats->aot_hits++;
                        stats->prebuilt_aot_hits++;
                        stats->library_load_us += dt;
                    }
                    if (verbose) {
                        std::fprintf(stderr, "[BE-AOT] Tier 1 HIT (module): %s (%llu us)\n",
                                     mod_lib.c_str(), static_cast<unsigned long long>(dt));
                    }
                    if (out_result) *out_result = res;
                    return lib;
                }
            }

            /* 1b. Combined dual-target bundle: {dir}/be_metal_{base|nax}.metallib */
            const std::string bun_lib = dir + "/be_metal_" + tier_tag + ".metallib";
            const std::string bun_sha = dir + "/be_metal_" + tier_tag + ".sha256";
            if (be_metal_file_exists(bun_lib) &&
                be_metal_verify_sha256_manifest(bun_sha, clean_name, src_sha256, opts.fast_math, true)) {
                NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:bun_lib.c_str()]];
                NSError *lerr = nil;
                id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&lerr];
                if (lib) {
                    const uint64_t dt = be_metal_now_us() - t0;
                    res.library     = lib;
                    res.tier        = BeMetalLoadTier::PrebuiltAot;
                    res.loaded_path = bun_lib;
                    res.elapsed_us  = dt;
                    if (stats) {
                        stats->aot_hits++;
                        stats->prebuilt_aot_hits++;
                        stats->library_load_us += dt;
                    }
                    if (verbose) {
                        std::fprintf(stderr, "[BE-AOT] Tier 1 HIT (bundle): %s (%llu us)\n",
                                     bun_lib.c_str(), static_cast<unsigned long long>(dt));
                    }
                    if (out_result) *out_result = res;
                    return lib;
                }
            }
        }
    }

    /* ---------- Tier 2: Content-addressed cached .metallib ---------- */
    const std::string cache_dir = be_metal_resolve_cache_dir(opts.cache_dir);
    const std::string cached_base =
        cache_dir + "/" + clean_name + "_" + arch_tag + "_" + fp16;
    const std::string cached_lib = cached_base + ".metallib";
    const std::string cached_fp  = cached_base + ".fp";

    if (!force_jit && !has_macros && be_metal_file_exists(cached_lib)) {
        bool fp_ok = true;
        if (be_metal_file_exists(cached_fp)) {
            std::string stored;
            if (be_metal_read_text_file(cached_fp, stored)) {
                std::istringstream iss(stored);
                std::string tok_fp;
                iss >> tok_fp;
                fp_ok = (be_metal_ascii_lower(tok_fp) == fp_full);
            } else {
                fp_ok = false;
            }
        }
        if (fp_ok) {
            NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cached_lib.c_str()]];
            NSError *lerr = nil;
            id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&lerr];
            if (lib) {
                const uint64_t dt = be_metal_now_us() - t0;
                res.library     = lib;
                res.tier        = BeMetalLoadTier::CachedMetallib;
                res.loaded_path = cached_lib;
                res.elapsed_us  = dt;
                if (stats) {
                    stats->aot_hits++;
                    stats->cached_metallib_hits++;
                    stats->library_load_us += dt;
                }
                if (verbose) {
                    std::fprintf(stderr, "[BE-AOT] Tier 2 HIT (cache): %s (%llu us)\n",
                                 cached_lib.c_str(), static_cast<unsigned long long>(dt));
                }
                if (out_result) *out_result = res;
                return lib;
            }
            /* Corrupt or incompatible cached library: remove and fall through to JIT */
            ::unlink(cached_lib.c_str());
            ::unlink(cached_fp.c_str());
        }
    }

    /* ---------- Tier 3: Runtime JIT newLibraryWithSource: + optional bg AOT ---------- */
    NSString *ns_src = [[NSString alloc] initWithBytes:msl_source
                                                length:msl_len
                                              encoding:NSUTF8StringEncoding];
    MTLCompileOptions *compile_opts =
        be_metal_make_compile_options(lang_ver, opts.fast_math, opts.preprocessor_macros);
    NSError *jerr = nil;
    id<MTLLibrary> lib = ns_src
        ? [dev newLibraryWithSource:ns_src options:compile_opts error:&jerr]
        : nil;

    const uint64_t dt = be_metal_now_us() - t0;
    if (!lib) {
        if (out_error) *out_error = jerr;
        res.elapsed_us = dt;
        if (out_result) *out_result = res;
        return nil;
    }

    res.library     = lib;
    res.tier        = BeMetalLoadTier::RuntimeJit;
    res.loaded_path = "jit://runtime";
    res.elapsed_us  = dt;

    if (stats) {
        stats->jit_fallbacks++;
        stats->library_load_us += dt;
    }
    if (verbose) {
        std::fprintf(stderr, "[BE-AOT] Tier 3 JIT (%s/%s): %llu us\n",
                     clean_name.c_str(), tier_tag.c_str(), static_cast<unsigned long long>(dt));
    }

    if (!force_jit && !has_macros && opts.background_aot_compile && !be_metal_bg_aot_disabled()) {
        be_metal_detail::schedule_bg_aot_compile(
            std::string(msl_source, msl_len),
            cached_lib,
            cached_fp,
            fp_full,
            src_sha256,
            opts.want_nax,
            opts.fast_math);
    }

    if (out_result) *out_result = res;
    return lib;
}

static inline id<MTLLibrary> be_metal_load_library_fast(
    id<MTLDevice> dev,
    const char *name,
    const char *msl_source,
    const BeMetalLoadOptions &opts,
    BeMetalAotStats *stats = nullptr,
    BeMetalLoadResult *out_result = nullptr,
    NSError **out_error = nil) {
    const size_t len = msl_source ? std::strlen(msl_source) : 0;
    return be_metal_load_library_fast(dev, name, msl_source, len, opts, stats, out_result, out_error);
}

/* =========================================================================
 * Deterministic Function Constant Builder + Hasher
 * ========================================================================= */

struct BeMetalFuncConstants {
    MTLFunctionConstantValues *values = nil;
    uint64_t hash = 0;
    bool has_values = false;

    BeMetalFuncConstants() : values([[MTLFunctionConstantValues alloc] init]), hash(0xCBF29CE484222325ULL), has_values(false) {}

    void mix_bytes(const void *data, size_t len) {
        const uint8_t *p = static_cast<const uint8_t *>(data);
        for (size_t i = 0; i < len; ++i) {
            hash ^= static_cast<uint64_t>(p[i]);
            hash *= 0x100000001B3ULL;
        }
    }

    void set_raw(const void *ptr, size_t byte_len, MTLDataType type, NSUInteger index) {
        if (!values) values = [[MTLFunctionConstantValues alloc] init];
        [values setConstantValue:ptr type:type atIndex:index];
        const uint64_t idx64  = static_cast<uint64_t>(index);
        const uint64_t type64 = static_cast<uint64_t>(type);
        const uint64_t len64  = static_cast<uint64_t>(byte_len);
        mix_bytes(&idx64, sizeof(idx64));
        mix_bytes(&type64, sizeof(type64));
        mix_bytes(&len64, sizeof(len64));
        mix_bytes(ptr, byte_len);
        has_values = true;
    }

    void set_u32(NSUInteger index, uint32_t v)  { set_raw(&v, sizeof(v), MTLDataTypeUInt,  index); }
    void set_i32(NSUInteger index, int32_t v)   { set_raw(&v, sizeof(v), MTLDataTypeInt,   index); }
    void set_bool(NSUInteger index, bool v)     { set_raw(&v, sizeof(v), MTLDataTypeBool,  index); }
    void set_f32(NSUInteger index, float v)     { set_raw(&v, sizeof(v), MTLDataTypeFloat, index); }
};

/* =========================================================================
 * Persistent MTLBinaryArchive PSO Cache (BeMetalPsoCache)
 * ========================================================================= */

class BeMetalPsoCache {
public:
    BeMetalPsoCache() = default;

    BeMetalPsoCache(const BeMetalPsoCache &) = delete;
    BeMetalPsoCache &operator=(const BeMetalPsoCache &) = delete;

    ~BeMetalPsoCache() {
        if (auto_save_on_destroy_ && dirty_.load(std::memory_order_relaxed)) {
            (void)save(nullptr, nullptr);
        }
    }

    bool open(id<MTLDevice> dev,
              const std::string &name,
              const std::string &fingerprint,
              const std::string &arch_tag,
              const char *cache_dir = nullptr,
              bool force_jit = false,
              bool auto_save_on_destroy = true,
              NSError **out_err = nil) {
        std::lock_guard<std::mutex> lk_map(map_mu_);
        std::lock_guard<std::mutex> lk_arc(archive_mu_);

        dev_                  = dev;
        name_                 = be_metal_sanitize_name(name.c_str());
        fingerprint_          = fingerprint;
        arch_tag_             = arch_tag.empty() ? be_metal_arch_tag(dev) : arch_tag;
        force_jit_            = force_jit || be_metal_force_jit();
        auto_save_on_destroy_ = auto_save_on_destroy;
        loaded_from_disk_     = false;
        dirty_.store(false, std::memory_order_relaxed);
        pso_map_.clear();
        archive_ = nil;

        if (!dev_) return false;

        const std::string dir = be_metal_resolve_cache_dir(cache_dir);
        const std::string fp16 = (fingerprint_.size() >= 16)
            ? fingerprint_.substr(0, 16)
            : be_metal_sha256_hex(fingerprint_).substr(0, 16);

        archive_path_ = dir + "/" + name_ + "_" + arch_tag_ + "_" + fp16 + ".binarchive";

        if (force_jit_) {
            return true;
        }

        MTLBinaryArchiveDescriptor *desc = [[MTLBinaryArchiveDescriptor alloc] init];
        NSError *err = nil;

        if (be_metal_file_exists(archive_path_)) {
            desc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path_.c_str()]];
            archive_ = [dev_ newBinaryArchiveWithDescriptor:desc error:&err];
            if (archive_) {
                loaded_from_disk_ = true;
                return true;
            }
            /* Only remove if genuinely corrupt/invalid (never on transient ENOENT) */
            const bool is_invalid =
                (err != nil &&
                 [err.domain isEqualToString:MTLBinaryArchiveDomain] &&
                 err.code == static_cast<NSInteger>(MTLBinaryArchiveErrorInvalidFile));
            if (is_invalid) {
                ::unlink(archive_path_.c_str());
            }
            desc.url = nil;
            err = nil;
        }

        archive_ = [dev_ newBinaryArchiveWithDescriptor:desc error:&err];
        if (!archive_ && out_err) {
            *out_err = err;
        }
        return (archive_ != nil);
    }

    id<MTLComputePipelineState> get_or_build(
        id<MTLLibrary> lib,
        const char *fn_name,
        MTLFunctionConstantValues *fcv = nil,
        uint64_t fcv_hash = 0,
        BeMetalAotStats *stats = nullptr,
        bool *out_archive_hit = nullptr,
        NSError **out_err = nil) {
        if (out_archive_hit) *out_archive_hit = false;
        if (!dev_ || !lib || !fn_name || !fn_name[0]) return nil;

        const bool has_fcv = (fcv != nil);
        const uint64_t eff_hash = has_fcv
            ? ((fcv_hash != 0) ? fcv_hash : static_cast<uint64_t>([fcv hash]))
            : 0ULL;
        const PsoKey key{std::string(fn_name), has_fcv, eff_hash};

        /* 1. Fast in-memory map lookup */
        {
            std::lock_guard<std::mutex> lk(map_mu_);
            auto it = pso_map_.find(key);
            if (it != pso_map_.end()) {
                if (stats) stats->in_memory_pso_hits++;
                return it->second;
            }
        }

        const uint64_t t0 = be_metal_now_us();

        /* 2. Resolve MTLFunction (with optional function constants) */
        NSString *ns_name = [NSString stringWithUTF8String:fn_name];
        NSError *fn_err = nil;
        id<MTLFunction> fn = nil;
        if (has_fcv) {
            fn = [lib newFunctionWithName:ns_name constantValues:fcv error:&fn_err];
        } else {
            fn = [lib newFunctionWithName:ns_name];
        }
        if (!fn) {
            if (out_err) *out_err = fn_err;
            return nil;
        }

        MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
        cpd.computeFunction = fn;

        id<MTLComputePipelineState> pso = nil;
        bool hit_archive = false;

        /* 3. Try MTLBinaryArchive lookup first (MTLPipelineOptionFailOnBinaryArchiveMiss) */
        if (!force_jit_) {
            std::lock_guard<std::mutex> lk_arc(archive_mu_);
            if (archive_) {
                cpd.binaryArchives = @[ archive_ ];
                NSError *miss_err = nil;
                pso = [dev_ newComputePipelineStateWithDescriptor:cpd
                                                          options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                       reflection:nil
                                                            error:&miss_err];
                if (pso) {
                    hit_archive = true;
                }
            }
        }

        /* 4. On archive miss, compile PSO and record into MTLBinaryArchive */
        if (!pso) {
            cpd.binaryArchives = nil;
            NSError *build_err = nil;
            pso = [dev_ newComputePipelineStateWithDescriptor:cpd
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil
                                                        error:&build_err];
            if (!pso) {
                if (out_err) *out_err = build_err;
                return nil;
            }

            if (!force_jit_) {
                std::lock_guard<std::mutex> lk_arc(archive_mu_);
                if (archive_) {
                    MTLComputePipelineDescriptor *add_desc = [[MTLComputePipelineDescriptor alloc] init];
                    add_desc.computeFunction = fn;
                    NSError *add_err = nil;
                    if ([archive_ addComputePipelineFunctionsWithDescriptor:add_desc error:&add_err]) {
                        dirty_.store(true, std::memory_order_relaxed);
                    }
                }
            }
        }

        const uint64_t dt = be_metal_now_us() - t0;

        {
            std::lock_guard<std::mutex> lk(map_mu_);
            auto ins = pso_map_.emplace(key, pso);
            if (!ins.second) {
                pso = ins.first->second;
            }
        }

        if (out_archive_hit) *out_archive_hit = hit_archive;
        if (stats) {
            stats->pso_build_us += dt;
            if (hit_archive) {
                stats->archive_hits++;
            } else {
                stats->pso_misses++;
            }
        }
        return pso;
    }

    id<MTLComputePipelineState> get_or_build(
        id<MTLLibrary> lib,
        const char *fn_name,
        const BeMetalFuncConstants &fc,
        BeMetalAotStats *stats = nullptr,
        bool *out_archive_hit = nullptr,
        NSError **out_err = nil) {
        return get_or_build(
            lib,
            fn_name,
            fc.has_values ? fc.values : nil,
            fc.has_values ? fc.hash : 0ULL,
            stats,
            out_archive_hit,
            out_err);
    }

    /*
     * Atomically persists MTLBinaryArchive to disk using a unique temp file in the
     * same directory followed by POSIX rename(2), guaranteeing corruption-free concurrent saves.
     *
     * Note: On macOS, calling serializeToURL: on an unmodified URL-backed MTLBinaryArchive
     * moves the source URL instead of copying it. We guard against that by only calling
     * serializeToURL: when dirty_ is set (or the archive does not yet exist on disk), and
     * performing a non-destructive atomic copy-rename if force_write is requested while clean.
     */
    bool save(BeMetalAotStats *stats = nullptr, NSError **out_err = nil, bool force_write = false) {
        if (force_jit_ || archive_path_.empty()) return false;

        std::lock_guard<std::mutex> lk_arc(archive_mu_);
        if (!archive_) return false;

        const bool is_dirty = dirty_.load(std::memory_order_relaxed);
        const bool exists_on_disk = be_metal_file_exists(archive_path_);

        if (!is_dirty && exists_on_disk) {
            if (!force_write) {
                return true;
            }
            std::ifstream ifs(archive_path_, std::ios::binary);
            if (ifs.is_open()) {
                std::string bytes((std::istreambuf_iterator<char>(ifs)),
                                  std::istreambuf_iterator<char>());
                if (!bytes.empty() &&
                    be_metal_write_file_atomic(archive_path_, bytes.data(), bytes.size())) {
                    if (stats) stats->archive_saves++;
                    return true;
                }
            }
            return true;
        }

        static std::atomic<uint64_t> g_save_seq{1};
        const uint64_t seq = g_save_seq.fetch_add(1, std::memory_order_relaxed);
        const std::string tmp_path =
            archive_path_ + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);

        NSURL *tmp_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_path.c_str()]];
        NSError *ser_err = nil;
        const BOOL ok = [archive_ serializeToURL:tmp_url error:&ser_err];
        if (!ok) {
            ::unlink(tmp_path.c_str());
            if (out_err) *out_err = ser_err;
            return false;
        }

        if (::rename(tmp_path.c_str(), archive_path_.c_str()) != 0) {
            const int saved_errno = errno;
            ::unlink(tmp_path.c_str());
            if (out_err) {
                *out_err = [NSError errorWithDomain:NSPOSIXErrorDomain code:saved_errno userInfo:nil];
            }
            return false;
        }

        /* Rebind MTLBinaryArchive to the renamed canonical path so subsequent
         * incremental saves never reference the vanished tmp_path URL. */
        MTLBinaryArchiveDescriptor *reopen_desc = [[MTLBinaryArchiveDescriptor alloc] init];
        reopen_desc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path_.c_str()]];
        NSError *reopen_err = nil;
        id<MTLBinaryArchive> reopened = [dev_ newBinaryArchiveWithDescriptor:reopen_desc error:&reopen_err];
        if (reopened) {
            archive_ = reopened;
        }

        dirty_.store(false, std::memory_order_relaxed);
        loaded_from_disk_ = true;
        if (stats) stats->archive_saves++;
        return true;
    }

    const std::string &archive_path() const { return archive_path_; }
    const std::string &arch_tag() const     { return arch_tag_; }
    const std::string &fingerprint() const  { return fingerprint_; }
    bool is_dirty() const                   { return dirty_.load(std::memory_order_relaxed); }
    bool loaded_from_disk() const           { return loaded_from_disk_; }

    size_t entry_count() const {
        std::lock_guard<std::mutex> lk(map_mu_);
        return pso_map_.size();
    }

private:
    struct PsoKey {
        std::string name;
        bool has_fcv = false;
        uint64_t fcv_hash = 0;

        bool operator==(const PsoKey &o) const {
            return has_fcv == o.has_fcv && fcv_hash == o.fcv_hash && name == o.name;
        }
    };

    struct PsoKeyHash {
        size_t operator()(const PsoKey &k) const {
            size_t h = std::hash<std::string>{}(k.name);
            h ^= std::hash<uint64_t>{}(k.fcv_hash) + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.has_fcv ? 0x517CC1B727220A95ULL : 0ULL);
            return h;
        }
    };

    id<MTLDevice> dev_             = nil;
    id<MTLBinaryArchive> archive_  = nil;
    std::string name_;
    std::string fingerprint_;
    std::string arch_tag_;
    std::string archive_path_;
    bool force_jit_                = false;
    bool auto_save_on_destroy_     = true;
    bool loaded_from_disk_         = false;
    std::atomic<bool> dirty_{false};

    mutable std::mutex map_mu_;
    std::mutex archive_mu_;
    std::unordered_map<PsoKey, id<MTLComputePipelineState>, PsoKeyHash> pso_map_;
};

/* =========================================================================
 * Unified AOT Library + Binary Archive Facade (BeMetalAotLibraryCache)
 * ========================================================================= */

class BeMetalAotLibraryCache {
public:
    explicit BeMetalAotLibraryCache(id<MTLDevice> dev = nil,
                                    const char *aot_dir = nullptr,
                                    const char *cache_dir = nullptr)
        : dev_(dev ? dev : MTLCreateSystemDefaultDevice()),
          aot_dir_(aot_dir ? aot_dir : ""),
          cache_dir_(cache_dir ? cache_dir : "") {}

    BeMetalAotLibraryCache(const BeMetalAotLibraryCache &) = delete;
    BeMetalAotLibraryCache &operator=(const BeMetalAotLibraryCache &) = delete;

    ~BeMetalAotLibraryCache() {
        (void)save_archives(nullptr);
    }

    id<MTLDevice> device() const { return dev_; }
    bool supports_nax() const    { return be_metal_device_supports_nax(dev_); }
    std::string arch_tag() const { return be_metal_arch_tag(dev_); }

    id<MTLLibrary> load_library(
        const char *name,
        const char *msl_source,
        size_t msl_len,
        const BeMetalLoadOptions &in_opts,
        BeMetalLoadResult *out_res = nullptr,
        NSError **out_err = nil) {
        if (!dev_ || !name || !msl_source || msl_len == 0) return nil;

        BeMetalLoadOptions opts = in_opts;
        if (!opts.aot_dir && !aot_dir_.empty()) opts.aot_dir = aot_dir_.c_str();
        if (!opts.cache_dir && !cache_dir_.empty()) opts.cache_dir = cache_dir_.c_str();

        BeMetalAotStats local_stats;
        BeMetalLoadResult res;
        id<MTLLibrary> lib = be_metal_load_library_fast(
            dev_, name, msl_source, msl_len, opts, &local_stats, &res, out_err);

        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            merge_stats_locked(local_stats);
        }

        if (!lib) {
            if (out_res) *out_res = res;
            return nil;
        }

        const std::string slot_key = make_slot_key(name, opts.want_nax);
        auto pso_cache = std::make_unique<BeMetalPsoCache>();
        (void)pso_cache->open(
            dev_,
            std::string(name) + (opts.want_nax ? "_nax" : "_base"),
            res.fingerprint,
            res.arch_tag,
            opts.cache_dir,
            opts.force_jit,
            /*auto_save_on_destroy=*/true,
            nullptr);

        {
            std::lock_guard<std::mutex> lk(entries_mu_);
            auto entry = std::make_shared<LibraryEntry>();
            entry->library   = lib;
            entry->load_res  = res;
            entry->pso_cache = std::move(pso_cache);
            entries_[slot_key] = std::move(entry);
        }

        if (out_res) *out_res = res;
        return lib;
    }

    id<MTLLibrary> load_library(
        const char *name,
        const char *msl_source,
        bool want_nax = false,
        bool fast_math = true,
        bool background_aot = true,
        BeMetalLoadResult *out_res = nullptr,
        NSError **out_err = nil) {
        BeMetalLoadOptions opts;
        opts.want_nax               = want_nax;
        opts.fast_math              = fast_math;
        opts.background_aot_compile = background_aot;
        const size_t len = msl_source ? std::strlen(msl_source) : 0;
        return load_library(name, msl_source, len, opts, out_res, out_err);
    }

    id<MTLComputePipelineState> get_pso(
        const char *name,
        id<MTLLibrary> lib,
        const char *fn_name,
        bool want_nax = false,
        MTLFunctionConstantValues *fcv = nil,
        uint64_t fcv_hash = 0,
        bool *out_archive_hit = nullptr,
        NSError **out_err = nil) {
        if (!dev_ || !fn_name || !fn_name[0]) return nil;

        std::shared_ptr<LibraryEntry> entry;
        {
            std::lock_guard<std::mutex> lk(entries_mu_);
            auto it = entries_.find(make_slot_key(name, want_nax));
            if (it != entries_.end()) entry = it->second;
        }

        id<MTLLibrary> target_lib = lib ? lib : (entry ? entry->library : nil);
        if (!target_lib) return nil;

        if (entry && entry->pso_cache) {
            BeMetalAotStats local_stats;
            id<MTLComputePipelineState> pso = entry->pso_cache->get_or_build(
                target_lib, fn_name, fcv, fcv_hash, &local_stats, out_archive_hit, out_err);
            std::lock_guard<std::mutex> lk(stats_mu_);
            merge_stats_locked(local_stats);
            return pso;
        }

        /* Fallback when caller builds a PSO for a library not registered via load_library() */
        const uint64_t t0 = be_metal_now_us();
        NSString *ns_fn = [NSString stringWithUTF8String:fn_name];
        NSError *fn_err = nil;
        id<MTLFunction> fn = fcv
            ? [target_lib newFunctionWithName:ns_fn constantValues:fcv error:&fn_err]
            : [target_lib newFunctionWithName:ns_fn];
        if (!fn) {
            if (out_err) *out_err = fn_err;
            return nil;
        }
        NSError *pso_err = nil;
        id<MTLComputePipelineState> pso = [dev_ newComputePipelineStateWithFunction:fn error:&pso_err];
        if (!pso && out_err) *out_err = pso_err;
        const uint64_t dt = be_metal_now_us() - t0;
        if (pso) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.pso_misses++;
            stats_.pso_build_us += dt;
        }
        return pso;
    }

    id<MTLComputePipelineState> get_pso(
        const char *name,
        const char *fn_name,
        bool want_nax = false,
        MTLFunctionConstantValues *fcv = nil,
        uint64_t fcv_hash = 0,
        bool *out_archive_hit = nullptr,
        NSError **out_err = nil) {
        return get_pso(name, nil, fn_name, want_nax, fcv, fcv_hash, out_archive_hit, out_err);
    }

    id<MTLComputePipelineState> get_pso(
        const char *name,
        const char *fn_name,
        const BeMetalFuncConstants &fc,
        bool want_nax = false,
        bool *out_archive_hit = nullptr,
        NSError **out_err = nil) {
        return get_pso(
            name,
            nil,
            fn_name,
            want_nax,
            fc.has_values ? fc.values : nil,
            fc.has_values ? fc.hash : 0ULL,
            out_archive_hit,
            out_err);
    }

    BeMetalPsoCache *pso_cache(const char *name, bool want_nax = false) {
        std::lock_guard<std::mutex> lk(entries_mu_);
        auto it = entries_.find(make_slot_key(name, want_nax));
        return (it != entries_.end() && it->second) ? it->second->pso_cache.get() : nullptr;
    }

    bool save_archives(NSError **out_err = nil, bool force_write = false) {
        std::vector<std::shared_ptr<LibraryEntry>> snapshot;
        {
            std::lock_guard<std::mutex> lk(entries_mu_);
            snapshot.reserve(entries_.size());
            for (const auto &kv : entries_) {
                if (kv.second && kv.second->pso_cache) {
                    snapshot.push_back(kv.second);
                }
            }
        }

        bool all_ok = true;
        BeMetalAotStats local_stats;
        for (const auto &entry : snapshot) {
            if (force_write || entry->pso_cache->is_dirty()) {
                NSError *err = nil;
                if (!entry->pso_cache->save(&local_stats, &err, force_write)) {
                    all_ok = false;
                    if (out_err && !*out_err) *out_err = err;
                }
            }
        }
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            merge_stats_locked(local_stats);
        }
        return all_ok;
    }

    BeMetalAotStats stats() const {
        std::lock_guard<std::mutex> lk(stats_mu_);
        return stats_;
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_ = BeMetalAotStats{};
    }

    void print_stats(const char *tag = "METAL-AOT", FILE *stream = stderr) const {
        stats().print(tag, stream);
    }

private:
    struct LibraryEntry {
        id<MTLLibrary> library = nil;
        BeMetalLoadResult load_res;
        std::unique_ptr<BeMetalPsoCache> pso_cache;
    };

    static std::string make_slot_key(const char *name, bool want_nax) {
        return be_metal_sanitize_name(name) + (want_nax ? ":nax" : ":base");
    }

    void merge_stats_locked(const BeMetalAotStats &s) {
        stats_.aot_hits             += s.aot_hits;
        stats_.prebuilt_aot_hits    += s.prebuilt_aot_hits;
        stats_.cached_metallib_hits += s.cached_metallib_hits;
        stats_.archive_hits         += s.archive_hits;
        stats_.in_memory_pso_hits   += s.in_memory_pso_hits;
        stats_.pso_misses           += s.pso_misses;
        stats_.jit_fallbacks        += s.jit_fallbacks;
        stats_.archive_saves        += s.archive_saves;
        stats_.library_load_us      += s.library_load_us;
        stats_.pso_build_us         += s.pso_build_us;
    }

    id<MTLDevice> dev_ = nil;
    std::string aot_dir_;
    std::string cache_dir_;

    mutable std::mutex entries_mu_;
    std::unordered_map<std::string, std::shared_ptr<LibraryEntry>> entries_;

    mutable std::mutex stats_mu_;
    BeMetalAotStats stats_;
};

#endif /* __OBJC__ */

/*
 * spark_bridge.c — Runtime-loaded CUDA Driver / libbloodengine_cuda_spark.so bridge for DGX Spark (GB10 sm_121a/f).
 *
 * Uses dlopen on Linux so the Blood workspace compiles and runs tests hermetically on macOS and
 * headless Linux build hosts without requiring libcuda.so at link time.
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
#if defined(__linux__)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#endif

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "spark_bridge.h"
#include "../../../native/cuda/spark/spark_engine.h"

/* Compile-time ABI layout verification shared across C11 and Blood @repr(C) */
_Static_assert(sizeof(be_spark_engine_opts_v2) == 1072u,
               "be_spark_engine_opts_v2 size must stay 1072 bytes (zero implicit padding)");
_Static_assert(offsetof(be_spark_engine_opts_v2, struct_size) == 0u,
               "be_spark_engine_opts_v2.struct_size must be at offset 0");
_Static_assert(offsetof(be_spark_engine_opts_v2, abi_version) == 4u,
               "be_spark_engine_opts_v2.abi_version must be at offset 4");
_Static_assert(offsetof(be_spark_engine_opts_v2, seed) == 8u,
               "be_spark_engine_opts_v2.seed must be 8-byte aligned at offset 8");
_Static_assert(offsetof(be_spark_engine_opts_v2, ssd_cache_dir) == 176u,
               "be_spark_engine_opts_v2.ssd_cache_dir must be at offset 176");
_Static_assert(offsetof(be_spark_engine_opts_v2, peer_addr) == 432u,
               "be_spark_engine_opts_v2.peer_addr must be at offset 432");
_Static_assert(offsetof(be_engine_opts_t, struct_size) == 0u,
               "be_engine_opts_t.struct_size must be at offset 0");
_Static_assert(offsetof(be_engine_opts_t, abi_version) == 4u,
               "be_engine_opts_t.abi_version must be at offset 4");
_Static_assert(sizeof(BeTopLogprob) == 8u, "BeTopLogprob must be 8 bytes");
_Static_assert(sizeof(BeSampleParams) == 64u, "BeSampleParams must be 64 bytes");
_Static_assert(offsetof(BeSampleParams, session_id) == 8u, "BeSampleParams.session_id must be at offset 8");
_Static_assert(offsetof(BeSampleParams, rng_seed) == 16u, "BeSampleParams.rng_seed must be at offset 16");
_Static_assert(offsetof(BeSampleParams, fsm_bitmask_ptr) == 56u, "BeSampleParams.fsm_bitmask_ptr must be at offset 56");

int32_t be_spark_abi_v2_layout(be_spark_abi_v2_layout_t *out_layout) {
    if (!out_layout) return BE_ERR_INVALID_ARG;
    memset(out_layout, 0, sizeof(*out_layout));
    out_layout->v2_struct_size = (uint32_t)sizeof(be_spark_engine_opts_v2);
    out_layout->v2_abi_version = BLOODENGINE_ABI_VERSION_V2;
    out_layout->v1_engine_opts_size = (uint32_t)sizeof(be_engine_opts_t);
    out_layout->v1_engine_opts_abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    out_layout->seed_offset = (uint32_t)offsetof(be_spark_engine_opts_v2, seed);
    out_layout->ssd_cache_dir_offset = (uint32_t)offsetof(be_spark_engine_opts_v2, ssd_cache_dir);
    out_layout->peer_addr_offset = (uint32_t)offsetof(be_spark_engine_opts_v2, peer_addr);
    out_layout->reserved = 0u;
    return BE_OK;
}

int32_t be_spark_validate_opts_v2(const be_spark_engine_opts_v2 *opts) {
    if (!opts) return BE_ERR_INVALID_ARG;

    /* Read ONLY the 8-byte ABI header first so a truncated/older caller struct NEVER over-reads the stack. */
    uint32_t hdr_size = 0u;
    uint32_t hdr_ver = 0u;
    const uint8_t *raw = (const uint8_t *)opts;
    memcpy(&hdr_size, raw + offsetof(be_spark_engine_opts_v2, struct_size), sizeof(hdr_size));
    memcpy(&hdr_ver, raw + offsetof(be_spark_engine_opts_v2, abi_version), sizeof(hdr_ver));
    if (hdr_size != (uint32_t)sizeof(be_spark_engine_opts_v2) || hdr_ver != BLOODENGINE_ABI_VERSION_V2) {
        return BE_ERR_ABI_MISMATCH;
    }

    if (opts->reserved0 != 0u) return BE_ERR_INVALID_ARG;
    if (opts->ssd_cache_dir_len >= BE_SPARK_PATH_CAP ||
        opts->peer_addr_len >= BE_SPARK_PEER_CAP ||
        opts->draft_dir_len >= BE_SPARK_PATH_CAP ||
        opts->engram_dir_len >= BE_SPARK_PATH_CAP) {
        return BE_ERR_INVALID_ARG;
    }
    if (opts->kv_mode > (uint32_t)BE_KV_V2_Q4) return BE_ERR_INVALID_ARG;
    if (opts->weight_mode > 1u) return BE_ERR_INVALID_ARG;
    if (opts->expert_offload_mode > (uint32_t)BE_SPARK_EXPERT_OFFLOAD_STRATA_SSD) return BE_ERR_INVALID_ARG;
    if (opts->spec_mode > (uint32_t)BE_SPEC_NGRAM) return BE_ERR_INVALID_ARG;
    if (opts->json_schema_mode > (uint32_t)BE_JSON_SCHEMA_TOOLS) return BE_ERR_INVALID_ARG;
    if (opts->tp_world_size < 1u || opts->tp_world_size > 4u || opts->tp_rank >= opts->tp_world_size) {
        return BE_ERR_INVALID_ARG;
    }
    if (opts->max_batch_size < 1u || opts->max_batch_size > 128u) return BE_ERR_INVALID_ARG;
    if (opts->engram_dio_align != 0u && opts->engram_dio_align != 512u && opts->engram_dio_align != 4096u) {
        return BE_ERR_INVALID_ARG;
    }
    if (opts->verify_tree_width == 0u || opts->verify_tree_width > 64u) return BE_ERR_INVALID_ARG;
    if (!isfinite(opts->temperature) || opts->temperature < 0.0f) return BE_ERR_INVALID_ARG;
    if (!isfinite(opts->top_p) || opts->top_p <= 0.0f || opts->top_p > 1.0f) return BE_ERR_INVALID_ARG;
    if (!isfinite(opts->min_p) || opts->min_p < 0.0f || opts->min_p > 1.0f) return BE_ERR_INVALID_ARG;
    if (!isfinite(opts->repeat_penalty) || opts->repeat_penalty < 1.0f) return BE_ERR_INVALID_ARG;
    if (opts->logprobs_top_k > 20u) return BE_ERR_INVALID_ARG;

    /* Advisory memory fields (expert_vram_mb, expert_ram_mb, ssd_cache_mb, ram_cache_mb, engram_ram_mb)
     * and Rule-0 adaptive draft_k_seed are NEVER rejected here. */
    return BE_OK;
}

#if defined(_WIN32)
#define BE_SPARK_LIB "bloodengine_cuda_spark.dll"
#else
#define BE_SPARK_LIB "libbloodengine_cuda_spark.so"
#endif

#if defined(__linux__) || defined(_WIN32)
#include "../../../native/cuda/spark/spark_roce.h"
#if defined(_WIN32)
#include "../../../native/include/win32/be_win32_dl.h"
#define BE_CUDA_DRIVER_LIB "nvcuda.dll"
#else
#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>
#define BE_CUDA_DRIVER_LIB "libcuda.so.1"
#endif

static int be_spark_exe_dir(char *buf, size_t cap) {
    if (!buf || cap < 2u) return 0;
#if defined(_WIN32)
    int n = be_win32_exe_path(buf, cap);
#else
    ssize_t n = readlink("/proc/self/exe", buf, cap - 1u);
#endif
    if (n <= 0 || (size_t)n >= cap) return 0;
    buf[n] = '\0';
    char *slash = strrchr(buf, '/');
    if (!slash) return 0;
    if (slash == buf) {
        buf[1] = '\0';
    } else {
        *slash = '\0';
    }
    return 1;
}

typedef int CUresult;
typedef int CUdevice;
typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGetCount)(int *);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuDeviceTotalMem_v2)(size_t *, CUdevice);
typedef CUresult (*fn_cuDeviceGetAttribute)(int *, int, CUdevice);

#define BE_CU_ATTR_MULTIPROCESSOR_COUNT 16
#define BE_CU_ATTR_CLOCK_RATE           13
#define BE_CU_ATTR_INTEGRATED           18
#define BE_CU_ATTR_COMPUTE_MAJOR        75
#define BE_CU_ATTR_COMPUTE_MINOR        76

typedef int32_t (*fn_be_cuda_rmsnorm)(
    const float *, size_t, const float *, size_t, float, float *, size_t, be_kernel_probe_t *);
typedef int32_t (*fn_be_cuda_verify_op)(uint32_t, be_kernel_probe_t *);
typedef int32_t (*fn_be_cuda_verify_quant)(uint32_t, uint32_t, uint32_t, be_kernel_probe_t *);
typedef int32_t (*fn_be_cuda_verify_dio)(const uint8_t *, size_t, uint64_t, be_kernel_probe_t *);
typedef int32_t (*fn_be_cuda_bench)(uint32_t, be_kernel_probe_t *);

/* Resolve the functions at runtime using the engine's public C types. */
typedef int32_t (*fn_be_roce_selftest_cluster)(
    const be_roce_config_t *, be_roce_stats_t *, be_roce_bench_point_t *, uint32_t, uint32_t *);
typedef int32_t (*fn_be_engine_load)(const be_engine_opts_t *, be_engine_t **, be_engine_info_t *);
typedef int32_t (*fn_be_engine_load_v2)(
    const be_spark_engine_opts_v2 *, const char *, be_engine_t **, be_engine_info_t *);
typedef void    (*fn_be_engine_free)(be_engine_t *);
typedef int32_t (*fn_be_engine_generate)(
    be_engine_t *, const int32_t *, uint32_t, uint32_t, int32_t, uint32_t, const char *,
    int32_t *, uint32_t *, be_gen_stats_t *);

static void *g_spark_lib = NULL;

static void *load_spark_lib(void) {
    if (g_spark_lib) return g_spark_lib;
    const char *env_path = getenv("BLOODENGINE_SPARK_SO");
    if (env_path && env_path[0] != '\0') {
        void *h = dlopen(env_path, RTLD_LAZY | RTLD_LOCAL);
        if (h) { g_spark_lib = h; return h; }
    }
    /* `serve` reads this variable too. It can name a Metal or Vulkan library, so check before keeping it. */
    env_path = getenv("BLOODENGINE_ENGINE_LIB");
    if (env_path && env_path[0] != '\0') {
        void *h = dlopen(env_path, RTLD_LAZY | RTLD_LOCAL);
        if (h && dlsym(h, "be_engine_load")) { g_spark_lib = h; return h; }
        if (h) dlclose(h);
    }
    char exe_dir[4096];
    if (be_spark_exe_dir(exe_dir, sizeof(exe_dir))) {
        static const char *kExeSuffixes[] = {
            BE_SPARK_LIB,
            "../lib/" BE_SPARK_LIB,
            "../lib/bloodengine/" BE_SPARK_LIB,
            "../native/cuda/build/" BE_SPARK_LIB,
        };
        char cand[4352];
        for (size_t i = 0; i < sizeof(kExeSuffixes) / sizeof(kExeSuffixes[0]); i++) {
            snprintf(cand, sizeof(cand), "%s/%s", exe_dir, kExeSuffixes[i]);
            void *h = dlopen(cand, RTLD_LAZY | RTLD_LOCAL);
            if (h) { g_spark_lib = h; return h; }
        }
    }
    const char *home = getenv("HOME");
    if (home && home[0] != '\0') {
        char user_cand[4352];
        snprintf(user_cand, sizeof(user_cand), "%s/.bloodengine/lib/" BE_SPARK_LIB, home);
        void *h = dlopen(user_cand, RTLD_LAZY | RTLD_LOCAL);
        if (h) { g_spark_lib = h; return h; }
    }
    const char *candidates[] = {
#if defined(_WIN32)
        "./bloodengine_cuda_spark.dll",
        "./build/bloodengine_cuda_spark.dll",
        "bloodengine_cuda_spark.dll",
        "./native/cuda/build/bloodengine_cuda_spark.dll",
        "../../native/cuda/build/bloodengine_cuda_spark.dll",
#else
        "./libbloodengine_cuda_spark.so",
        "./build/libbloodengine_cuda_spark.so",
        "/tmp/be_gate_build/libbloodengine_cuda_spark.so",
        "/usr/local/lib/libbloodengine_cuda_spark.so",
        "libbloodengine_cuda_spark.so",
        "./native/cuda/build/libbloodengine_cuda_spark.so",
        "../../native/cuda/build/libbloodengine_cuda_spark.so",
#endif
    };
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        void *h = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
        if (h) { g_spark_lib = h; return h; }
    }
    static int reported = 0;
    if (!reported) {
        reported = 1;
        fprintf(stderr, "Spark: " BE_SPARK_LIB " wasn't found; set BLOODENGINE_SPARK_SO or BLOODENGINE_ENGINE_LIB to its path\n");
    }
    return NULL;
}

static uint64_t host_ram_bytes(void) {
#if defined(_WIN32)
    return be_win32_host_ram_bytes();
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long psize = sysconf(_SC_PAGE_SIZE);
    if (pages <= 0 || psize <= 0) return 0;
    return (uint64_t)pages * (uint64_t)psize;
#endif
}

int32_t be_spark_probe(be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_CUDA_SPARK;

    void *lib = dlopen(BE_CUDA_DRIVER_LIB, RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return BE_ERR_UNAVAILABLE;

    fn_cuInit p_init = (fn_cuInit)dlsym(lib, "cuInit");
    fn_cuDeviceGetCount p_count = (fn_cuDeviceGetCount)dlsym(lib, "cuDeviceGetCount");
    fn_cuDeviceGet p_get = (fn_cuDeviceGet)dlsym(lib, "cuDeviceGet");
    fn_cuDeviceGetName p_name = (fn_cuDeviceGetName)dlsym(lib, "cuDeviceGetName");
    fn_cuDeviceTotalMem_v2 p_mem = (fn_cuDeviceTotalMem_v2)dlsym(lib, "cuDeviceTotalMem_v2");
    fn_cuDeviceGetAttribute p_attr = (fn_cuDeviceGetAttribute)dlsym(lib, "cuDeviceGetAttribute");

    if (!p_init || !p_count || !p_get || !p_name || !p_mem || !p_attr || p_init(0) != 0) {
        dlclose(lib);
        return BE_ERR_UNAVAILABLE;
    }
    int count = 0;
    if (p_count(&count) != 0 || count <= 0) { dlclose(lib); return BE_ERR_UNAVAILABLE; }
    CUdevice dev = 0;
    if (p_get(&dev, 0) != 0) { dlclose(lib); return BE_ERR_UNAVAILABLE; }

    int major = 0, minor = 0, sms = 0, integrated = 0, clk_khz = 0;
    size_t vram = 0;
    char dev_name[128];
    memset(dev_name, 0, sizeof(dev_name));
    p_name(dev_name, (int)sizeof(dev_name) - 1, dev);
    p_mem(&vram, dev);
    p_attr(&major, BE_CU_ATTR_COMPUTE_MAJOR, dev);
    p_attr(&minor, BE_CU_ATTR_COMPUTE_MINOR, dev);
    p_attr(&sms, BE_CU_ATTR_MULTIPROCESSOR_COUNT, dev);
    p_attr(&integrated, BE_CU_ATTR_INTEGRATED, dev);
    p_attr(&clk_khz, BE_CU_ATTR_CLOCK_RATE, dev);
    dlclose(lib);

    int is_spark = (major == 12 && minor == 1) || (major >= 12 && integrated && sms <= 64);
    out_info->available = is_spark ? 1u : 0u;
    out_info->device_count = (uint32_t)count;
    out_info->compute_major = (uint32_t)major;
    out_info->compute_minor = (uint32_t)minor;
    out_info->sm_or_core_count = (uint32_t)sms;
    out_info->unified_memory = integrated ? 1u : 0u;
    out_info->current_clock_mhz = (clk_khz > 0) ? (uint32_t)(clk_khz / 1000) : 0u;
    out_info->vram_bytes = (uint64_t)vram;
    out_info->host_ram_bytes = host_ram_bytes();

    size_t nlen = strlen(dev_name);
    if (nlen > sizeof(out_info->name) - 1) nlen = sizeof(out_info->name) - 1;
    memcpy(out_info->name, dev_name, nlen);
    out_info->name_len = (uint32_t)nlen;

    char arch_buf[64];
    int alen = snprintf(arch_buf, sizeof(arch_buf), "sm_%d%da", major, minor);
    if (alen > 0) {
        if ((size_t)alen > sizeof(out_info->arch) - 1) alen = (int)sizeof(out_info->arch) - 1;
        memcpy(out_info->arch, arch_buf, (size_t)alen);
        out_info->arch_len = (uint32_t)alen;
    }

    uint64_t feats = BE_FEAT_CUDA_GRAPHS | BE_FEAT_IO_URING_DIRECT;
    if (integrated) feats |= BE_FEAT_UNIFIED_MEMORY;
    if (major >= 12) feats |= BE_FEAT_BLACKWELL_FP4 | BE_FEAT_BLACKWELL_MXFP8 | BE_FEAT_ROCEV2_RDMA;
#if defined(_WIN32)
    feats &= ~(uint64_t)(BE_FEAT_IO_URING_DIRECT | BE_FEAT_ROCEV2_RDMA); /* Linux only */
#endif
    out_info->feature_flags = feats;
    return is_spark ? BE_OK : BE_ERR_UNAVAILABLE;
}

static int32_t set_unavail(be_kernel_probe_t *out_probe) {
    if (out_probe) {
        memset(out_probe, 0, sizeof(*out_probe));
        out_probe->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_rmsnorm_f32(
    const float *x, size_t x_len, const float *weight, size_t weight_len,
    float eps, float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    void *lib = load_spark_lib();
    if (!lib) return set_unavail(out_probe);
    fn_be_cuda_rmsnorm fn = (fn_be_cuda_rmsnorm)dlsym(lib, "be_cuda_spark_rmsnorm_f32");
    if (!fn) return set_unavail(out_probe);
    return fn(x, x_len, weight, weight_len, eps, out, out_len, out_probe);
}

int32_t be_spark_verify_op(uint32_t op_kind, be_kernel_probe_t *out_probe) {
    void *lib = load_spark_lib();
    if (!lib) return set_unavail(out_probe);
    fn_be_cuda_verify_op fn = (fn_be_cuda_verify_op)dlsym(lib, "be_cuda_spark_verify_op");
    if (!fn) return set_unavail(out_probe);
    return fn(op_kind, out_probe);
}

int32_t be_spark_verify_quant(uint32_t quant_kind, uint32_t rows, uint32_t cols, be_kernel_probe_t *out_probe) {
    void *lib = load_spark_lib();
    if (!lib) return set_unavail(out_probe);
    fn_be_cuda_verify_quant fn = (fn_be_cuda_verify_quant)dlsym(lib, "be_cuda_spark_verify_quant");
    if (!fn) return set_unavail(out_probe);
    return fn(quant_kind, rows, cols, out_probe);
}

int32_t be_spark_verify_dio_arena(
    const uint8_t *path, size_t path_len, uint64_t expected_fnv1a, be_kernel_probe_t *out_probe)
{
    void *lib = load_spark_lib();
    if (!lib) return set_unavail(out_probe);
    fn_be_cuda_verify_dio fn = (fn_be_cuda_verify_dio)dlsym(lib, "be_cuda_spark_verify_dio_arena");
    if (!fn) return set_unavail(out_probe);
    return fn(path, path_len, expected_fnv1a, out_probe);
}

int32_t be_spark_bench_roofline(uint32_t bench_kind, be_kernel_probe_t *out_probe) {
    void *lib = load_spark_lib();
    if (!lib) return set_unavail(out_probe);
    fn_be_cuda_bench fn = (fn_be_cuda_bench)dlsym(lib, "be_cuda_spark_bench_roofline");
    if (!fn) return set_unavail(out_probe);
    return fn(bench_kind, out_probe);
}

int32_t be_spark_roce_selftest(
    uint32_t rank,
    uint32_t world_size,
    const uint8_t *peer_host, size_t peer_host_len,
    uint32_t port,
    be_spark_roce_stats_t *out_stats)
{
    if (!out_stats) return BE_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));
    if (world_size < 2u || world_size > 4u || rank >= world_size || peer_host_len >= 256u) {
        out_stats->status = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    void *lib = load_spark_lib();
    if (!lib) { out_stats->status = BE_ERR_UNAVAILABLE; return BE_ERR_UNAVAILABLE; }
    fn_be_roce_selftest_cluster fn = (fn_be_roce_selftest_cluster)dlsym(lib, "be_roce_selftest_cluster");
    if (!fn) { out_stats->status = BE_ERR_UNAVAILABLE; return BE_ERR_UNAVAILABLE; }

    char peer_c[256];
    memset(peer_c, 0, sizeof(peer_c));
    if (peer_host && peer_host_len > 0) {
        memcpy(peer_c, peer_host, peer_host_len);
        peer_c[peer_host_len] = '\0';
    }
    be_roce_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.rank = rank;
    cfg.world_size = world_size;
    cfg.mtu_bytes = 4096u;
    cfg.enable_inline_rdma = 1u;
    cfg.bootstrap_port = port ? port : 29520u;
    cfg.peer_host = peer_c[0] ? peer_c : NULL;
    cfg.max_msg_bytes = 32ULL << 20;

    be_roce_stats_t st;
    memset(&st, 0, sizeof(st));
    int32_t rc = fn(&cfg, &st, NULL, 0u, NULL);
    out_stats->status = rc;
    out_stats->active_rails = st.active_rails;
    out_stats->negotiated_mtu = st.negotiated_mtu;
    out_stats->max_inline_bytes = st.max_inline_bytes;
    out_stats->small_ar_us = st.small_ar_us;
    out_stats->large_ar_gbps = st.large_ar_gbps;
    out_stats->mxfp8_rs_gbps = st.mxfp8_rs_gbps;
    out_stats->max_ulp_err = st.max_ulp_err;
    return rc;
}

int32_t be_spark_run_infer_cluster(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t weight_mode,
    uint32_t tp_rank,
    uint32_t tp_world_size,
    const uint8_t *peer_host, size_t peer_host_len,
    uint32_t roce_port,
    uint32_t enable_spec,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats)
{
    if (!out_stats) return BE_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));
    if (!model_path || model_path_len == 0 || model_path_len >= 1024 ||
        !prompt_ids || prompt_len == 0 || (!peer_host && peer_host_len > 0) ||
        peer_host_len >= 256u || (!out_tokens && out_cap > 0)) {
        out_stats->status = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    void *lib = load_spark_lib();
    if (!lib) { out_stats->status = BE_ERR_UNAVAILABLE; return BE_ERR_UNAVAILABLE; }
    fn_be_engine_load p_load = (fn_be_engine_load)dlsym(lib, "be_engine_load");
    fn_be_engine_free p_free = (fn_be_engine_free)dlsym(lib, "be_engine_free");
    fn_be_engine_generate p_gen = (fn_be_engine_generate)dlsym(lib, "be_engine_generate");
    if (!p_load || !p_free || !p_gen) { out_stats->status = BE_ERR_UNAVAILABLE; return BE_ERR_UNAVAILABLE; }

    char path_c[1024];
    memcpy(path_c, model_path, model_path_len);
    path_c[model_path_len] = '\0';

    char peer_c[256];
    memset(peer_c, 0, sizeof(peer_c));
    if (peer_host && peer_host_len > 0) {
        memcpy(peer_c, peer_host, peer_host_len);
        peer_c[peer_host_len] = '\0';
    }

    be_engine_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.struct_size = (uint32_t)sizeof(opts);
    opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
    opts.model_path = path_c;
    opts.kv_mode = kv_mode;
    opts.weight_mode = weight_mode;
    size_t min_seq = prompt_len + (size_t)max_new_tokens + 64u;
    if (min_seq < 2048u) min_seq = 2048u;
    if (min_seq > (size_t)UINT32_MAX) min_seq = (size_t)UINT32_MAX;
    opts.max_seq_len = (uint32_t)min_seq;
    opts.max_batch_size = 1;
    opts.use_cuda_graph = 1;
    opts.use_direct_io = 1;
    opts.tp_world_size = (tp_world_size >= 1u && tp_world_size <= 4u) ? tp_world_size : 1u;
    opts.tp_rank = (tp_rank < opts.tp_world_size) ? tp_rank : 0u;
    opts.roce_port = roce_port ? roce_port : 29520u;
    opts.roce_peer_host = peer_c[0] ? peer_c : NULL;

    be_engine_t *eng = NULL;
    be_engine_info_t info;
    memset(&info, 0, sizeof(info));
    int32_t rc = p_load(&opts, &eng, &info);
    if (rc != BE_OK || !eng) { out_stats->status = rc; return rc; }

    uint32_t req_gen = max_new_tokens;
    if ((size_t)req_gen > out_cap) req_gen = (uint32_t)out_cap;
    uint32_t got_len = 0;
    be_gen_stats_t gstats;
    memset(&gstats, 0, sizeof(gstats));
    rc = p_gen(eng, prompt_ids, (uint32_t)prompt_len, req_gen, BE_EOS_FROM_CONFIG,
               enable_spec, NULL, out_tokens, &got_len, &gstats);
    p_free(eng);

    out_stats->status = rc;
    out_stats->num_layers = info.num_layers;
    out_stats->hidden_size = info.hidden_size;
    out_stats->generated_tokens = got_len;
    out_stats->weight_bytes = info.weight_bytes;
    out_stats->kv_bytes = info.kv_bytes;
    out_stats->load_ms = info.load_ms;
    out_stats->ttft_ms = gstats.ttft_ms;
    out_stats->decode_tok_s = gstats.decode_tok_s;
    out_stats->page_cache_delta_mb = info.page_cache_delta_mb;
    return rc;
}

int32_t be_spark_run_infer(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t weight_mode,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats)
{
    return be_spark_run_infer_cluster(
        model_path, model_path_len, prompt_ids, prompt_len, max_new_tokens,
        kv_mode, weight_mode, 0u, 1u, NULL, 0u, 29520u, 0u, out_tokens, out_cap, out_stats);
}

static void copy_c_field(char *dst, size_t dst_cap, const uint8_t *src, uint32_t len) {
    memset(dst, 0, dst_cap);
    if (!src || len == 0u || dst_cap == 0u) return;
    size_t n = (size_t)len;
    if (n >= dst_cap) n = dst_cap - 1u;
    memcpy(dst, src, n);
    dst[n] = '\0';
}

int32_t be_spark_run_infer_v2(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    const be_spark_engine_opts_v2 *opts_v2,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats)
{
    if (!out_stats) return BE_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));

    int32_t vrc = be_spark_validate_opts_v2(opts_v2);
    if (vrc != BE_OK) {
        out_stats->status = vrc;
        return vrc;
    }
    if (!model_path || model_path_len == 0 || model_path_len >= 1024 ||
        !prompt_ids || prompt_len == 0 || (!out_tokens && out_cap > 0)) {
        out_stats->status = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    void *lib = load_spark_lib();
    if (!lib) { out_stats->status = BE_ERR_UNAVAILABLE; return BE_ERR_UNAVAILABLE; }
    fn_be_engine_load_v2 p_load_v2 = (fn_be_engine_load_v2)dlsym(lib, "be_engine_load_v2");
    fn_be_engine_load p_load = (fn_be_engine_load)dlsym(lib, "be_engine_load");
    fn_be_engine_free p_free = (fn_be_engine_free)dlsym(lib, "be_engine_free");
    fn_be_engine_generate p_gen = (fn_be_engine_generate)dlsym(lib, "be_engine_generate");
    if ((!p_load_v2 && !p_load) || !p_free || !p_gen) {
        out_stats->status = BE_ERR_UNAVAILABLE;
        return BE_ERR_UNAVAILABLE;
    }

    char path_c[1024];
    memcpy(path_c, model_path, model_path_len);
    path_c[model_path_len] = '\0';

    be_engine_t *eng = NULL;
    be_engine_info_t info;
    memset(&info, 0, sizeof(info));
    int32_t rc = BE_ERR_UNAVAILABLE;

    if (p_load_v2) {
        rc = p_load_v2(opts_v2, path_c, &eng, &info);
    } else {
        char peer_c[BE_SPARK_PEER_CAP];
        char ssd_c[BE_SPARK_PATH_CAP];
        char draft_c[BE_SPARK_PATH_CAP];
        char engram_c[BE_SPARK_PATH_CAP];
        copy_c_field(peer_c, sizeof(peer_c), opts_v2->peer_addr, opts_v2->peer_addr_len);
        copy_c_field(ssd_c, sizeof(ssd_c), opts_v2->ssd_cache_dir, opts_v2->ssd_cache_dir_len);
        copy_c_field(draft_c, sizeof(draft_c), opts_v2->draft_dir, opts_v2->draft_dir_len);
        copy_c_field(engram_c, sizeof(engram_c), opts_v2->engram_dir, opts_v2->engram_dir_len);

        be_engine_opts_t opts;
        memset(&opts, 0, sizeof(opts));
        opts.struct_size = (uint32_t)sizeof(opts);
        opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
        opts.model_path = path_c;
        if (opts_v2->kv_mode == (uint32_t)BE_KV_V2_BF16) {
            opts.kv_mode = BE_KV_BF16;
        } else if (opts_v2->kv_mode == (uint32_t)BE_KV_V2_Q4) {
            opts.kv_mode = BE_KV_TQ4;
        } else {
            opts.kv_mode = BE_KV_FP8_DEFAULT;
        }
        opts.weight_mode = (opts_v2->weight_mode == 1u) ? BE_WEIGHT_BF12 : BE_WEIGHT_NATIVE;
        size_t req_seq = prompt_len + (size_t)max_new_tokens + 64u;
        size_t base_seq = (opts_v2->max_context > 0u) ? (size_t)opts_v2->max_context : 2048u;
        if (req_seq < base_seq) req_seq = base_seq;
        if (req_seq > (size_t)UINT32_MAX) req_seq = (size_t)UINT32_MAX;
        opts.max_seq_len = (uint32_t)req_seq;
        opts.max_batch_size = (opts_v2->max_batch_size <= 128u) ? opts_v2->max_batch_size : 128u;
        opts.use_cuda_graph = opts_v2->use_cuda_graph ? 1u : 0u;
        opts.use_direct_io = opts_v2->use_direct_io ? 1u : 0u;
        opts.tp_world_size = opts_v2->tp_world_size;
        opts.tp_rank = opts_v2->tp_rank;
        opts.roce_port = opts_v2->port ? opts_v2->port : 29520u;
        opts.roce_peer_host = peer_c[0] ? peer_c : NULL;
        opts.load_vision = opts_v2->load_vision ? 1u : 0u;
        opts.ssd_cache_dir = ssd_c[0] ? ssd_c : NULL;
        opts.ssd_cache_mb = opts_v2->ssd_cache_mb;
        opts.profile_ms = opts_v2->profile_ms ? 1u : 0u;
        opts.draft_path = draft_c[0] ? draft_c : NULL;
        opts.draft_k = opts_v2->draft_k_seed;
        opts.engram_dir = engram_c[0] ? engram_c : NULL;

        rc = p_load(&opts, &eng, &info);
    }

    if (rc != BE_OK || !eng) { out_stats->status = rc; return rc; }

    uint32_t req_gen = max_new_tokens;
    if ((size_t)req_gen > out_cap) req_gen = (uint32_t)out_cap;
    uint32_t got_len = 0;
    be_gen_stats_t gstats;
    memset(&gstats, 0, sizeof(gstats));
    uint32_t enable_spec = (opts_v2->spec_mode != (uint32_t)BE_SPEC_OFF) ? 1u : 0u;
    rc = p_gen(eng, prompt_ids, (uint32_t)prompt_len, req_gen, BE_EOS_FROM_CONFIG,
               enable_spec, NULL, out_tokens, &got_len, &gstats);
    p_free(eng);

    out_stats->status = rc;
    out_stats->num_layers = info.num_layers;
    out_stats->hidden_size = info.hidden_size;
    out_stats->generated_tokens = got_len;
    out_stats->weight_bytes = info.weight_bytes;
    out_stats->kv_bytes = info.kv_bytes;
    out_stats->load_ms = info.load_ms;
    out_stats->ttft_ms = gstats.ttft_ms;
    out_stats->decode_tok_s = gstats.decode_tok_s;
    out_stats->page_cache_delta_mb = info.page_cache_delta_mb;
    return rc;
}

#else

static int32_t set_unavail(be_kernel_probe_t *out_probe) {
    if (out_probe) {
        memset(out_probe, 0, sizeof(*out_probe));
        out_probe->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_probe(be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_CUDA_SPARK;
    out_info->available = 0;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_rmsnorm_f32(
    const float *x, size_t x_len, const float *weight, size_t weight_len,
    float eps, float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    (void)x; (void)x_len; (void)weight; (void)weight_len; (void)eps; (void)out; (void)out_len;
    return set_unavail(out_probe);
}

int32_t be_spark_verify_op(uint32_t op_kind, be_kernel_probe_t *out_probe) {
    (void)op_kind; return set_unavail(out_probe);
}

int32_t be_spark_verify_quant(uint32_t quant_kind, uint32_t rows, uint32_t cols, be_kernel_probe_t *out_probe) {
    (void)quant_kind; (void)rows; (void)cols; return set_unavail(out_probe);
}

int32_t be_spark_verify_dio_arena(
    const uint8_t *path, size_t path_len, uint64_t expected_fnv1a, be_kernel_probe_t *out_probe)
{
    (void)path; (void)path_len; (void)expected_fnv1a; return set_unavail(out_probe);
}

int32_t be_spark_bench_roofline(uint32_t bench_kind, be_kernel_probe_t *out_probe) {
    (void)bench_kind; return set_unavail(out_probe);
}

int32_t be_spark_roce_selftest(
    uint32_t rank,
    uint32_t world_size,
    const uint8_t *peer_host, size_t peer_host_len,
    uint32_t port,
    be_spark_roce_stats_t *out_stats)
{
    (void)rank; (void)world_size; (void)peer_host; (void)peer_host_len; (void)port;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_run_infer_cluster(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t weight_mode,
    uint32_t tp_rank,
    uint32_t tp_world_size,
    const uint8_t *peer_host, size_t peer_host_len,
    uint32_t roce_port,
    uint32_t enable_spec,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats)
{
    (void)model_path; (void)model_path_len; (void)prompt_ids; (void)prompt_len;
    (void)max_new_tokens; (void)kv_mode; (void)weight_mode;
    (void)tp_rank; (void)tp_world_size; (void)peer_host; (void)peer_host_len;
    (void)roce_port; (void)enable_spec; (void)out_tokens; (void)out_cap;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_run_infer(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    uint32_t kv_mode,
    uint32_t weight_mode,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats)
{
    (void)model_path; (void)model_path_len; (void)prompt_ids; (void)prompt_len;
    (void)max_new_tokens; (void)kv_mode; (void)weight_mode; (void)out_tokens; (void)out_cap;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_run_infer_v2(
    const uint8_t *model_path, size_t model_path_len,
    const int32_t *prompt_ids, size_t prompt_len,
    uint32_t max_new_tokens,
    const be_spark_engine_opts_v2 *opts_v2,
    int32_t *out_tokens, size_t out_cap,
    be_spark_infer_stats_t *out_stats)
{
    (void)max_new_tokens;
    if (!out_stats) return BE_ERR_INVALID_ARG;
    memset(out_stats, 0, sizeof(*out_stats));

    int32_t vrc = be_spark_validate_opts_v2(opts_v2);
    if (vrc != BE_OK) {
        out_stats->status = vrc;
        return vrc;
    }
    if (!model_path || model_path_len == 0 || model_path_len >= 1024 ||
        !prompt_ids || prompt_len == 0 || (!out_tokens && out_cap > 0)) {
        out_stats->status = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    out_stats->status = BE_ERR_UNAVAILABLE;
    return BE_ERR_UNAVAILABLE;
}

#endif

/* ============================================================================
 * Live C ABI v2 Dynamic-Dispatch dlopen Bridge for CUDA Spark (Linux, macOS & Windows)
 * ============================================================================ */

#if defined(__linux__) || defined(__APPLE__) || defined(_WIN32)
#if !defined(_WIN32) /* be_win32_dl.h above has these calls for Windows */
#include <dlfcn.h>
#include <pthread.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/task_info.h>
#endif

typedef uint32_t (*fn_spark_v2_abi_version)(void);
typedef int32_t  (*fn_spark_v2_create)(uint32_t, const char *, uint32_t, uint32_t, be_engine_v2_t **);
typedef int32_t  (*fn_spark_v2_create_configured)(uint32_t, const be_runtime_config_v2_t *, be_engine_v2_t **);
typedef void     (*fn_spark_v2_destroy)(be_engine_v2_t *);
typedef int32_t  (*fn_spark_v2_prefill_ids)(
    be_engine_v2_t *, uint64_t, const int32_t *, uint32_t, int32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_spark_v2_decode_next)(
    be_engine_v2_t *, uint64_t, int32_t, float, float, uint32_t, uint64_t,
    int32_t *, uint32_t, be_session_step_out_v2_t *);
typedef int32_t  (*fn_spark_v2_save_prefix_ssd)(
    be_engine_v2_t *, uint64_t, const char *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_spark_v2_load_prefix_ssd)(
    be_engine_v2_t *, uint64_t, const char *, uint32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_spark_v2_reset_session)(be_engine_v2_t *, uint64_t);
typedef int32_t  (*fn_spark_v2_eval_logits)(
    be_engine_v2_t *, uint64_t, int32_t, float *, uint32_t, uint32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_spark_v2_decode_batch_v2)(
    be_engine_v2_t *, uint32_t, const uint64_t *, const int32_t *, int32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_spark_v2_decode_batch_sampled_v2)(
    be_engine_v2_t *, uint32_t, const uint64_t *, const int32_t *, const BeSampleParams *, int32_t *, be_session_step_out_v2_t *);
typedef BeStatus (*fn_spark_v2_decode_next_logprobs)(
    BeEngineV2 *, int32_t, const BeSampleParams *, uint32_t, int32_t *, float *, BeTopLogprob *, uint32_t *);
typedef uint64_t (*fn_spark_v2_phys_footprint)(void);

typedef struct BeSparkV2Api {
    void *so_handle;
    char loaded_path[4096];
    fn_spark_v2_abi_version abi_version;
    fn_spark_v2_create create;
    fn_spark_v2_create_configured create_configured;
    fn_spark_v2_destroy destroy;
    fn_spark_v2_prefill_ids prefill_ids;
    fn_spark_v2_decode_next decode_next;
    fn_spark_v2_save_prefix_ssd save_prefix_ssd;
    fn_spark_v2_load_prefix_ssd load_prefix_ssd;
    fn_spark_v2_reset_session reset_session;
    fn_spark_v2_eval_logits eval_logits;
    fn_spark_v2_decode_batch_v2 decode_batch_v2;
    fn_spark_v2_decode_batch_sampled_v2 decode_batch_sampled_v2;
    fn_spark_v2_decode_next_logprobs decode_next_logprobs;
    fn_spark_v2_phys_footprint phys_footprint;
} BeSparkV2Api;

#define BE_SPARK_V2_MAX_HANDLES 64u

typedef struct BeSparkV2HandleSlot {
    uint64_t id;
    be_engine_v2_t *engine;
} BeSparkV2HandleSlot;

static pthread_mutex_t g_spark_v2_lock = PTHREAD_MUTEX_INITIALIZER;
static BeSparkV2Api g_spark_v2_api;
static BeSparkV2HandleSlot g_spark_v2_handles[BE_SPARK_V2_MAX_HANDLES];
static uint64_t g_spark_v2_next_handle_id = 1ULL;

static uint64_t spark_v2_local_phys_footprint_bytes(void) {
#if defined(__linux__)
    FILE *fp = fopen("/proc/self/statm", "r");
    if (!fp) return 0ULL;
    unsigned long long size_pages = 0ULL;
    unsigned long long resident_pages = 0ULL;
    int n = fscanf(fp, "%llu %llu", &size_pages, &resident_pages);
    fclose(fp);
    if (n != 2) return 0ULL;
    long page_sz = sysconf(_SC_PAGESIZE);
    if (page_sz <= 0) return 0ULL;
    return (uint64_t)resident_pages * (uint64_t)page_sz;
#elif defined(__APPLE__)
    task_vm_info_data_t vm_info;
    memset(&vm_info, 0, sizeof(vm_info));
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count) != KERN_SUCCESS) {
        return 0ULL;
    }
    return (uint64_t)vm_info.phys_footprint;
#elif defined(_WIN32)
    return be_win32_process_rss_bytes();
#else
    return 0ULL;
#endif
}

static int32_t try_bind_spark_v2_so_locked(const char *path) {
    if (!path || path[0] == '\0') return BE_ERR_INVALID_ARG;
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (!h) return BE_ERR_UNAVAILABLE;

    fn_spark_v2_abi_version p_abi = (fn_spark_v2_abi_version)dlsym(h, "be_engine_v2_abi_version");
    if (p_abi && p_abi() != BLOODENGINE_ABI_V2) {
        dlclose(h);
        return BE_ERR_ABI_MISMATCH;
    }

    fn_spark_v2_create p_create = (fn_spark_v2_create)dlsym(h, "be_engine_v2_create");
    fn_spark_v2_create_configured p_create_cfg =
        (fn_spark_v2_create_configured)dlsym(h, "be_engine_v2_create_configured");
    fn_spark_v2_destroy p_destroy = (fn_spark_v2_destroy)dlsym(h, "be_engine_v2_destroy");
    if ((!p_create && !p_create_cfg) || !p_destroy) {
        dlclose(h);
        return BE_ERR_ABI_MISMATCH;
    }

    g_spark_v2_api.so_handle = h;
    snprintf(g_spark_v2_api.loaded_path, sizeof(g_spark_v2_api.loaded_path), "%s", path);
    g_spark_v2_api.abi_version = p_abi;
    g_spark_v2_api.create = p_create;
    g_spark_v2_api.create_configured = p_create_cfg;
    g_spark_v2_api.destroy = p_destroy;
    g_spark_v2_api.prefill_ids = (fn_spark_v2_prefill_ids)dlsym(h, "be_engine_v2_prefill_ids");
    g_spark_v2_api.decode_next = (fn_spark_v2_decode_next)dlsym(h, "be_engine_v2_decode_next");
    g_spark_v2_api.save_prefix_ssd =
        (fn_spark_v2_save_prefix_ssd)dlsym(h, "be_engine_v2_save_prefix_ssd");
    g_spark_v2_api.load_prefix_ssd =
        (fn_spark_v2_load_prefix_ssd)dlsym(h, "be_engine_v2_load_prefix_ssd");
    g_spark_v2_api.reset_session =
        (fn_spark_v2_reset_session)dlsym(h, "be_engine_v2_reset_session");
    g_spark_v2_api.eval_logits =
        (fn_spark_v2_eval_logits)dlsym(h, "be_engine_v2_eval_logits");
    g_spark_v2_api.decode_batch_v2 =
        (fn_spark_v2_decode_batch_v2)dlsym(h, "be_engine_v2_decode_batch_v2");
    g_spark_v2_api.decode_batch_sampled_v2 =
        (fn_spark_v2_decode_batch_sampled_v2)dlsym(h, "be_engine_v2_decode_batch_sampled_v2");
    g_spark_v2_api.decode_next_logprobs =
        (fn_spark_v2_decode_next_logprobs)dlsym(h, "be_engine_v2_decode_next_logprobs");
    g_spark_v2_api.phys_footprint =
        (fn_spark_v2_phys_footprint)dlsym(h, "be_process_phys_footprint_bytes");
    return BE_OK;
}

int32_t be_spark_v2_load_so(const char *explicit_path) {
    pthread_mutex_lock(&g_spark_v2_lock);

    /* 1. Explicit path override (if non-empty) */
    if (explicit_path && explicit_path[0] != '\0') {
        if (g_spark_v2_api.so_handle && strcmp(g_spark_v2_api.loaded_path, explicit_path) == 0) {
            pthread_mutex_unlock(&g_spark_v2_lock);
            return BE_OK;
        }
        int32_t rc = try_bind_spark_v2_so_locked(explicit_path);
        pthread_mutex_unlock(&g_spark_v2_lock);
        return rc;
    }

    /* 2. Environment override $BLOODENGINE_SPARK_SO */
    const char *env_path = getenv("BLOODENGINE_SPARK_SO");
    if (env_path && env_path[0] != '\0') {
        if (g_spark_v2_api.so_handle && strcmp(g_spark_v2_api.loaded_path, env_path) == 0) {
            pthread_mutex_unlock(&g_spark_v2_lock);
            return BE_OK;
        }
        if (try_bind_spark_v2_so_locked(env_path) == BE_OK) {
            pthread_mutex_unlock(&g_spark_v2_lock);
            return BE_OK;
        }
    }

    if (g_spark_v2_api.so_handle) {
        pthread_mutex_unlock(&g_spark_v2_lock);
        return BE_OK;
    }

    /* 3. Executable-relative and user-install locations (~/.bloodengine/lib, Homebrew, PyPI, npm) */
#if defined(__linux__) || defined(_WIN32)
    char exe_dir[4096];
    if (be_spark_exe_dir(exe_dir, sizeof(exe_dir))) {
        static const char *kExeSuffixes[] = {
            BE_SPARK_LIB,
            "../lib/" BE_SPARK_LIB,
            "../lib/bloodengine/" BE_SPARK_LIB,
            "../native/cuda/build/" BE_SPARK_LIB,
            "../build/" BE_SPARK_LIB,
        };
        char cand[4352];
        for (size_t i = 0; i < sizeof(kExeSuffixes) / sizeof(kExeSuffixes[0]); i++) {
            snprintf(cand, sizeof(cand), "%s/%s", exe_dir, kExeSuffixes[i]);
            if (try_bind_spark_v2_so_locked(cand) == BE_OK) {
                pthread_mutex_unlock(&g_spark_v2_lock);
                return BE_OK;
            }
        }
    }
#endif
    const char *be_home = getenv("BLOODENGINE_HOME");
    if (be_home && be_home[0] != '\0') {
        char home_cand[4352];
        snprintf(home_cand, sizeof(home_cand), "%s/lib/" BE_SPARK_LIB, be_home);
        if (try_bind_spark_v2_so_locked(home_cand) == BE_OK) {
            pthread_mutex_unlock(&g_spark_v2_lock);
            return BE_OK;
        }
    }
    const char *home = getenv("HOME");
    if (home && home[0] != '\0') {
        char user_cand[4352];
        snprintf(user_cand, sizeof(user_cand), "%s/.bloodengine/lib/" BE_SPARK_LIB, home);
        if (try_bind_spark_v2_so_locked(user_cand) == BE_OK) {
            pthread_mutex_unlock(&g_spark_v2_lock);
            return BE_OK;
        }
    }

    /* 4. Standard search locations for libbloodengine_cuda_spark.so */
    static const char *kFallbackPaths[] = {
#if defined(_WIN32)
        "./bloodengine_cuda_spark.dll",
        "./build/bloodengine_cuda_spark.dll",
        "bloodengine_cuda_spark.dll",
        "./native/cuda/build/bloodengine_cuda_spark.dll",
#else
        "./libbloodengine_cuda_spark.so",
        "./build/libbloodengine_cuda_spark.so",
        "/tmp/be_gate_build/libbloodengine_cuda_spark.so",
        "/usr/local/lib/libbloodengine_cuda_spark.so",
        "libbloodengine_cuda_spark.so",
        "./native/cuda/build/libbloodengine_cuda_spark.so",
#endif
    };
    for (size_t i = 0; i < sizeof(kFallbackPaths) / sizeof(kFallbackPaths[0]); i++) {
        if (try_bind_spark_v2_so_locked(kFallbackPaths[i]) == BE_OK) {
            pthread_mutex_unlock(&g_spark_v2_lock);
            return BE_OK;
        }
    }

    pthread_mutex_unlock(&g_spark_v2_lock);
    return BE_ERR_UNAVAILABLE;
}

uint32_t be_spark_v2_is_loaded(void) {
    pthread_mutex_lock(&g_spark_v2_lock);
    uint32_t loaded = (g_spark_v2_api.so_handle != NULL) ? 1u : 0u;
    pthread_mutex_unlock(&g_spark_v2_lock);
    return loaded;
}

static be_engine_v2_t *lookup_spark_v2_handle_locked(uint64_t handle) {
    if (handle == 0ULL) return NULL;
    for (uint32_t i = 0; i < BE_SPARK_V2_MAX_HANDLES; i++) {
        if (g_spark_v2_handles[i].id == handle) {
            return g_spark_v2_handles[i].engine;
        }
    }
    return NULL;
}

uint64_t be_spark_v2_phys_footprint_bytes(void) {
    pthread_mutex_lock(&g_spark_v2_lock);
    fn_spark_v2_phys_footprint fn = g_spark_v2_api.phys_footprint;
    pthread_mutex_unlock(&g_spark_v2_lock);
    if (fn) {
        uint64_t v = fn();
        if (v > 0ULL) return v;
    }
    return spark_v2_local_phys_footprint_bytes();
}

uint64_t be_spark_v2_create_configured(
    const be_runtime_config_v2_t *cfg,
    const char *model_dir,
    const char *draft_dir,
    const char *prefix_cache_dir,
    const char *expert_ssd_dir,
    const char *engram_dir,
    const char *peer_host)
{
    if (!be_spark_v2_is_loaded()) {
        if (be_spark_v2_load_so(NULL) != BE_OK) return 0ULL;
    }

    be_runtime_config_v2_t local_cfg;
    if (cfg) {
        local_cfg = *cfg;
    } else {
        memset(&local_cfg, 0, sizeof(local_cfg));
    }
    local_cfg.abi_version = BLOODENGINE_ABI_V2;
    if (model_dir && model_dir[0] != '\0') local_cfg.model_dir_ptr = (uint64_t)(uintptr_t)model_dir;
    if (draft_dir && draft_dir[0] != '\0') local_cfg.draft_dir_ptr = (uint64_t)(uintptr_t)draft_dir;
    if (prefix_cache_dir && prefix_cache_dir[0] != '\0') {
        local_cfg.prefix_cache_dir_ptr = (uint64_t)(uintptr_t)prefix_cache_dir;
    }
    if (expert_ssd_dir && expert_ssd_dir[0] != '\0') {
        local_cfg.expert_ssd_dir_ptr = (uint64_t)(uintptr_t)expert_ssd_dir;
    }
    if (engram_dir && engram_dir[0] != '\0') local_cfg.engram_dir_ptr = (uint64_t)(uintptr_t)engram_dir;
    if (peer_host && peer_host[0] != '\0') local_cfg.reserved_ptrs[0] = (uint64_t)(uintptr_t)peer_host;

    pthread_mutex_lock(&g_spark_v2_lock);
    fn_spark_v2_create_configured p_create_cfg = g_spark_v2_api.create_configured;
    fn_spark_v2_create p_create = g_spark_v2_api.create;
    fn_spark_v2_destroy p_destroy = g_spark_v2_api.destroy;
    pthread_mutex_unlock(&g_spark_v2_lock);

    be_engine_v2_t *eng = NULL;
    int32_t rc = BE_ERR_UNAVAILABLE;
    if (p_create_cfg) {
        rc = p_create_cfg(BE_BACKEND_CUDA_SPARK, &local_cfg, &eng);
    } else if (p_create) {
        const char *mdir =
            (local_cfg.model_dir_ptr != 0ULL) ? (const char *)(uintptr_t)local_cfg.model_dir_ptr : "";
        rc = p_create(BE_BACKEND_CUDA_SPARK, mdir, local_cfg.max_context, local_cfg.max_batch, &eng);
    }
    if (rc != BE_OK || !eng) return 0ULL;

    pthread_mutex_lock(&g_spark_v2_lock);
    uint64_t assigned = 0ULL;
    for (uint32_t i = 0; i < BE_SPARK_V2_MAX_HANDLES; i++) {
        if (g_spark_v2_handles[i].id == 0ULL) {
            assigned = g_spark_v2_next_handle_id++;
            if (assigned == 0ULL) assigned = g_spark_v2_next_handle_id++;
            g_spark_v2_handles[i].id = assigned;
            g_spark_v2_handles[i].engine = eng;
            break;
        }
    }
    pthread_mutex_unlock(&g_spark_v2_lock);

    if (assigned == 0ULL) {
        if (p_destroy) p_destroy(eng);
        return 0ULL;
    }
    return assigned;
}

void be_spark_v2_destroy(uint64_t handle) {
    if (handle == 0ULL) return;
    be_engine_v2_t *eng = NULL;
    fn_spark_v2_destroy p_destroy = NULL;

    pthread_mutex_lock(&g_spark_v2_lock);
    p_destroy = g_spark_v2_api.destroy;
    for (uint32_t i = 0; i < BE_SPARK_V2_MAX_HANDLES; i++) {
        if (g_spark_v2_handles[i].id == handle) {
            eng = g_spark_v2_handles[i].engine;
            g_spark_v2_handles[i].id = 0ULL;
            g_spark_v2_handles[i].engine = NULL;
            break;
        }
    }
    pthread_mutex_unlock(&g_spark_v2_lock);

    if (eng && p_destroy) {
        p_destroy(eng);
    }
}

int32_t be_spark_v2_prefill_ids(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    int32_t *out_tok,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!ids || n == 0u || !out_tok) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_spark_v2_lock);
    be_engine_v2_t *eng = lookup_spark_v2_handle_locked(handle);
    fn_spark_v2_prefill_ids fn = g_spark_v2_api.prefill_ids;
    pthread_mutex_unlock(&g_spark_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;

    int32_t rc = fn(eng, session_id, ids, n, out_tok, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_spark_v2_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_spark_v2_decode_next(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!out_toks || max_out == 0u) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_spark_v2_lock);
    be_engine_v2_t *eng = lookup_spark_v2_handle_locked(handle);
    fn_spark_v2_decode_next fn = g_spark_v2_api.decode_next;
    pthread_mutex_unlock(&g_spark_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;

    int32_t rc = fn(eng, session_id, last_tok, temp, top_p, top_k, seed, out_toks, max_out, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_spark_v2_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_spark_v2_save_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!cache_key_hex || cache_key_hex[0] == '\0') return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_spark_v2_lock);
    be_engine_v2_t *eng = lookup_spark_v2_handle_locked(handle);
    fn_spark_v2_save_prefix_ssd fn = g_spark_v2_api.save_prefix_ssd;
    pthread_mutex_unlock(&g_spark_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;

    int32_t rc = fn(eng, session_id, cache_key_hex, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_spark_v2_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_spark_v2_load_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (out_restored_tokens) *out_restored_tokens = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!cache_key_hex || cache_key_hex[0] == '\0' || !out_restored_tokens) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_spark_v2_lock);
    be_engine_v2_t *eng = lookup_spark_v2_handle_locked(handle);
    fn_spark_v2_load_prefix_ssd fn = g_spark_v2_api.load_prefix_ssd;
    pthread_mutex_unlock(&g_spark_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;

    int32_t rc = fn(eng, session_id, cache_key_hex, out_restored_tokens, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_spark_v2_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_spark_v2_reset_session(uint64_t handle, uint64_t session_id) {
    pthread_mutex_lock(&g_spark_v2_lock);
    be_engine_v2_t *eng = lookup_spark_v2_handle_locked(handle);
    fn_spark_v2_reset_session fn = g_spark_v2_api.reset_session;
    pthread_mutex_unlock(&g_spark_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNAVAILABLE;
    return fn(eng, session_id);
}

int32_t be_spark_v2_eval_logits(
    uint64_t handle,
    uint64_t session_id,
    int32_t token_id,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats)
{
    if (out_vocab_len) *out_vocab_len = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!out_logits_f32 || vocab_cap == 0u || !out_vocab_len) return BE_ERR_INVALID_ARG;

    pthread_mutex_lock(&g_spark_v2_lock);
    be_engine_v2_t *eng = lookup_spark_v2_handle_locked(handle);
    fn_spark_v2_eval_logits fn = g_spark_v2_api.eval_logits;
    pthread_mutex_unlock(&g_spark_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNSUPPORTED;

    int32_t rc = fn(eng, session_id, token_id, out_logits_f32, vocab_cap, out_vocab_len, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_spark_v2_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_spark_v2_decode_batch_v2(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (slot_count == 0u || slot_count > 64u || !session_ids || !last_tokens || !out_tokens) {
        return BE_ERR_INVALID_ARG;
    }

    pthread_mutex_lock(&g_spark_v2_lock);
    be_engine_v2_t *eng = lookup_spark_v2_handle_locked(handle);
    fn_spark_v2_decode_batch_v2 fn = g_spark_v2_api.decode_batch_v2;
    pthread_mutex_unlock(&g_spark_v2_lock);

    if (!eng) return BE_ERR_INVALID_ARG;
    if (!fn) return BE_ERR_UNSUPPORTED;

    int32_t rc = fn(eng, slot_count, session_ids, last_tokens, out_tokens, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_spark_v2_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_spark_v2_decode_batch_sampled_v2(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const BeSampleParams *slot_params,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (slot_count == 0u || slot_count > 64u || !session_ids || !last_tokens ||
        !slot_params || !out_tokens) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    for (uint32_t i = 0u; i < slot_count; ++i) {
        uint32_t hdr_size = 0u;
        uint32_t hdr_ver = 0u;
        const uint8_t *raw = (const uint8_t *)&slot_params[i];
        memcpy(&hdr_size, raw, sizeof(hdr_size));
        memcpy(&hdr_ver, raw + sizeof(hdr_size), sizeof(hdr_ver));
        if ((hdr_size != 0u || hdr_ver != 0u) &&
            (hdr_size != (uint32_t)sizeof(BeSampleParams) || hdr_ver != BLOODENGINE_ABI_VERSION_V2)) {
            if (out_stats) out_stats->status_code = BE_ERR_ABI_MISMATCH;
            return BE_ERR_ABI_MISMATCH;
        }
    }

    pthread_mutex_lock(&g_spark_v2_lock);
    be_engine_v2_t *eng = lookup_spark_v2_handle_locked(handle);
    fn_spark_v2_decode_batch_sampled_v2 fn = g_spark_v2_api.decode_batch_sampled_v2;
    pthread_mutex_unlock(&g_spark_v2_lock);

    if (!eng) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!fn) {
        if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
        return BE_ERR_UNSUPPORTED;
    }

    BeSampleParams local_params[64];
    for (uint32_t i = 0u; i < slot_count; ++i) {
        local_params[i] = slot_params[i];
        if (local_params[i].struct_size == 0u && local_params[i].abi_version == 0u) {
            local_params[i].struct_size = (uint32_t)sizeof(BeSampleParams);
            local_params[i].abi_version = BLOODENGINE_ABI_VERSION_V2;
        }
        if (local_params[i].session_id == 0ULL) {
            local_params[i].session_id = (session_ids[i] != 0ULL) ? session_ids[i] : 1ULL;
        }
    }

    int32_t rc = fn(eng, slot_count, session_ids, last_tokens, local_params, out_tokens, out_stats);
    if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
        out_stats->phys_footprint_bytes = be_spark_v2_phys_footprint_bytes();
    }
    return rc;
}

int32_t be_spark_v2_decode_next_logprobs(
    uint64_t handle,
    uint64_t session_id,
    int32_t token_id,
    const BeSampleParams *params,
    uint32_t top_logprobs_k,
    int32_t *out_next_token,
    float *out_chosen_logprob,
    BeTopLogprob *out_top_logprobs,
    uint32_t *out_top_count,
    be_session_step_out_v2_t *out_stats)
{
    if (out_next_token) *out_next_token = -1;
    if (out_chosen_logprob) *out_chosen_logprob = -1000.0f;
    if (out_top_count) *out_top_count = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));

    if (!out_next_token || token_id < 0 || top_logprobs_k > BE_TOP_LOGPROBS_MAX ||
        (top_logprobs_k > 0u && !out_top_logprobs)) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    pthread_mutex_lock(&g_spark_v2_lock);
    be_engine_v2_t *eng = lookup_spark_v2_handle_locked(handle);
    fn_spark_v2_decode_next_logprobs fn = g_spark_v2_api.decode_next_logprobs;
    pthread_mutex_unlock(&g_spark_v2_lock);

    if (!eng) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    if (!fn) {
        if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
        return BE_ERR_UNSUPPORTED;
    }

    BeSampleParams local_p;
    if (params) {
        local_p = *params;
    } else {
        memset(&local_p, 0, sizeof(local_p));
        local_p.top_p = 1.0f;
        local_p.repetition_penalty = 1.0f;
    }
    if (local_p.struct_size == 0u && local_p.abi_version == 0u) {
        local_p.struct_size = (uint32_t)sizeof(BeSampleParams);
        local_p.abi_version = BLOODENGINE_ABI_VERSION_V2;
    }
    if (session_id != 0ULL) {
        local_p.session_id = session_id;
    } else if (local_p.session_id == 0ULL) {
        local_p.session_id = 1ULL;
    }

    int32_t rc = fn(eng, token_id, &local_p, top_logprobs_k,
                    out_next_token, out_chosen_logprob, out_top_logprobs, out_top_count);
    if (out_stats) {
        out_stats->emitted_count = (rc == BE_OK) ? 1u : 0u;
        out_stats->status_code = rc;
        out_stats->phys_footprint_bytes = be_spark_v2_phys_footprint_bytes();
    }
    return rc;
}

#else

int32_t be_spark_v2_load_so(const char *explicit_path) {
    (void)explicit_path;
    return BE_ERR_UNAVAILABLE;
}

uint32_t be_spark_v2_is_loaded(void) {
    return 0u;
}

uint64_t be_spark_v2_create_configured(
    const be_runtime_config_v2_t *cfg,
    const char *model_dir,
    const char *draft_dir,
    const char *prefix_cache_dir,
    const char *expert_ssd_dir,
    const char *engram_dir,
    const char *peer_host)
{
    (void)cfg; (void)model_dir; (void)draft_dir;
    (void)prefix_cache_dir; (void)expert_ssd_dir; (void)engram_dir; (void)peer_host;
    return 0ULL;
}

void be_spark_v2_destroy(uint64_t handle) {
    (void)handle;
}

int32_t be_spark_v2_prefill_ids(
    uint64_t handle, uint64_t session_id, const int32_t *ids, uint32_t n,
    int32_t *out_tok, be_session_step_out_v2_t *out_stats)
{
    (void)handle; (void)session_id; (void)ids; (void)n; (void)out_tok;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_v2_decode_next(
    uint64_t handle, uint64_t session_id, int32_t last_tok,
    float temp, float top_p, uint32_t top_k, uint64_t seed,
    int32_t *out_toks, uint32_t max_out, be_session_step_out_v2_t *out_stats)
{
    (void)handle; (void)session_id; (void)last_tok; (void)temp; (void)top_p;
    (void)top_k; (void)seed; (void)out_toks; (void)max_out;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_v2_save_prefix_ssd(
    uint64_t handle, uint64_t session_id, const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats)
{
    (void)handle; (void)session_id; (void)cache_key_hex;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_v2_load_prefix_ssd(
    uint64_t handle, uint64_t session_id, const char *cache_key_hex,
    uint32_t *out_restored_tokens, be_session_step_out_v2_t *out_stats)
{
    (void)handle; (void)session_id; (void)cache_key_hex;
    if (out_restored_tokens) *out_restored_tokens = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_v2_reset_session(uint64_t handle, uint64_t session_id) {
    (void)handle; (void)session_id;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_spark_v2_eval_logits(
    uint64_t handle, uint64_t session_id, int32_t token_id,
    float *out_logits_f32, uint32_t vocab_cap, uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats)
{
    (void)handle; (void)session_id; (void)token_id; (void)out_logits_f32; (void)vocab_cap;
    if (out_vocab_len) *out_vocab_len = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    return BE_ERR_UNSUPPORTED;
}

int32_t be_spark_v2_decode_batch_v2(
    uint64_t handle, uint32_t slot_count,
    const uint64_t *session_ids, const int32_t *last_tokens, int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    (void)handle; (void)slot_count; (void)session_ids; (void)last_tokens; (void)out_tokens;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    return BE_ERR_UNSUPPORTED;
}

int32_t be_spark_v2_decode_batch_sampled_v2(
    uint64_t handle, uint32_t slot_count,
    const uint64_t *session_ids, const int32_t *last_tokens,
    const BeSampleParams *slot_params, int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats)
{
    (void)handle; (void)slot_count; (void)session_ids; (void)last_tokens;
    (void)slot_params; (void)out_tokens;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status_code = BE_ERR_UNSUPPORTED;
    }
    return BE_ERR_UNSUPPORTED;
}

int32_t be_spark_v2_decode_next_logprobs(
    uint64_t handle, uint64_t session_id, int32_t token_id,
    const BeSampleParams *params, uint32_t top_logprobs_k,
    int32_t *out_next_token, float *out_chosen_logprob,
    BeTopLogprob *out_top_logprobs, uint32_t *out_top_count,
    be_session_step_out_v2_t *out_stats)
{
    (void)handle; (void)session_id; (void)token_id; (void)params; (void)top_logprobs_k;
    (void)out_top_logprobs;
    if (out_next_token) *out_next_token = -1;
    if (out_chosen_logprob) *out_chosen_logprob = -1000.0f;
    if (out_top_count) *out_top_count = 0u;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->status_code = BE_ERR_UNSUPPORTED;
    }
    return BE_ERR_UNSUPPORTED;
}

uint64_t be_spark_v2_phys_footprint_bytes(void) {
    return 0ULL;
}

#endif

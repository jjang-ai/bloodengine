/*
 * blackwell_bridge.c — Runtime-loaded per-device CUDA Driver bridge for homogeneous AND
 * heterogeneous Blackwell nodes (e.g. hosts combining GB300/B300 sm_103a/sm_103f HBM3e GPUs
 * and discrete RTX PRO 6000 sm_120a GDDR7 GPUs).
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

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "blackwell_bridge.h"

#if defined(__linux__) || defined(_WIN32)
#if defined(_WIN32)
#include "../../../native/include/win32/be_win32_dl.h"
#define BE_CUDA_DRIVER_LIB "nvcuda.dll"
#define BE_BLACKWELL_LIB   "bloodengine_cuda_blackwell.dll"
#else
#include <dlfcn.h>
#include <unistd.h>
#define BE_CUDA_DRIVER_LIB "libcuda.so.1"
#define BE_BLACKWELL_LIB   "libbloodengine_cuda_blackwell.so"
#endif

static void *open_blackwell_lib(void) {
    const char *env_path = getenv("BLOODENGINE_BLACKWELL_SO");
    if (env_path && env_path[0] != '\0') {
        void *h = dlopen(env_path, RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
    }
    char exe_buf[4096];
#if defined(_WIN32)
    int n = be_win32_exe_path(exe_buf, sizeof(exe_buf));
#else
    ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1u);
#endif
    if (n > 0 && (size_t)n < sizeof(exe_buf)) {
        exe_buf[n] = '\0';
        char *slash = strrchr(exe_buf, '/');
        if (slash) {
            if (slash == exe_buf) exe_buf[1] = '\0';
            else *slash = '\0';
            static const char *kSuffixes[] = {
                BE_BLACKWELL_LIB,
                "../lib/" BE_BLACKWELL_LIB,
                "../lib/bloodengine/" BE_BLACKWELL_LIB,
                "../native/cuda/build/" BE_BLACKWELL_LIB,
                "native/cuda/build/" BE_BLACKWELL_LIB, /* the program in the source folder */
                "build/" BE_BLACKWELL_LIB,
            };
            char cand[4352];
            for (size_t i = 0; i < sizeof(kSuffixes) / sizeof(kSuffixes[0]); i++) {
                snprintf(cand, sizeof(cand), "%s/%s", exe_buf, kSuffixes[i]);
                void *h = dlopen(cand, RTLD_LAZY | RTLD_LOCAL);
                if (h) return h;
            }
        }
    }
    const char *be_home = getenv("BLOODENGINE_HOME");
    if (be_home && be_home[0] != '\0') {
        char home_cand[4352];
        snprintf(home_cand, sizeof(home_cand), "%s/lib/" BE_BLACKWELL_LIB, be_home);
        void *h = dlopen(home_cand, RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
    }
    const char *home = getenv("HOME");
    if (home && home[0] != '\0') {
        char user_cand[4352];
        snprintf(user_cand, sizeof(user_cand), "%s/.bloodengine/lib/" BE_BLACKWELL_LIB, home);
        void *h = dlopen(user_cand, RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
    }
    static const char *kFallbacks[] = {
#if !defined(_WIN32)
        "/usr/local/lib/" BE_BLACKWELL_LIB,
#endif
        BE_BLACKWELL_LIB,
    };
    for (size_t i = 0; i < sizeof(kFallbacks) / sizeof(kFallbacks[0]); i++) {
        void *h = dlopen(kFallbacks[i], RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
    }
    return NULL;
}

typedef int CUresult;
typedef int CUdevice;
typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGetCount)(int *);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*fn_cuDeviceTotalMem_v2)(size_t *, CUdevice);
typedef CUresult (*fn_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult (*fn_cuDeviceCanAccessPeer)(int *, CUdevice, CUdevice);

#define BE_CU_ATTR_MULTIPROCESSOR_COUNT  16
#define BE_CU_ATTR_CLOCK_RATE            13
#define BE_CU_ATTR_INTEGRATED            18
#define BE_CU_ATTR_COMPUTE_MAJOR         75
#define BE_CU_ATTR_COMPUTE_MINOR         76
#define BE_CU_ATTR_PAGEABLE_ACCESS       88

typedef int32_t (*fn_be_cuda_rmsnorm)(
    const float *, size_t, const float *, size_t, float, float *, size_t, be_kernel_probe_t *);
typedef int32_t (*fn_be_cuda_u4_probe)(
    uint32_t, uint32_t, uint32_t, uint32_t, be_kernel_probe_t *);
typedef int32_t (*fn_be_cuda_u5_probe)(
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, be_kernel_probe_t *);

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

int32_t be_blackwell_probe_index(uint32_t device_index, be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_CUDA_BLACKWELL;

    void *lib = dlopen(BE_CUDA_DRIVER_LIB, RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return BE_ERR_UNAVAILABLE;

    fn_cuInit p_init = (fn_cuInit)dlsym(lib, "cuInit");
    fn_cuDeviceGetCount p_count = (fn_cuDeviceGetCount)dlsym(lib, "cuDeviceGetCount");
    fn_cuDeviceGet p_get = (fn_cuDeviceGet)dlsym(lib, "cuDeviceGet");
    fn_cuDeviceGetName p_name = (fn_cuDeviceGetName)dlsym(lib, "cuDeviceGetName");
    fn_cuDeviceTotalMem_v2 p_mem = (fn_cuDeviceTotalMem_v2)dlsym(lib, "cuDeviceTotalMem_v2");
    fn_cuDeviceGetAttribute p_attr = (fn_cuDeviceGetAttribute)dlsym(lib, "cuDeviceGetAttribute");
    fn_cuDeviceCanAccessPeer p_peer = (fn_cuDeviceCanAccessPeer)dlsym(lib, "cuDeviceCanAccessPeer");

    if (!p_init || !p_count || !p_get || !p_name || !p_mem || !p_attr) {
        dlclose(lib);
        return BE_ERR_UNAVAILABLE;
    }
    if (p_init(0) != 0) { dlclose(lib); return BE_ERR_UNAVAILABLE; }
    int count = 0;
    if (p_count(&count) != 0 || count <= 0 || device_index >= (uint32_t)count) {
        dlclose(lib);
        return BE_ERR_UNAVAILABLE;
    }

    CUdevice dev = 0;
    if (p_get(&dev, (int)device_index) != 0) { dlclose(lib); return BE_ERR_UNAVAILABLE; }

    int major = 0, minor = 0, sms = 0, integrated = 0, clk_khz = 0, coherent = 0;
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
    p_attr(&coherent, BE_CU_ATTR_PAGEABLE_ACCESS, dev);

    int has_p2p = 0;
    if (count >= 2 && p_peer) {
        int other_idx = (device_index == 0u) ? 1 : 0;
        CUdevice peer = 0;
        if (p_get(&peer, other_idx) == 0) p_peer(&has_p2p, dev, peer);
    }
    dlclose(lib);

    /* Datacenter Blackwell (sm_100/sm_103: B200/B300/GB300) or Discrete Workstation Blackwell (sm_120: RTX PRO 6000) */
    int is_dc_blackwell = (major == 10);
    int is_ws_blackwell = (major == 12 && minor == 0);
    int supported = is_dc_blackwell || is_ws_blackwell;

    out_info->available = supported ? 1u : 0u;
    out_info->device_count = (uint32_t)count;
    out_info->compute_major = (uint32_t)major;
    out_info->compute_minor = (uint32_t)minor;
    out_info->sm_or_core_count = (uint32_t)sms;
    /* Discrete RTX PRO 6000 (sm_120) is strictly non-unified GDDR7; only GB300 C2C or integrated is coherent */
    out_info->unified_memory = (is_dc_blackwell && (integrated || coherent)) ? 1u : 0u;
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

    uint64_t feats = BE_FEAT_CUDA_GRAPHS | BE_FEAT_BLACKWELL_FP4 | BE_FEAT_BLACKWELL_MXFP8 | BE_FEAT_HOST_MAPPED_OVF;
    if (is_dc_blackwell) {
        feats |= BE_FEAT_TCGEN05_TMEM;
        if (count > 1) feats |= BE_FEAT_NVLINK_P2P;
        if (coherent) feats |= BE_FEAT_NVLINK_C2C | BE_FEAT_UNIFIED_MEMORY;
    } else if (is_ws_blackwell) {
        if (has_p2p) feats |= BE_FEAT_PCIE_P2P;
    }
    out_info->feature_flags = feats;
    return supported ? BE_OK : BE_ERR_UNAVAILABLE;
}

int32_t be_blackwell_probe(be_device_info_t *out_info) {
    return be_blackwell_probe_index(0u, out_info);
}

int32_t be_blackwell_rmsnorm_f32(
    const float *x, size_t x_len, const float *weight, size_t weight_len,
    float eps, float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    void *lib = open_blackwell_lib();
    if (!lib) {
        if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
        return BE_ERR_UNAVAILABLE;
    }
    fn_be_cuda_rmsnorm fn = (fn_be_cuda_rmsnorm)dlsym(lib, "be_cuda_blackwell_rmsnorm_f32");
    if (!fn) {
        dlclose(lib);
        if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
        return BE_ERR_UNAVAILABLE;
    }
    int32_t rc = fn(x, x_len, weight, weight_len, eps, out, out_len, out_probe);
    dlclose(lib);
    return rc;
}

static int32_t call_u4_verify(
    const char *sym, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, be_kernel_probe_t *out_probe)
{
    void *lib = open_blackwell_lib();
    if (!lib) {
        if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
        return BE_ERR_UNAVAILABLE;
    }
    fn_be_cuda_u4_probe fn = (fn_be_cuda_u4_probe)dlsym(lib, sym);
    if (!fn) {
        dlclose(lib);
        if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
        return BE_ERR_UNAVAILABLE;
    }
    int32_t rc = fn(a0, a1, a2, a3, out_probe);
    dlclose(lib);
    return rc;
}

static int32_t call_u5_verify(
    const char *sym, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4, be_kernel_probe_t *out_probe)
{
    void *lib = open_blackwell_lib();
    if (!lib) {
        if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
        return BE_ERR_UNAVAILABLE;
    }
    fn_be_cuda_u5_probe fn = (fn_be_cuda_u5_probe)dlsym(lib, sym);
    if (!fn) {
        dlclose(lib);
        if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
        return BE_ERR_UNAVAILABLE;
    }
    int32_t rc = fn(a0, a1, a2, a3, a4, out_probe);
    dlclose(lib);
    return rc;
}

int32_t be_blackwell_gemv_split5_verify(
    uint32_t device_index, uint32_t m, uint32_t total_n, uint32_t k, be_kernel_probe_t *out_probe)
{
    return call_u4_verify("be_cuda_blackwell_gemv_split5_verify", device_index, m, total_n, k, out_probe);
}

int32_t be_blackwell_decode_collapse_verify(
    uint32_t device_index, uint32_t m, uint32_t hidden, uint32_t experts, uint32_t top_k, be_kernel_probe_t *out_probe)
{
    return call_u5_verify("be_cuda_blackwell_decode_collapse_verify", device_index, m, hidden, experts, top_k, out_probe);
}

int32_t be_blackwell_gdn_wy_tc_verify(
    uint32_t device_index, uint32_t tokens, uint32_t key_heads, uint32_t value_heads, uint32_t value_dim, be_kernel_probe_t *out_probe)
{
    return call_u5_verify("be_cuda_blackwell_gdn_wy_tc_verify", device_index, tokens, key_heads, value_heads, value_dim, out_probe);
}

int32_t be_blackwell_ple_vram_verify(
    uint32_t device_index, uint32_t n_tokens, uint32_t ngram_n, uint32_t heads, be_kernel_probe_t *out_probe)
{
    return call_u4_verify("be_cuda_blackwell_ple_vram_verify", device_index, n_tokens, ngram_n, heads, out_probe);
}

int32_t be_blackwell_moe_strided_zerosync_verify(
    uint32_t device_index, uint32_t tokens, uint32_t hidden, uint32_t experts, uint32_t top_k, be_kernel_probe_t *out_probe)
{
    return call_u5_verify("be_cuda_blackwell_moe_strided_zerosync_verify", device_index, tokens, hidden, experts, top_k, out_probe);
}

int32_t be_blackwell_sm120_blockscale_verify(
    uint32_t device_index, uint32_t m, uint32_t n, uint32_t k, be_kernel_probe_t *out_probe)
{
    return call_u4_verify("be_cuda_blackwell_sm120_blockscale_verify", device_index, m, n, k, out_probe);
}

#else

int32_t be_blackwell_probe_index(uint32_t device_index, be_device_info_t *out_info) {
    (void)device_index;
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_CUDA_BLACKWELL;
    out_info->available = 0;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_blackwell_probe(be_device_info_t *out_info) {
    return be_blackwell_probe_index(0u, out_info);
}

int32_t be_blackwell_rmsnorm_f32(
    const float *x, size_t x_len, const float *weight, size_t weight_len,
    float eps, float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    (void)x; (void)x_len; (void)weight; (void)weight_len; (void)eps; (void)out; (void)out_len;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_blackwell_gemv_split5_verify(
    uint32_t device_index, uint32_t m, uint32_t total_n, uint32_t k, be_kernel_probe_t *out_probe)
{
    (void)device_index; (void)m; (void)total_n; (void)k;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_blackwell_decode_collapse_verify(
    uint32_t device_index, uint32_t m, uint32_t hidden, uint32_t experts, uint32_t top_k, be_kernel_probe_t *out_probe)
{
    (void)device_index; (void)m; (void)hidden; (void)experts; (void)top_k;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_blackwell_gdn_wy_tc_verify(
    uint32_t device_index, uint32_t tokens, uint32_t key_heads, uint32_t value_heads, uint32_t value_dim, be_kernel_probe_t *out_probe)
{
    (void)device_index; (void)tokens; (void)key_heads; (void)value_heads; (void)value_dim;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_blackwell_ple_vram_verify(
    uint32_t device_index, uint32_t n_tokens, uint32_t ngram_n, uint32_t heads, be_kernel_probe_t *out_probe)
{
    (void)device_index; (void)n_tokens; (void)ngram_n; (void)heads;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_blackwell_moe_strided_zerosync_verify(
    uint32_t device_index, uint32_t tokens, uint32_t hidden, uint32_t experts, uint32_t top_k, be_kernel_probe_t *out_probe)
{
    (void)device_index; (void)tokens; (void)hidden; (void)experts; (void)top_k;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_blackwell_sm120_blockscale_verify(
    uint32_t device_index, uint32_t m, uint32_t n, uint32_t k, be_kernel_probe_t *out_probe)
{
    (void)device_index; (void)m; (void)n; (void)k;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

#endif

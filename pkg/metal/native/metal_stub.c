/*
 * metal_stub.c — Non-macOS Metal stubs + Linux/POSIX dynamic C ABI v2 & V2-over-V1 Spark/Blackwell bridge.
 *
 * On Linux (DGX Spark GB10 / DGX Station / RTX PRO 6000) and when compiled with
 * -DBE_STUB_ENABLE_POSIX_DLOPEN=1 for cross-platform verification, dynamically loads
 * libbloodengine_cuda_spark.so or libbloodengine_cuda_blackwell.so and binds either:
 *   Mode 1: Native C ABI v2 (be_engine_v2_*)
 *   Mode 2: Automatic in-process V2-over-V1 spark_engine.h adapter
 *           (be_engine_load / be_engine_forward_logits + exact CPU sampler / SSD KV cache)
 *
 * Copyright (c) 2026 Jinho Jang (jjang-ai)
 * Licensed under the MIT License.
 */
/* On macOS metal_bridge.m has the real functions, so this file is empty there. */
#if !defined(__APPLE__) || defined(BE_STUB_ENABLE_POSIX_DLOPEN)

#if defined(__linux__)
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE 1
#endif
#elif defined(__APPLE__) && defined(BE_STUB_ENABLE_POSIX_DLOPEN)
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#elif defined(_WIN32)
#define _CRT_SECURE_NO_WARNINGS /* plain C calls such as getenv, as on the other systems */
#endif

#include <string.h>
#include "metal_bridge.h"

_Static_assert(sizeof(BeTopLogprob) == 8u, "BeTopLogprob must be 8 bytes");
_Static_assert(sizeof(BeSampleParams) == 64u, "BeSampleParams must be 64 bytes");
_Static_assert(offsetof(BeSampleParams, session_id) == 8u, "BeSampleParams.session_id must be at offset 8");
_Static_assert(offsetof(BeSampleParams, rng_seed) == 16u, "BeSampleParams.rng_seed must be at offset 16");
_Static_assert(offsetof(BeSampleParams, fsm_bitmask_ptr) == 56u, "BeSampleParams.fsm_bitmask_ptr must be at offset 56");

int32_t be_metal_probe(be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_METAL;
    out_info->available = 0;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_rmsnorm_f32(
    const float *x, size_t x_len, const float *weight, size_t weight_len,
    float eps, float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    (void)x; (void)x_len; (void)weight; (void)weight_len; (void)eps; (void)out; (void)out_len;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_gemv_f32(
    const float *w, size_t w_len, const float *x, size_t x_len,
    uint32_t rows, uint32_t cols, float *y, size_t y_len, be_kernel_probe_t *out_probe)
{
    (void)w; (void)w_len; (void)x; (void)x_len; (void)rows; (void)cols; (void)y; (void)y_len;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_swiglu_f32(
    const float *gate, size_t gate_len, const float *up, size_t up_len,
    float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    (void)gate; (void)gate_len; (void)up; (void)up_len; (void)out; (void)out_len;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_rope_f32(
    const float *x, size_t x_len, uint32_t num_heads, uint32_t head_dim,
    uint32_t pos, float theta, float yarn_scale, uint32_t interleaved,
    float *out, size_t out_len, be_kernel_probe_t *out_probe)
{
    (void)x; (void)x_len; (void)num_heads; (void)head_dim; (void)pos; (void)theta;
    (void)yarn_scale; (void)interleaved; (void)out; (void)out_len;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_q8_kv_sdpa_verify(
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t head_dim, uint32_t seq_len,
    be_kernel_probe_t *out_probe)
{
    (void)num_q_heads; (void)num_kv_heads; (void)head_dim; (void)seq_len;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_quant_gemv_verify(
    uint32_t format_id, uint32_t rows, uint32_t cols, be_kernel_probe_t *out_probe)
{
    (void)format_id; (void)rows; (void)cols;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_moe_route_verify(
    uint32_t num_experts, uint32_t top_k, uint32_t use_sigmoid, be_kernel_probe_t *out_probe)
{
    (void)num_experts; (void)top_k; (void)use_sigmoid;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_arena_pread_verify(
    const uint8_t *path_bytes, size_t path_len, uint64_t expected_fnv1a, be_kernel_probe_t *out_probe)
{
    (void)path_bytes; (void)path_len; (void)expected_fnv1a;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_ext_op_verify(uint32_t op_id, be_kernel_probe_t *out_probe)
{
    (void)op_id;
    if (out_probe) { memset(out_probe, 0, sizeof(*out_probe)); out_probe->status = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

uint64_t be_metal_app_nap_begin(const char *reason) {
    (void)reason;
    return 0ULL;
}

void be_metal_app_nap_end(uint64_t token) {
    (void)token;
}

static uint32_t write_label_str(const char *label, uint8_t *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0u) return 0u;
    if (!label) label = "None";
    size_t len = strlen(label);
    if (len >= out_cap) len = out_cap - 1u;
    if (len > 0u) memcpy(out_buf, label, len);
    out_buf[len] = 0u;
    return (uint32_t)len;
}

/* ============================================================================
 * Cross-Platform Engine V2 Bridge + Automatic V2-over-V1 Spark Adapter
 * ============================================================================ */

#if defined(__linux__) || defined(_WIN32) || defined(BE_STUB_ENABLE_POSIX_DLOPEN)

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#if defined(_WIN32)
#include "../../../native/include/win32/be_win32_dl.h"
#define mkdir be_win32_mkdir
#define stat _stat64 /* the plain one fails on files over 2 GB */
#define BE_SPARK_LIB     "bloodengine_cuda_spark.dll"
#define BE_BLACKWELL_LIB "bloodengine_cuda_blackwell.dll"
#else
#include <dlfcn.h>
#include <pthread.h>
#include <sys/resource.h>
#include <unistd.h>
#define BE_SPARK_LIB     "libbloodengine_cuda_spark.so"
#define BE_BLACKWELL_LIB "libbloodengine_cuda_blackwell.so"
#endif

#include "../../../native/cuda/spark/spark_engine.h"

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define BE_STUB_MAX_HANDLES 64u
#define BE_STUB_MODE_NONE       0u
#define BE_STUB_MODE_V2         1u
#define BE_STUB_MODE_V1_ADAPTER 2u

#define BE_LOAD_SYM(dst, handle, sym_name) do { \
    void *_be_sym = dlsym((handle), (sym_name)); \
    memcpy(&(dst), &_be_sym, sizeof(dst)); \
} while (0)

/* Native C ABI v2 function pointer types */
typedef uint32_t (*fn_be_v2_abi_version)(void);
typedef int32_t  (*fn_be_v2_create)(uint32_t, const char *, uint32_t, uint32_t, be_engine_v2_t **);
typedef int32_t  (*fn_be_v2_create_configured)(uint32_t, const be_runtime_config_v2_t *, be_engine_v2_t **);
typedef void     (*fn_be_v2_destroy)(be_engine_v2_t *);
typedef int32_t  (*fn_be_v2_submit_step)(be_engine_v2_t *, uint32_t, const be_batch_ragged_desc_v2_t *, be_flight_ticket_v2_t *);
typedef int32_t  (*fn_be_v2_await_step)(be_engine_v2_t *, be_flight_ticket_v2_t, be_step_plan_v2_t *, be_step_result_v2_t *);
typedef int32_t  (*fn_be_v2_prefill_ids)(be_engine_v2_t *, uint64_t, const int32_t *, uint32_t, int32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_decode_next)(be_engine_v2_t *, uint64_t, int32_t, float, float, uint32_t, uint64_t, int32_t *, uint32_t, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_prefill_sampled)(be_engine_v2_t *, uint64_t, const int32_t *, uint32_t, const be_sampling_desc_v2_t *, int32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_decode_sampled)(be_engine_v2_t *, uint64_t, int32_t, const be_sampling_desc_v2_t *, int32_t *, uint32_t, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_save_prefix_ssd)(be_engine_v2_t *, uint64_t, const char *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_load_prefix_ssd)(be_engine_v2_t *, uint64_t, const char *, uint32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_reset_session)(be_engine_v2_t *, uint64_t);
typedef uint64_t (*fn_be_v2_phys_footprint)(void);
typedef int32_t  (*fn_be_v2_eval_logits)(be_engine_v2_t *, uint64_t, int32_t, float *, uint32_t, uint32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_decode_batch_v2)(be_engine_v2_t *, uint32_t, const uint64_t *, const int32_t *, int32_t *, be_session_step_out_v2_t *);
typedef int32_t  (*fn_be_v2_decode_batch_sampled_v2)(
    be_engine_v2_t *, uint32_t, const uint64_t *, const int32_t *, const BeSampleParams *, int32_t *, be_session_step_out_v2_t *);
typedef uint32_t (*fn_be_v2_batch_slots)(be_engine_v2_t *);
typedef int32_t  (*fn_be_v2_prefill_part)(be_engine_v2_t *, uint64_t, const int32_t *, uint32_t, uint32_t, be_session_step_out_v2_t *);
typedef uint32_t (*fn_be_v2_context_tokens)(be_engine_v2_t *);
typedef uint32_t (*fn_be_v2_kv_mode)(be_engine_v2_t *);
typedef int32_t  (*fn_be_v2_step_batch)(be_engine_v2_t *, uint32_t, const uint64_t *, const int32_t *, const uint32_t *, int32_t *, uint32_t *, float *, uint32_t, uint32_t *, be_session_step_out_v2_t *);
typedef BeStatus (*fn_be_v2_decode_next_logprobs)(
    BeEngineV2 *, int32_t, const BeSampleParams *, uint32_t, int32_t *, float *, BeTopLogprob *, uint32_t *);
typedef int32_t (*fn_be_v2_set_prefix_controls)(be_engine_v2_t *, uint64_t, uint32_t);
typedef int32_t (*fn_be_v2_unload)(be_engine_v2_t *);
typedef int32_t (*fn_be_v2_submit_decode_async)(
    be_engine_v2_t *, uint64_t, int32_t, float, float, uint32_t, uint64_t, uint32_t, be_flight_ticket_v2_t *);
typedef int32_t (*fn_be_v2_await_decode_async)(
    be_engine_v2_t *, be_flight_ticket_v2_t, int32_t *, uint32_t, be_session_step_out_v2_t *);
typedef int32_t (*fn_be_v2_set_prefix_save_cutoff)(be_engine_v2_t *, uint64_t, uint32_t);

/* Spark v1 function pointer types (native/cuda/spark/spark_engine.h) */
typedef int32_t (*fn_be_v1_load)(const be_engine_opts_t *, be_engine_t **, be_engine_info_t *);
typedef void    (*fn_be_v1_free)(be_engine_t *);
typedef int32_t (*fn_be_v1_reset_state)(be_engine_t *);
typedef int32_t (*fn_be_v1_forward_logits)(be_engine_t *, const int32_t *, uint32_t, uint32_t, float *);
typedef int32_t (*fn_be_v1_save_kv_ssd)(be_engine_t *, const char *, uint32_t, double *);
typedef int32_t (*fn_be_v1_load_kv_ssd)(be_engine_t *, const char *, uint32_t *, double *);

typedef struct BeStubApi {
    void *lib_handle;
    uint32_t mode;
    uint32_t backend_kind;
    char loaded_path[PATH_MAX];
    char backend_label[64];
    /* Mode 1: Direct C ABI v2 */
    fn_be_v2_abi_version v2_abi_version;
    fn_be_v2_create v2_create;
    fn_be_v2_create_configured v2_create_configured;
    fn_be_v2_destroy v2_destroy;
    fn_be_v2_submit_step v2_submit_step;
    fn_be_v2_await_step v2_await_step;
    fn_be_v2_prefill_ids v2_prefill_ids;
    fn_be_v2_decode_next v2_decode_next;
    fn_be_v2_decode_sampled v2_decode_sampled;
    fn_be_v2_prefill_sampled v2_prefill_sampled;
    fn_be_v2_save_prefix_ssd v2_save_prefix_ssd;
    fn_be_v2_load_prefix_ssd v2_load_prefix_ssd;
    fn_be_v2_reset_session v2_reset_session;
    fn_be_v2_phys_footprint v2_phys_footprint;
    fn_be_v2_eval_logits v2_eval_logits;
    fn_be_v2_decode_batch_v2 v2_decode_batch_v2;
    fn_be_v2_decode_batch_sampled_v2 v2_decode_batch_sampled_v2;
    fn_be_v2_batch_slots v2_batch_slots;
    fn_be_v2_context_tokens v2_context_tokens;
    fn_be_v2_kv_mode v2_kv_mode;
    fn_be_v2_prefill_part v2_prefill_part;
    fn_be_v2_step_batch v2_step_batch;
    fn_be_v2_decode_next_logprobs v2_decode_next_logprobs;
    fn_be_v2_set_prefix_controls v2_set_prefix_controls;
    fn_be_v2_unload v2_unload;
    fn_be_v2_submit_decode_async v2_submit_decode_async;
    fn_be_v2_await_decode_async v2_await_decode_async;
    fn_be_v2_set_prefix_save_cutoff v2_set_prefix_save_cutoff;
    /* Mode 2: Spark v1 adapter */
    fn_be_v1_load v1_load;
    fn_be_v1_free v1_free;
    fn_be_v1_reset_state v1_reset_state;
    fn_be_v1_forward_logits v1_forward_logits;
    fn_be_v1_save_kv_ssd v1_save_kv_ssd;
    fn_be_v1_load_kv_ssd v1_load_kv_ssd;
} BeStubApi;

typedef struct BeStubHandleSlot {
    uint64_t id;
    uint32_t refcount;
    uint32_t mode;
    pthread_mutex_t mu;
    /* Mode 1 state */
    be_engine_v2_t *v2_eng;
    fn_be_v2_destroy v2_destroy;
    fn_be_v2_submit_step v2_submit_step;
    fn_be_v2_await_step v2_await_step;
    fn_be_v2_prefill_ids v2_prefill_ids;
    fn_be_v2_decode_next v2_decode_next;
    fn_be_v2_decode_sampled v2_decode_sampled;
    fn_be_v2_prefill_sampled v2_prefill_sampled;
    fn_be_v2_save_prefix_ssd v2_save_prefix_ssd;
    fn_be_v2_load_prefix_ssd v2_load_prefix_ssd;
    fn_be_v2_reset_session v2_reset_session;
    fn_be_v2_eval_logits v2_eval_logits;
    fn_be_v2_decode_batch_v2 v2_decode_batch_v2;
    fn_be_v2_decode_batch_sampled_v2 v2_decode_batch_sampled_v2;
    fn_be_v2_batch_slots v2_batch_slots;
    fn_be_v2_context_tokens v2_context_tokens;
    fn_be_v2_kv_mode v2_kv_mode;
    fn_be_v2_prefill_part v2_prefill_part;
    fn_be_v2_step_batch v2_step_batch;
    fn_be_v2_decode_next_logprobs v2_decode_next_logprobs;
    fn_be_v2_set_prefix_controls v2_set_prefix_controls;
    fn_be_v2_unload v2_unload;
    fn_be_v2_submit_decode_async v2_submit_decode_async;
    fn_be_v2_await_decode_async v2_await_decode_async;
    fn_be_v2_set_prefix_save_cutoff v2_set_prefix_save_cutoff;
    /* Mode 2 state */
    be_engine_t *v1_eng;
    fn_be_v1_free v1_free;
    fn_be_v1_reset_state v1_reset_state;
    fn_be_v1_forward_logits v1_forward_logits;
    fn_be_v1_save_kv_ssd v1_save_kv_ssd;
    fn_be_v1_load_kv_ssd v1_load_kv_ssd;
    float *logits_buf;
    uint32_t vocab_size;
    uint64_t kv_bytes;
    uint64_t active_session_id;
    uint32_t cur_pos;
    char prefix_cache_dir[PATH_MAX];
} BeStubHandleSlot;

static pthread_mutex_t g_stub_lock = PTHREAD_MUTEX_INITIALIZER;
static BeStubApi g_stub_api;
static BeStubHandleSlot *g_stub_handles[BE_STUB_MAX_HANDLES];
static uint64_t g_stub_next_handle_id = 1ULL;

static double monotonic_now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int contains_icase(const char *haystack, const char *needle) {
    if (!haystack || !needle || needle[0] == '\0') return 0;
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p != '\0'; p++) {
        size_t i = 0u;
        while (i < nlen && p[i] != '\0' &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static int is_valid_cache_key(const char *key) {
    if (!key || key[0] == '\0') return 0;
    size_t n = 0u;
    for (; key[n] != '\0'; n++) {
        if (n >= 128u) return 0;
        unsigned char c = (unsigned char)key[n];
        int ok = (c >= '0' && c <= '9') ||
                 (c >= 'a' && c <= 'f') ||
                 (c >= 'A' && c <= 'F') ||
                 (c == '_') || (c == '-');
        if (!ok) return 0;
    }
    return (n >= 1u && n <= 128u) ? 1 : 0;
}

static int mkdir_p_dir(const char *dir) {
    if (!dir || dir[0] == '\0') return -1;
    char tmp[PATH_MAX];
    size_t len = strlen(dir);
    if (len >= sizeof(tmp)) return -1;
    memcpy(tmp, dir, len + 1u);
#if defined(_WIN32)
    for (size_t i = 0u; i < len; i++) if (tmp[i] == '\\') tmp[i] = '/';
#endif
    while (len > 1u && tmp[len - 1u] == '/') {
        tmp[--len] = '\0';
    }
    for (size_t i = 1u; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                return -1;
            }
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        return -1;
    }
    return 0;
}

static int compose_kv_cache_path(const char *prefix_dir, const char *key, char *out_path, size_t out_cap) {
    if (!out_path || out_cap == 0u || !is_valid_cache_key(key)) return -1;
    int written = 0;
    if (prefix_dir && prefix_dir[0] != '\0') {
        written = snprintf(out_path, out_cap, "%s/%s.kv", prefix_dir, key);
    } else {
        written = snprintf(out_path, out_cap, "/tmp/bloodengine_kv_%s.kv", key);
    }
    if (written <= 0 || (size_t)written >= out_cap) return -1;
    return 0;
}

uint64_t be_metal_phys_footprint_bytes(void) {
#if defined(__linux__)
    FILE *fp = fopen("/proc/self/status", "r");
    if (fp) {
        char line[256];
        uint64_t rss_bytes = 0ULL;
        while (fgets(line, sizeof(line), fp)) {
            if (strncmp(line, "VmRSS:", 6u) == 0) {
                const char *p = line + 6;
                while (*p == ' ' || *p == '\t') p++;
                char *endp = NULL;
                unsigned long long kb = strtoull(p, &endp, 10);
                if (endp != p && kb > 0ULL) {
                    rss_bytes = (uint64_t)kb * 1024ULL;
                }
                break;
            }
        }
        fclose(fp);
        if (rss_bytes > 0ULL) return rss_bytes;
    }
#endif
#if defined(_WIN32)
    return be_win32_process_rss_bytes();
#else
    struct rusage ru;
    memset(&ru, 0, sizeof(ru));
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
#if defined(__APPLE__)
        return (uint64_t)ru.ru_maxrss;
#else
        return (uint64_t)ru.ru_maxrss * 1024ULL;
#endif
    }
    return 0ULL;
#endif
}

/* ============================================================================
 * Exact CPU Logit Sampler (Argmax + Temp / Top-K / Top-P / xorshift64*)
 * ============================================================================ */

typedef struct BeSampleCand {
    float logit;
    int32_t id;
    double weight;
} BeSampleCand;

static double xorshift64star_unit(uint64_t seed) {
    uint64_t x = seed;
    if (x == 0ULL) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    uint64_t r = x * 0x2545F4914F6CDD1DULL;
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

static int cand_worse_for_minheap(const BeSampleCand *a, const BeSampleCand *b) {
    if (a->logit != b->logit) return a->logit < b->logit;
    return a->id > b->id;
}

static void minheap_sift_up(BeSampleCand *h, size_t idx) {
    while (idx > 0u) {
        size_t parent = (idx - 1u) / 2u;
        if (!cand_worse_for_minheap(&h[idx], &h[parent])) break;
        BeSampleCand tmp = h[parent];
        h[parent] = h[idx];
        h[idx] = tmp;
        idx = parent;
    }
}

static void minheap_sift_down(BeSampleCand *h, size_t len, size_t idx) {
    for (;;) {
        size_t left = idx * 2u + 1u;
        size_t right = left + 1u;
        size_t worst = idx;
        if (left < len && cand_worse_for_minheap(&h[left], &h[worst])) worst = left;
        if (right < len && cand_worse_for_minheap(&h[right], &h[worst])) worst = right;
        if (worst == idx) break;
        BeSampleCand tmp = h[idx];
        h[idx] = h[worst];
        h[worst] = tmp;
        idx = worst;
    }
}

static int cmp_cand_desc(const void *pa, const void *pb) {
    const BeSampleCand *a = (const BeSampleCand *)pa;
    const BeSampleCand *b = (const BeSampleCand *)pb;
    if (a->logit > b->logit) return -1;
    if (a->logit < b->logit) return 1;
    if (a->id < b->id) return -1;
    if (a->id > b->id) return 1;
    return 0;
}

static int32_t sample_logits_f32(
    const float *logits,
    uint32_t vocab_size,
    float temp,
    float top_p,
    uint32_t top_k,
    uint64_t rng_seed
) {
    if (!logits || vocab_size == 0u) return 0;

    /* Pass 1: find finite argmax (tie-break lowest ID) */
    int found_finite = 0;
    float max_logit = 0.0f;
    int32_t best_id = 0;
    uint32_t finite_count = 0u;
    for (uint32_t i = 0u; i < vocab_size; i++) {
        float v = logits[i];
        if (!isfinite(v)) continue;
        finite_count++;
        if (!found_finite || v > max_logit) {
            found_finite = 1;
            max_logit = v;
            best_id = (int32_t)i;
        }
    }
    if (!found_finite) return 0;
    if (finite_count == 1u) return best_id;

    /* Exact deterministic greedy path */
    if (!isfinite(temp) || temp <= 0.0f || top_k == 1u) {
        return best_id;
    }

    int use_top_k = (top_k > 0u && top_k < vocab_size);
    int use_top_p = (isfinite(top_p) && top_p > 0.0f && top_p < 1.0f);

    /* Fast zero-alloc pure temperature sampling when neither top_k nor top_p truncates */
    if (!use_top_k && !use_top_p) {
        double sum_exp = 0.0;
        int32_t last_finite = best_id;
        for (uint32_t i = 0u; i < vocab_size; i++) {
            float v = logits[i];
            if (!isfinite(v)) continue;
            sum_exp += (double)expf((v - max_logit) / temp);
            last_finite = (int32_t)i;
        }
        if (!(sum_exp > 0.0) || !isfinite(sum_exp)) return best_id;
        double target = xorshift64star_unit(rng_seed) * sum_exp;
        double acc = 0.0;
        for (uint32_t i = 0u; i < vocab_size; i++) {
            float v = logits[i];
            if (!isfinite(v)) continue;
            acc += (double)expf((v - max_logit) / temp);
            if (acc >= target) return (int32_t)i;
        }
        return last_finite;
    }

    /* Candidate collection (stack fast path for <= 256 candidates, heap fallback if larger) */
    BeSampleCand stack_cands[256];
    BeSampleCand *cands = stack_cands;
    BeSampleCand *heap_cands = NULL;
    size_t cand_count = 0u;
    size_t cand_cap = 256u;
    double norm_denom = 0.0;

    if (use_top_k) {
        size_t k = (size_t)top_k;
        if (k > cand_cap) {
            heap_cands = (BeSampleCand *)malloc(k * sizeof(BeSampleCand));
            if (!heap_cands) return best_id;
            cands = heap_cands;
            cand_cap = k;
        }
        for (uint32_t i = 0u; i < vocab_size; i++) {
            float v = logits[i];
            if (!isfinite(v)) continue;
            BeSampleCand c;
            c.logit = v;
            c.id = (int32_t)i;
            c.weight = 0.0;
            if (cand_count < k) {
                cands[cand_count] = c;
                minheap_sift_up(cands, cand_count);
                cand_count++;
            } else if (cand_worse_for_minheap(&cands[0], &c)) {
                cands[0] = c;
                minheap_sift_down(cands, cand_count, 0u);
            }
        }
    } else {
        /* top_k == 0 and top_p < 1.0: compute exact softmax sum, keep all prob > 1e-7f */
        double sum_exp = 0.0;
        for (uint32_t i = 0u; i < vocab_size; i++) {
            float v = logits[i];
            if (!isfinite(v)) continue;
            sum_exp += (double)expf((v - max_logit) / temp);
        }
        if (!(sum_exp > 0.0) || !isfinite(sum_exp)) return best_id;
        norm_denom = sum_exp;
        double min_w = 1e-7 * sum_exp;
        for (uint32_t i = 0u; i < vocab_size; i++) {
            float v = logits[i];
            if (!isfinite(v)) continue;
            double w = (double)expf((v - max_logit) / temp);
            if ((int32_t)i != best_id && w <= min_w) continue;
            if (cand_count == cand_cap) {
                size_t new_cap = cand_cap * 2u;
                if (new_cap > (size_t)vocab_size) new_cap = (size_t)vocab_size;
                if (new_cap <= cand_cap) break;
                BeSampleCand *grown = NULL;
                if (heap_cands) {
                    grown = (BeSampleCand *)realloc(heap_cands, new_cap * sizeof(BeSampleCand));
                } else {
                    grown = (BeSampleCand *)malloc(new_cap * sizeof(BeSampleCand));
                    if (grown) memcpy(grown, stack_cands, cand_count * sizeof(BeSampleCand));
                }
                if (!grown) {
                    free(heap_cands);
                    return best_id;
                }
                heap_cands = grown;
                cands = heap_cands;
                cand_cap = new_cap;
            }
            cands[cand_count].logit = v;
            cands[cand_count].id = (int32_t)i;
            cands[cand_count].weight = w;
            cand_count++;
        }
    }

    if (cand_count == 0u) {
        free(heap_cands);
        return best_id;
    }

    qsort(cands, cand_count, sizeof(BeSampleCand), cmp_cand_desc);

    double sum_w = 0.0;
    float top_logit = cands[0].logit;
    for (size_t i = 0u; i < cand_count; i++) {
        double w = (double)expf((cands[i].logit - top_logit) / temp);
        cands[i].weight = w;
        sum_w += w;
    }
    if (!(sum_w > 0.0) || !isfinite(sum_w)) {
        int32_t fallback = cands[0].id;
        free(heap_cands);
        return fallback;
    }

    size_t keep = cand_count;
    if (use_top_p) {
        double denom = (norm_denom > 0.0) ? norm_denom : sum_w;
        double cum = 0.0;
        keep = 0u;
        for (size_t i = 0u; i < cand_count; i++) {
            cum += cands[i].weight / denom;
            keep = i + 1u;
            if (cum >= (double)top_p) break;
        }
        if (keep == 0u) keep = 1u;
    }

    double kept_sum = 0.0;
    for (size_t i = 0u; i < keep; i++) {
        kept_sum += cands[i].weight;
    }

    double target = xorshift64star_unit(rng_seed) * kept_sum;
    double acc = 0.0;
    int32_t chosen = cands[keep - 1u].id;
    for (size_t i = 0u; i < keep; i++) {
        acc += cands[i].weight;
        if (acc >= target) {
            chosen = cands[i].id;
            break;
        }
    }

    free(heap_cands);
    return chosen;
}

/* ============================================================================
 * Dynamic Library Discovery & Dual-Mode (V2 / V1->V2 Adapter) Binding
 * ============================================================================ */

/* The part of a path after its last folder. */
static const char *path_file_name(const char *path) {
    const char *name = path;
    for (const char *p = path; *p; p++) {
#if defined(_WIN32)
        if (*p == '\\' || *p == ':') name = p + 1;
#endif
        if (*p == '/') name = p + 1;
    }
    return name;
}

/* Expand leading $ORIGIN or ~/ so dlopen works reliably across Linux loaders and ~/.bloodengine/lib. */
static const char *be_stub_expand_path(const char *path, char *buf, size_t buf_cap) {
    if (!path || !buf || buf_cap < 4u) return path;
#if defined(__linux__)
    if (strncmp(path, "$ORIGIN", 7u) == 0 && (path[7] == '/' || path[7] == '\0')) {
        char exe_buf[PATH_MAX];
        ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1u);
        if (n > 0) {
            exe_buf[n] = '\0';
            char *slash = strrchr(exe_buf, '/');
            if (slash) {
                if (slash == exe_buf) exe_buf[1] = '\0';
                else *slash = '\0';
                int w = snprintf(buf, buf_cap, "%s%s", exe_buf, path + 7);
                if (w > 0 && (size_t)w < buf_cap) return buf;
            }
        }
    }
#elif defined(_WIN32)
    if (strncmp(path, "$ORIGIN", 7u) == 0 && (path[7] == '/' || path[7] == '\0')) {
        char exe_buf[PATH_MAX];
        if (be_win32_exe_path(exe_buf, sizeof(exe_buf)) > 0) {
            char *slash = strrchr(exe_buf, '/');
            if (slash) {
                if (slash == exe_buf) exe_buf[1] = '\0';
                else *slash = '\0';
                int w = snprintf(buf, buf_cap, "%s%s", exe_buf, path + 7);
                if (w > 0 && (size_t)w < buf_cap) return buf;
            }
        }
    }
#endif
    if (path[0] == '~' && (path[1] == '/' || path[1] == '\0')) {
        const char *home = getenv("HOME");
#if defined(_WIN32)
        if (!home || home[0] == '\0') home = getenv("USERPROFILE");
#endif
        if (home && home[0] != '\0') {
            int w = snprintf(buf, buf_cap, "%s%s", home, path + 1);
            if (w > 0 && (size_t)w < buf_cap) return buf;
        }
    }
    return path;
}

static int32_t bind_one_lib_locked(const char *raw_path) {
    if (!raw_path || raw_path[0] == '\0') return BE_ERR_INVALID_ARG;
    char expanded_buf[PATH_MAX];
    const char *path = be_stub_expand_path(raw_path, expanded_buf, sizeof(expanded_buf));
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (!h) return BE_ERR_UNAVAILABLE;

    /* Only the file name says which CUDA library this is; a folder may be called anything. */
    const char *file_name = path_file_name(path);
    int is_blackwell = contains_icase(file_name, "blackwell");
    int is_spark = contains_icase(file_name, "spark");
    int is_metal = contains_icase(path, "metal");
    /* The file's own name decides, so a folder called "spark" or "blackwell" can't. */
    int is_vulkan = contains_icase(file_name, "vulkan");

    /* Mode 1: Direct C ABI v2 */
    fn_be_v2_abi_version p_abi = NULL;
    fn_be_v2_create p_create = NULL;
    fn_be_v2_create_configured p_create_cfg = NULL;
    fn_be_v2_destroy p_destroy = NULL;
    BE_LOAD_SYM(p_abi, h, "be_engine_v2_abi_version");
    BE_LOAD_SYM(p_create, h, "be_engine_v2_create");
    BE_LOAD_SYM(p_create_cfg, h, "be_engine_v2_create_configured");
    BE_LOAD_SYM(p_destroy, h, "be_engine_v2_destroy");

    if ((p_create || p_create_cfg) && p_destroy) {
        if (p_abi && p_abi() != BLOODENGINE_ABI_V2) {
            dlclose(h);
            return BE_ERR_ABI_MISMATCH;
        }
        BeStubApi next_api;
        memset(&next_api, 0, sizeof(next_api));
        next_api.lib_handle = h;
        next_api.mode = BE_STUB_MODE_V2;
        next_api.backend_kind = is_vulkan
            ? BE_BACKEND_VULKAN
            : is_blackwell
            ? BE_BACKEND_CUDA_BLACKWELL
            : ((is_metal && !is_spark) ? BE_BACKEND_METAL : BE_BACKEND_CUDA_SPARK);
        snprintf(next_api.loaded_path, sizeof(next_api.loaded_path), "%s", path);
        if (is_vulkan) {
            snprintf(next_api.backend_label, sizeof(next_api.backend_label), "%s", "Vulkan V2");
        } else if (is_blackwell) {
            snprintf(next_api.backend_label, sizeof(next_api.backend_label), "%s", "CUDA Blackwell V2");
        } else if (is_spark) {
            snprintf(next_api.backend_label, sizeof(next_api.backend_label), "%s", "CUDA Spark V2");
        } else if (is_metal) {
            snprintf(next_api.backend_label, sizeof(next_api.backend_label), "%s", "Metal V2");
        } else {
            snprintf(next_api.backend_label, sizeof(next_api.backend_label), "%s", "Native Engine V2");
        }
        next_api.v2_abi_version = p_abi;
        next_api.v2_create = p_create;
        next_api.v2_create_configured = p_create_cfg;
        next_api.v2_destroy = p_destroy;
        BE_LOAD_SYM(next_api.v2_submit_step, h, "be_engine_v2_submit_step");
        BE_LOAD_SYM(next_api.v2_await_step, h, "be_engine_v2_await_step");
        BE_LOAD_SYM(next_api.v2_prefill_ids, h, "be_engine_v2_prefill_ids");
        BE_LOAD_SYM(next_api.v2_decode_next, h, "be_engine_v2_decode_next");
        BE_LOAD_SYM(next_api.v2_decode_sampled, h, "be_engine_v2_decode_sampled");
        BE_LOAD_SYM(next_api.v2_prefill_sampled, h, "be_engine_v2_prefill_sampled");
        BE_LOAD_SYM(next_api.v2_save_prefix_ssd, h, "be_engine_v2_save_prefix_ssd");
        BE_LOAD_SYM(next_api.v2_load_prefix_ssd, h, "be_engine_v2_load_prefix_ssd");
        BE_LOAD_SYM(next_api.v2_reset_session, h, "be_engine_v2_reset_session");
        BE_LOAD_SYM(next_api.v2_phys_footprint, h, "be_process_phys_footprint_bytes");
        BE_LOAD_SYM(next_api.v2_eval_logits, h, "be_engine_v2_eval_logits");
        BE_LOAD_SYM(next_api.v2_decode_batch_v2, h, "be_engine_v2_decode_batch_v2");
        BE_LOAD_SYM(next_api.v2_decode_batch_sampled_v2, h, "be_engine_v2_decode_batch_sampled_v2");
        BE_LOAD_SYM(next_api.v2_batch_slots, h, "be_engine_v2_batch_slots");
        BE_LOAD_SYM(next_api.v2_context_tokens, h, "be_engine_v2_context_tokens");
        BE_LOAD_SYM(next_api.v2_kv_mode, h, "be_engine_v2_kv_mode");
        BE_LOAD_SYM(next_api.v2_prefill_part, h, "be_engine_v2_prefill_part");
        BE_LOAD_SYM(next_api.v2_step_batch, h, "be_engine_v2_step_batch");
        BE_LOAD_SYM(next_api.v2_decode_next_logprobs, h, "be_engine_v2_decode_next_logprobs");
        BE_LOAD_SYM(next_api.v2_set_prefix_controls, h, "be_engine_v2_set_prefix_controls");
        BE_LOAD_SYM(next_api.v2_unload, h, "be_engine_v2_unload");
        BE_LOAD_SYM(next_api.v2_submit_decode_async, h, "be_engine_v2_submit_decode_async");
        BE_LOAD_SYM(next_api.v2_await_decode_async, h, "be_engine_v2_await_decode_async");
        BE_LOAD_SYM(next_api.v2_set_prefix_save_cutoff, h, "be_engine_v2_set_prefix_save_cutoff");
        g_stub_api = next_api;
        return BE_OK;
    }

    /* Mode 2: Automatic V2-over-V1 spark_engine.h adapter */
    fn_be_v1_load p_v1_load = NULL;
    fn_be_v1_free p_v1_free = NULL;
    fn_be_v1_reset_state p_v1_reset = NULL;
    fn_be_v1_forward_logits p_v1_fwd = NULL;
    BE_LOAD_SYM(p_v1_load, h, "be_engine_load");
    BE_LOAD_SYM(p_v1_free, h, "be_engine_free");
    BE_LOAD_SYM(p_v1_reset, h, "be_engine_reset_state");
    BE_LOAD_SYM(p_v1_fwd, h, "be_engine_forward_logits");

    if (p_v1_load && p_v1_free && p_v1_reset && p_v1_fwd) {
        BeStubApi next_api;
        memset(&next_api, 0, sizeof(next_api));
        next_api.lib_handle = h;
        next_api.mode = BE_STUB_MODE_V1_ADAPTER;
        next_api.backend_kind = is_blackwell ? BE_BACKEND_CUDA_BLACKWELL : BE_BACKEND_CUDA_SPARK;
        snprintf(next_api.loaded_path, sizeof(next_api.loaded_path), "%s", path);
        if (is_blackwell) {
            snprintf(next_api.backend_label, sizeof(next_api.backend_label), "%s", "CUDA Blackwell V1->V2");
        } else {
            snprintf(next_api.backend_label, sizeof(next_api.backend_label), "%s", "CUDA Spark V1->V2");
        }
        next_api.v1_load = p_v1_load;
        next_api.v1_free = p_v1_free;
        next_api.v1_reset_state = p_v1_reset;
        next_api.v1_forward_logits = p_v1_fwd;
        BE_LOAD_SYM(next_api.v1_save_kv_ssd, h, "be_engine_save_kv_ssd");
        BE_LOAD_SYM(next_api.v1_load_kv_ssd, h, "be_engine_load_kv_ssd");
        g_stub_api = next_api;
        return BE_OK;
    }

    dlclose(h);
    return BE_ERR_ABI_MISMATCH;
}

/* libbloodengine_cuda_blackwell.so holds kernels only. The engine that calls them on every CUDA
 * card (be_engine_v2_*) is in libbloodengine_cuda_spark.so, which the same build puts next to it. */
static int32_t try_bind_stub_lib_locked(const char *path) {
    static const char kKernels[] = BE_BLACKWELL_LIB;
    static const char kEngine[] = BE_SPARK_LIB;
    int32_t rc = bind_one_lib_locked(path);
    if (rc != BE_ERR_ABI_MISMATCH) return rc;

    const char *file_name = path_file_name(path);
    if (strcmp(file_name, kKernels) != 0) return rc;
    char sibling[PATH_MAX];
    int w = snprintf(sibling, sizeof(sibling), "%.*s%s", (int)(file_name - path), path, kEngine);
    if (w <= 0 || (size_t)w >= sizeof(sibling)) return rc;
    if (bind_one_lib_locked(sibling) != BE_OK) return rc;
    snprintf(g_stub_api.loaded_path, sizeof(g_stub_api.loaded_path), "%s", path);
    return BE_OK;
}

int32_t be_metal_v2_load_dylib(const char *explicit_path) {
    pthread_mutex_lock(&g_stub_lock);

    /* 1. Explicit path override (fails closed if invalid) */
    if (explicit_path && explicit_path[0] != '\0') {
        if (g_stub_api.lib_handle && strcmp(g_stub_api.loaded_path, explicit_path) == 0) {
            pthread_mutex_unlock(&g_stub_lock);
            return BE_OK;
        }
        int32_t rc = try_bind_stub_lib_locked(explicit_path);
        pthread_mutex_unlock(&g_stub_lock);
        return rc;
    }

    /* 2. Environment variable overrides */
    static const char *kEnvVars[] = {
        "BLOODENGINE_ENGINE_LIB",
        "BLOODENGINE_SPARK_LIB",
        "BLOODENGINE_BLACKWELL_LIB",
        "BLOODENGINE_METAL_DYLIB",
    };
    for (size_t i = 0u; i < sizeof(kEnvVars) / sizeof(kEnvVars[0]); i++) {
        const char *env_path = getenv(kEnvVars[i]);
        if (env_path && env_path[0] != '\0') {
            if (g_stub_api.lib_handle && strcmp(g_stub_api.loaded_path, env_path) == 0) {
                pthread_mutex_unlock(&g_stub_lock);
                return BE_OK;
            }
            if (try_bind_stub_lib_locked(env_path) == BE_OK) {
                pthread_mutex_unlock(&g_stub_lock);
                return BE_OK;
            }
        }
    }

    if (g_stub_api.lib_handle) {
        pthread_mutex_unlock(&g_stub_lock);
        return BE_OK;
    }

    /* 3. Executable-relative paths (Linux /proc/self/exe, Windows GetModuleFileNameW) */
#if defined(__linux__) || defined(_WIN32)
    {
        char exe_buf[PATH_MAX];
#if defined(_WIN32)
        int n = be_win32_exe_path(exe_buf, sizeof(exe_buf));
#else
        ssize_t n = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1u);
#endif
        if (n > 0) {
            exe_buf[n] = '\0';
            char *slash = strrchr(exe_buf, '/');
            if (slash) {
                if (slash == exe_buf) {
                    exe_buf[1] = '\0';
                } else {
                    *slash = '\0';
                }
                static const char *kExeSuffixes[] = {
                    BE_SPARK_LIB,
                    "../lib/" BE_SPARK_LIB,
                    "../lib/bloodengine/" BE_SPARK_LIB,
                    "../native/cuda/build/" BE_SPARK_LIB,
                    "../build/" BE_SPARK_LIB,
                    "native/cuda/build/" BE_SPARK_LIB, /* the program in the source folder */
                    "build/" BE_SPARK_LIB,
                    BE_BLACKWELL_LIB,
                    "../lib/" BE_BLACKWELL_LIB,
                    "../lib/bloodengine/" BE_BLACKWELL_LIB,
                    "../native/cuda/build/" BE_BLACKWELL_LIB,
                    "native/cuda/build/" BE_BLACKWELL_LIB,
                    "build/" BE_BLACKWELL_LIB,
                };
                for (size_t i = 0u; i < sizeof(kExeSuffixes) / sizeof(kExeSuffixes[0]); i++) {
                    char cand[PATH_MAX];
                    int w = snprintf(cand, sizeof(cand), "%s/%s", exe_buf, kExeSuffixes[i]);
                    if (w > 0 && (size_t)w < sizeof(cand)) {
                        if (try_bind_stub_lib_locked(cand) == BE_OK) {
                            pthread_mutex_unlock(&g_stub_lock);
                            return BE_OK;
                        }
                    }
                }
            }
        }
    }
#endif

    /* 3b. User install root ($BLOODENGINE_HOME/lib and ~/.bloodengine/lib) */
    {
        const char *be_home = getenv("BLOODENGINE_HOME");
        const char *home = getenv("HOME");
        static const char *kUserLibs[] = {
            BE_SPARK_LIB,
            BE_BLACKWELL_LIB,
        };
        for (size_t i = 0u; i < sizeof(kUserLibs) / sizeof(kUserLibs[0]); i++) {
            char cand[PATH_MAX];
            if (be_home && be_home[0] != '\0') {
                int w = snprintf(cand, sizeof(cand), "%s/lib/%s", be_home, kUserLibs[i]);
                if (w > 0 && (size_t)w < sizeof(cand) && try_bind_stub_lib_locked(cand) == BE_OK) {
                    pthread_mutex_unlock(&g_stub_lock);
                    return BE_OK;
                }
            }
            if (home && home[0] != '\0') {
                int w = snprintf(cand, sizeof(cand), "%s/.bloodengine/lib/%s", home, kUserLibs[i]);
                if (w > 0 && (size_t)w < sizeof(cand) && try_bind_stub_lib_locked(cand) == BE_OK) {
                    pthread_mutex_unlock(&g_stub_lock);
                    return BE_OK;
                }
            }
        }
    }

    /* 4. System locations. Only fixed places, not the folder the program is started from. */
    static const char *kFallbackPaths[] = {
#if !defined(_WIN32)
        "/usr/local/lib/" BE_SPARK_LIB,
#endif
        BE_SPARK_LIB,
#if !defined(_WIN32)
        "/usr/local/lib/" BE_BLACKWELL_LIB,
#endif
        BE_BLACKWELL_LIB,
    };
    for (size_t i = 0u; i < sizeof(kFallbackPaths) / sizeof(kFallbackPaths[0]); i++) {
        if (try_bind_stub_lib_locked(kFallbackPaths[i]) == BE_OK) {
            pthread_mutex_unlock(&g_stub_lock);
            return BE_OK;
        }
    }

    pthread_mutex_unlock(&g_stub_lock);
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_load(const char *path) {
    return be_metal_v2_load_dylib(path);
}

uint32_t be_metal_v2_is_loaded(void) {
    pthread_mutex_lock(&g_stub_lock);
    uint32_t loaded = (g_stub_api.lib_handle != NULL) ? 1u : 0u;
    pthread_mutex_unlock(&g_stub_lock);
    return loaded;
}

uint32_t be_metal_v2_backend_label(uint8_t *out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0u) return 0u;
    char label[64];
    pthread_mutex_lock(&g_stub_lock);
    if (g_stub_api.lib_handle && g_stub_api.backend_label[0] != '\0') {
        snprintf(label, sizeof(label), "%s", g_stub_api.backend_label);
    } else {
        snprintf(label, sizeof(label), "%s", "None");
    }
    pthread_mutex_unlock(&g_stub_lock);
    return write_label_str(label, out_buf, out_cap);
}

/* ============================================================================
 * Reference-Counted Thread-Safe Handle Lifecycle
 * ============================================================================ */

static void destroy_slot_resources(BeStubHandleSlot *slot) {
    if (!slot) return;
    if (slot->mode == BE_STUB_MODE_V2) {
        if (slot->v2_eng && slot->v2_destroy) {
            slot->v2_destroy(slot->v2_eng);
        }
    } else if (slot->mode == BE_STUB_MODE_V1_ADAPTER) {
        if (slot->v1_eng && slot->v1_free) {
            slot->v1_free(slot->v1_eng);
        }
        free(slot->logits_buf);
    }
    pthread_mutex_destroy(&slot->mu);
    free(slot);
}

static BeStubHandleSlot *acquire_slot(uint64_t handle) {
    if (handle == 0ULL) return NULL;
    BeStubHandleSlot *found = NULL;
    pthread_mutex_lock(&g_stub_lock);
    for (uint32_t i = 0u; i < BE_STUB_MAX_HANDLES; i++) {
        if (g_stub_handles[i] && g_stub_handles[i]->id == handle) {
            found = g_stub_handles[i];
            found->refcount++;
            break;
        }
    }
    pthread_mutex_unlock(&g_stub_lock);
    return found;
}

static void release_slot(BeStubHandleSlot *slot) {
    if (!slot) return;
    int should_free = 0;
    pthread_mutex_lock(&g_stub_lock);
    if (slot->refcount > 0u) {
        slot->refcount--;
        if (slot->refcount == 0u) should_free = 1;
    }
    pthread_mutex_unlock(&g_stub_lock);
    if (should_free) {
        destroy_slot_resources(slot);
    }
}

static const char *resolve_opt_str(const char *arg, uint64_t cfg_ptr) {
    if (arg && arg[0] != '\0') return arg;
    if (cfg_ptr != 0ULL) {
        const char *p = (const char *)(uintptr_t)cfg_ptr;
        if (p && p[0] != '\0') return p;
    }
    return NULL;
}

uint64_t be_metal_v2_create(
    const be_runtime_config_v2_t *cfg,
    const char *model_dir,
    const char *draft_dir,
    const char *prefix_cache_dir,
    const char *expert_ssd_dir,
    const char *engram_dir
) {
    if (!be_metal_v2_is_loaded()) {
        if (be_metal_v2_load_dylib(NULL) != BE_OK) return 0ULL;
    }

    pthread_mutex_lock(&g_stub_lock);
    BeStubApi api = g_stub_api;
    pthread_mutex_unlock(&g_stub_lock);

    if (!api.lib_handle || api.mode == BE_STUB_MODE_NONE) return 0ULL;

    const char *eff_model = resolve_opt_str(model_dir, cfg ? cfg->model_dir_ptr : 0ULL);
    const char *eff_draft = resolve_opt_str(draft_dir, cfg ? cfg->draft_dir_ptr : 0ULL);
    const char *eff_prefix = resolve_opt_str(prefix_cache_dir, cfg ? cfg->prefix_cache_dir_ptr : 0ULL);
    const char *eff_expert = resolve_opt_str(expert_ssd_dir, cfg ? cfg->expert_ssd_dir_ptr : 0ULL);
    const char *eff_engram = resolve_opt_str(engram_dir, cfg ? cfg->engram_dir_ptr : 0ULL);

    BeStubHandleSlot *slot = (BeStubHandleSlot *)calloc(1u, sizeof(BeStubHandleSlot));
    if (!slot) return 0ULL;
    if (pthread_mutex_init(&slot->mu, NULL) != 0) {
        free(slot);
        return 0ULL;
    }
    slot->mode = api.mode;
    slot->refcount = 1u;

    if (api.mode == BE_STUB_MODE_V2) {
        be_runtime_config_v2_t local_cfg;
        if (cfg) {
            local_cfg = *cfg;
        } else {
            memset(&local_cfg, 0, sizeof(local_cfg));
        }
        local_cfg.abi_version = BLOODENGINE_ABI_V2;
        if (eff_model) local_cfg.model_dir_ptr = (uint64_t)(uintptr_t)eff_model;
        if (eff_draft) local_cfg.draft_dir_ptr = (uint64_t)(uintptr_t)eff_draft;
        if (eff_prefix) local_cfg.prefix_cache_dir_ptr = (uint64_t)(uintptr_t)eff_prefix;
        if (eff_expert) local_cfg.expert_ssd_dir_ptr = (uint64_t)(uintptr_t)eff_expert;
        if (eff_engram) local_cfg.engram_dir_ptr = (uint64_t)(uintptr_t)eff_engram;

        be_engine_v2_t *eng = NULL;
        int32_t rc = BE_ERR_UNAVAILABLE;
        if (api.v2_create_configured) {
            rc = api.v2_create_configured(api.backend_kind, &local_cfg, &eng);
        } else if (api.v2_create) {
            rc = api.v2_create(
                api.backend_kind,
                eff_model ? eff_model : "",
                local_cfg.max_context,
                local_cfg.max_batch,
                &eng
            );
        }
        if (rc != BE_OK || !eng) {
            pthread_mutex_destroy(&slot->mu);
            free(slot);
            return 0ULL;
        }
        slot->v2_eng = eng;
        slot->v2_destroy = api.v2_destroy;
        slot->v2_submit_step = api.v2_submit_step;
        slot->v2_await_step = api.v2_await_step;
        slot->v2_prefill_ids = api.v2_prefill_ids;
        slot->v2_decode_next = api.v2_decode_next;
        slot->v2_decode_sampled = api.v2_decode_sampled;
        slot->v2_prefill_sampled = api.v2_prefill_sampled;
        slot->v2_save_prefix_ssd = api.v2_save_prefix_ssd;
        slot->v2_load_prefix_ssd = api.v2_load_prefix_ssd;
        slot->v2_reset_session = api.v2_reset_session;
        slot->v2_eval_logits = api.v2_eval_logits;
        slot->v2_decode_batch_v2 = api.v2_decode_batch_v2;
        slot->v2_decode_batch_sampled_v2 = api.v2_decode_batch_sampled_v2;
        slot->v2_batch_slots = api.v2_batch_slots;
        slot->v2_context_tokens = api.v2_context_tokens;
        slot->v2_kv_mode = api.v2_kv_mode;
        slot->v2_prefill_part = api.v2_prefill_part;
        slot->v2_step_batch = api.v2_step_batch;
        slot->v2_decode_next_logprobs = api.v2_decode_next_logprobs;
        slot->v2_set_prefix_controls = api.v2_set_prefix_controls;
        slot->v2_unload = api.v2_unload;
        slot->v2_submit_decode_async = api.v2_submit_decode_async;
        slot->v2_await_decode_async = api.v2_await_decode_async;
        slot->v2_set_prefix_save_cutoff = api.v2_set_prefix_save_cutoff;
    } else if (api.mode == BE_STUB_MODE_V1_ADAPTER) {
        be_engine_opts_t opts;
        memset(&opts, 0, sizeof(opts));
        opts.struct_size = (uint32_t)sizeof(be_engine_opts_t);
        opts.abi_version = BE_SPARK_ENGINE_OPTS_ABI_VERSION;
        opts.model_path = eff_model;
        if (cfg && cfg->kv_mode == BE_KV_MODE_BF16) {
            opts.kv_mode = BE_KV_BF16;
        } else if (cfg && cfg->kv_mode == BE_KV_MODE_TQ4) {
            opts.kv_mode = BE_KV_TQ4;
        } else {
            opts.kv_mode = BE_KV_FP8_DEFAULT;
        }
        opts.max_seq_len = (cfg && cfg->max_context > 0u) ? cfg->max_context : 32768u;
        opts.max_batch_size = (cfg && cfg->max_batch > 0u) ? cfg->max_batch : 1u;
        opts.use_cuda_graph = 1u;
        {
            const char *cg = getenv("BE_CUDA_GRAPH");
            if (cg && (strcmp(cg, "0") == 0 || strcmp(cg, "off") == 0 || strcmp(cg, "false") == 0)) {
                opts.use_cuda_graph = 0u;
            }
        }
        opts.use_direct_io = (!cfg || (cfg->flags & BE_CFG_FLAG_DIRECT_IO) != 0u) ? 1u : 0u;
        opts.load_vision = (cfg && (cfg->flags & BE_CFG_FLAG_VISION_ON) != 0u) ? 1u : 0u;
        opts.ssd_cache_dir = eff_prefix;
        opts.ssd_cache_mb = (cfg && cfg->ssd_cache_mb > 0u) ? cfg->ssd_cache_mb : 4096u;
        opts.draft_path = eff_draft;
        opts.draft_k = cfg ? cfg->draft_k : 0u;
        opts.engram_dir = eff_engram;

        /* Multi-Spark TP / RoCEv2 env support */
        opts.tp_world_size = 1u;
        opts.tp_rank = 0u;
        opts.roce_peer_host = NULL;
        opts.roce_port = 29520u;
        {
            const char *env_tp = getenv("BE_TP_WORLD_SIZE");
            if (env_tp && env_tp[0] != '\0') {
                unsigned long v = strtoul(env_tp, NULL, 10);
                if (v >= 1ul && v <= 16ul) opts.tp_world_size = (uint32_t)v;
            }
            const char *env_rank = getenv("BE_TP_RANK");
            if (env_rank && env_rank[0] != '\0') {
                unsigned long v = strtoul(env_rank, NULL, 10);
                if (v <= 15ul) opts.tp_rank = (uint32_t)v;
            }
            const char *env_peer = getenv("BE_ROCE_PEER");
            if (env_peer && env_peer[0] != '\0') {
                opts.roce_peer_host = env_peer;
            }
            const char *env_port = getenv("BE_ROCE_PORT");
            if (env_port && env_port[0] != '\0') {
                unsigned long v = strtoul(env_port, NULL, 10);
                if (v >= 1ul && v <= 65535ul) opts.roce_port = (uint32_t)v;
            }
        }

        be_engine_t *v1_eng = NULL;
        be_engine_info_t v1_info;
        memset(&v1_info, 0, sizeof(v1_info));
        int32_t rc = api.v1_load(&opts, &v1_eng, &v1_info);
        if (rc != BE_OK || !v1_eng || v1_info.vocab_size == 0u || v1_info.vocab_size > 16777216u) {
            if (v1_eng && api.v1_free) api.v1_free(v1_eng);
            pthread_mutex_destroy(&slot->mu);
            free(slot);
            return 0ULL;
        }

        float *logits_buf = (float *)calloc((size_t)v1_info.vocab_size, sizeof(float));
        if (!logits_buf) {
            api.v1_free(v1_eng);
            pthread_mutex_destroy(&slot->mu);
            free(slot);
            return 0ULL;
        }

        slot->v1_eng = v1_eng;
        slot->v1_free = api.v1_free;
        slot->v1_reset_state = api.v1_reset_state;
        slot->v1_forward_logits = api.v1_forward_logits;
        slot->v1_save_kv_ssd = api.v1_save_kv_ssd;
        slot->v1_load_kv_ssd = api.v1_load_kv_ssd;
        slot->logits_buf = logits_buf;
        slot->vocab_size = v1_info.vocab_size;
        slot->kv_bytes = v1_info.kv_bytes;
        slot->active_session_id = 0ULL;
        slot->cur_pos = 0u;
        if (eff_prefix) {
            snprintf(slot->prefix_cache_dir, sizeof(slot->prefix_cache_dir), "%s", eff_prefix);
        }
    } else {
        pthread_mutex_destroy(&slot->mu);
        free(slot);
        return 0ULL;
    }

    pthread_mutex_lock(&g_stub_lock);
    uint64_t assigned = 0ULL;
    for (uint32_t i = 0u; i < BE_STUB_MAX_HANDLES; i++) {
        if (!g_stub_handles[i]) {
            assigned = g_stub_next_handle_id++;
            if (assigned == 0ULL) assigned = g_stub_next_handle_id++;
            slot->id = assigned;
            g_stub_handles[i] = slot;
            break;
        }
    }
    pthread_mutex_unlock(&g_stub_lock);

    if (assigned == 0ULL) {
        destroy_slot_resources(slot);
        return 0ULL;
    }
    return assigned;
}

void be_metal_v2_destroy(uint64_t handle) {
    if (handle == 0ULL) return;
    BeStubHandleSlot *slot = NULL;
    int should_free = 0;

    pthread_mutex_lock(&g_stub_lock);
    for (uint32_t i = 0u; i < BE_STUB_MAX_HANDLES; i++) {
        if (g_stub_handles[i] && g_stub_handles[i]->id == handle) {
            slot = g_stub_handles[i];
            g_stub_handles[i] = NULL;
            if (slot->refcount > 0u) {
                slot->refcount--;
                if (slot->refcount == 0u) should_free = 1;
            }
            break;
        }
    }
    pthread_mutex_unlock(&g_stub_lock);

    if (slot && should_free) {
        destroy_slot_resources(slot);
    }
}

int32_t be_metal_v2_prefill_ids(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    int32_t *out_tok,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (out_tok) *out_tok = -1;
    if (!ids || n == 0u || !out_tok) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    int32_t rc = BE_ERR_UNAVAILABLE;
    if (slot->mode == BE_STUB_MODE_V2) {
        if (slot->v2_prefill_ids) {
            rc = slot->v2_prefill_ids(slot->v2_eng, session_id, ids, n, out_tok, out_stats);
            if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
                out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
            }
        } else if (out_stats) {
            out_stats->status_code = BE_ERR_UNAVAILABLE;
        }
    } else if (slot->mode == BE_STUB_MODE_V1_ADAPTER) {
        pthread_mutex_lock(&slot->mu);
        if (slot->active_session_id != session_id || slot->active_session_id == 0ULL) {
            rc = slot->v1_reset_state(slot->v1_eng);
            if (rc != BE_OK) {
                pthread_mutex_unlock(&slot->mu);
                if (out_stats) out_stats->status_code = rc;
                release_slot(slot);
                return rc;
            }
            slot->cur_pos = 0u;
            slot->active_session_id = session_id;
        }

        double t0 = monotonic_now_us();
        rc = slot->v1_forward_logits(slot->v1_eng, ids, n, slot->cur_pos, slot->logits_buf);
        double t1 = monotonic_now_us();
        double elapsed_us = (t1 >= t0) ? (t1 - t0) : 0.0;

        if (rc == BE_OK) {
            slot->cur_pos += n;
            *out_tok = sample_logits_f32(slot->logits_buf, slot->vocab_size, 0.0f, 1.0f, 1u, 0ULL);
            if (out_stats) {
                out_stats->emitted_count = 1u;
                out_stats->specdec_accepted = 0u;
                out_stats->prefix_hit_tokens = 0u;
                out_stats->status_code = BE_OK;
                out_stats->ttft_or_step_us = elapsed_us;
                out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
                out_stats->kv_bytes_resident = slot->kv_bytes;
                out_stats->total_tokens_in_ctx = (uint64_t)slot->cur_pos;
            }
        } else if (out_stats) {
            out_stats->status_code = rc;
            out_stats->ttft_or_step_us = elapsed_us;
        }
        pthread_mutex_unlock(&slot->mu);
    }

    release_slot(slot);
    return rc;
}

/* Prompt pass whose first token is drawn with the caller's settings. BE_ERR_UNSUPPORTED, with the
 * session untouched, when the loaded engine has no `be_engine_v2_prefill_sampled`. */
int32_t be_metal_v2_prefill_sampled(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    float temp,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed,
    int32_t *out_tok,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (out_tok) *out_tok = -1;
    if (!ids || n == 0u || !out_tok) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_prefill_sampled) {
        be_sampling_desc_v2_t desc;
        memset(&desc, 0, sizeof(desc));
        desc.abi_version = BLOODENGINE_ABI_V2;
        desc.temperature = temp;
        desc.top_p = (temp <= 1.0e-7f && top_p == 0.0f) ? 1.0f : top_p;
        desc.top_k = top_k;
        desc.min_p = min_p;
        desc.repetition_penalty = 1.0f;
        desc.rng_seed = seed;
        rc = slot->v2_prefill_sampled(slot->v2_eng, session_id, ids, n, &desc, out_tok, out_stats);
        if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
            out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
        }
    } else if (out_stats) {
        out_stats->status_code = BE_ERR_UNSUPPORTED;
    }
    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_decode_next(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!out_toks || max_out == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    int32_t rc = BE_ERR_UNAVAILABLE;
    if (slot->mode == BE_STUB_MODE_V2) {
        if (slot->v2_decode_next) {
            rc = slot->v2_decode_next(slot->v2_eng, session_id, last_tok, temp, top_p, top_k, seed, out_toks, max_out, out_stats);
            if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
                out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
            }
        } else if (out_stats) {
            out_stats->status_code = BE_ERR_UNAVAILABLE;
        }
    } else if (slot->mode == BE_STUB_MODE_V1_ADAPTER) {
        pthread_mutex_lock(&slot->mu);
        if (slot->active_session_id != session_id || slot->active_session_id == 0ULL) {
            rc = slot->v1_reset_state(slot->v1_eng);
            if (rc != BE_OK) {
                pthread_mutex_unlock(&slot->mu);
                if (out_stats) out_stats->status_code = rc;
                release_slot(slot);
                return rc;
            }
            slot->cur_pos = 0u;
            slot->active_session_id = session_id;
        }

        double t0 = monotonic_now_us();
        rc = slot->v1_forward_logits(slot->v1_eng, &last_tok, 1u, slot->cur_pos, slot->logits_buf);
        double t1 = monotonic_now_us();
        double elapsed_us = (t1 >= t0) ? (t1 - t0) : 0.0;

        if (rc == BE_OK) {
            slot->cur_pos += 1u;
            uint64_t step_seed = seed ^ ((uint64_t)slot->cur_pos * 0x9E3779B97F4A7C15ULL);
            out_toks[0] = sample_logits_f32(slot->logits_buf, slot->vocab_size, temp, top_p, top_k, step_seed);
            if (out_stats) {
                out_stats->emitted_count = 1u;
                out_stats->specdec_accepted = 0u;
                out_stats->status_code = BE_OK;
                out_stats->ttft_or_step_us = elapsed_us;
                out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
                out_stats->kv_bytes_resident = slot->kv_bytes;
                out_stats->total_tokens_in_ctx = (uint64_t)slot->cur_pos;
            }
        } else if (out_stats) {
            out_stats->status_code = rc;
            out_stats->ttft_or_step_us = elapsed_us;
        }
        pthread_mutex_unlock(&slot->mu);
    }

    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_decode_sampled(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    float min_p,
    float repetition_penalty,
    float frequency_penalty,
    float presence_penalty,
    uint64_t seed,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!out_toks || max_out == 0u) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }
    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_decode_sampled) {
        be_sampling_desc_v2_t desc;
        memset(&desc, 0, sizeof(desc));
        desc.abi_version = BLOODENGINE_ABI_V2;
        desc.temperature = temp;
        desc.top_p = (temp <= 1.0e-7f && top_p == 0.0f) ? 1.0f : top_p;
        desc.top_k = top_k;
        desc.min_p = min_p;
        desc.repetition_penalty = (repetition_penalty == 0.0f) ? 1.0f : repetition_penalty;
        desc.frequency_penalty = frequency_penalty;
        desc.presence_penalty = presence_penalty;
        desc.rng_seed = seed;
        rc = slot->v2_decode_sampled(slot->v2_eng, session_id, last_tok, &desc, out_toks, max_out, out_stats);
        if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
            out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
        }
    } else if (out_stats) {
        out_stats->status_code = BE_ERR_UNSUPPORTED;
    }
    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_save_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!is_valid_cache_key(cache_key_hex)) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    int32_t rc = BE_ERR_UNAVAILABLE;
    if (slot->mode == BE_STUB_MODE_V2) {
        if (slot->v2_save_prefix_ssd) {
            rc = slot->v2_save_prefix_ssd(slot->v2_eng, session_id, cache_key_hex, out_stats);
            if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
                out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
            }
        } else if (out_stats) {
            out_stats->status_code = BE_ERR_UNAVAILABLE;
        }
    } else if (slot->mode == BE_STUB_MODE_V1_ADAPTER) {
        pthread_mutex_lock(&slot->mu);
        if (!slot->v1_save_kv_ssd) {
            rc = BE_ERR_UNAVAILABLE;
        } else {
            if (slot->prefix_cache_dir[0] != '\0') {
                (void)mkdir_p_dir(slot->prefix_cache_dir);
            }
            char kv_path[PATH_MAX];
            if (compose_kv_cache_path(slot->prefix_cache_dir, cache_key_hex, kv_path, sizeof(kv_path)) != 0) {
                rc = BE_ERR_INVALID_ARG;
            } else {
                double kv_ms = 0.0;
                rc = slot->v1_save_kv_ssd(slot->v1_eng, kv_path, slot->cur_pos, &kv_ms);
                if (rc == BE_OK && out_stats) {
                    struct stat st;
                    uint64_t written = 0ULL;
                    if (stat(kv_path, &st) == 0 && st.st_size > 0) {
                        written = (uint64_t)st.st_size;
                    }
                    out_stats->status_code = BE_OK;
                    out_stats->ttft_or_step_us = kv_ms * 1000.0;
                    out_stats->ssd_write_bytes = written;
                    out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
                    out_stats->kv_bytes_resident = slot->kv_bytes;
                    out_stats->total_tokens_in_ctx = (uint64_t)slot->cur_pos;
                }
            }
        }
        if (rc != BE_OK && out_stats) out_stats->status_code = rc;
        pthread_mutex_unlock(&slot->mu);
    }

    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_load_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats
) {
    if (out_restored_tokens) *out_restored_tokens = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!is_valid_cache_key(cache_key_hex) || !out_restored_tokens) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    int32_t rc = BE_ERR_UNAVAILABLE;
    if (slot->mode == BE_STUB_MODE_V2) {
        if (slot->v2_load_prefix_ssd) {
            rc = slot->v2_load_prefix_ssd(slot->v2_eng, session_id, cache_key_hex, out_restored_tokens, out_stats);
            if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
                out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
            }
        } else if (out_stats) {
            out_stats->status_code = BE_ERR_UNAVAILABLE;
        }
    } else if (slot->mode == BE_STUB_MODE_V1_ADAPTER) {
        pthread_mutex_lock(&slot->mu);
        if (!slot->v1_load_kv_ssd) {
            rc = BE_ERR_UNAVAILABLE;
        } else {
            char kv_path[PATH_MAX];
            if (compose_kv_cache_path(slot->prefix_cache_dir, cache_key_hex, kv_path, sizeof(kv_path)) != 0) {
                rc = BE_ERR_INVALID_ARG;
            } else {
                struct stat st;
                if (stat(kv_path, &st) != 0) {
                    rc = BE_ERR_IO_FAILED;
                } else {
                    uint32_t restored_seq = 0u;
                    double kv_ms = 0.0;
                    rc = slot->v1_load_kv_ssd(slot->v1_eng, kv_path, &restored_seq, &kv_ms);
                    if (rc == BE_OK) {
                        slot->cur_pos = restored_seq;
                        slot->active_session_id = session_id;
                        *out_restored_tokens = restored_seq;
                        if (out_stats) {
                            out_stats->prefix_hit_tokens = restored_seq;
                            out_stats->status_code = BE_OK;
                            out_stats->ttft_or_step_us = kv_ms * 1000.0;
                            out_stats->ssd_read_bytes = (st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
                            out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
                            out_stats->kv_bytes_resident = slot->kv_bytes;
                            out_stats->total_tokens_in_ctx = (uint64_t)slot->cur_pos;
                        }
                    }
                }
            }
        }
        if (rc != BE_OK && out_stats) out_stats->status_code = rc;
        pthread_mutex_unlock(&slot->mu);
    }

    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_reset_session(uint64_t handle, uint64_t session_id) {
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) return BE_ERR_INVALID_ARG;

    int32_t rc = BE_ERR_UNAVAILABLE;
    if (slot->mode == BE_STUB_MODE_V2) {
        if (slot->v2_reset_session) {
            rc = slot->v2_reset_session(slot->v2_eng, session_id);
        }
    } else if (slot->mode == BE_STUB_MODE_V1_ADAPTER) {
        pthread_mutex_lock(&slot->mu);
        rc = slot->v1_reset_state(slot->v1_eng);
        slot->cur_pos = 0u;
        slot->active_session_id = 0ULL;
        pthread_mutex_unlock(&slot->mu);
    }

    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_submit_step(
    uint64_t handle,
    uint32_t ring_slot,
    const be_batch_ragged_desc_v2_t *desc,
    uint64_t *out_ticket
) {
    if (out_ticket) *out_ticket = 0ULL;
    if (!desc || !out_ticket) return BE_ERR_INVALID_ARG;

    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) return BE_ERR_INVALID_ARG;

    int32_t rc = BE_ERR_UNAVAILABLE;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_submit_step) {
        rc = slot->v2_submit_step(slot->v2_eng, ring_slot, desc, out_ticket);
    }

    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_await_step(
    uint64_t handle,
    uint64_t ticket,
    be_step_plan_v2_t *out_plan,
    be_step_result_v2_t *out_result
) {
    if (out_plan) memset(out_plan, 0, sizeof(*out_plan));
    if (out_result) memset(out_result, 0, sizeof(*out_result));
    if (!out_plan || !out_result) return BE_ERR_INVALID_ARG;

    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) {
        out_plan->status_code = BE_ERR_INVALID_ARG;
        out_result->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    int32_t rc = BE_ERR_UNAVAILABLE;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_await_step) {
        rc = slot->v2_await_step(slot->v2_eng, ticket, out_plan, out_result);
    } else {
        out_plan->status_code = BE_ERR_UNAVAILABLE;
        out_result->status_code = BE_ERR_UNAVAILABLE;
    }

    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_eval_logits(
    uint64_t handle,
    uint64_t session_id,
    int32_t token_id,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats
) {
    if (out_vocab_len) *out_vocab_len = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!out_logits_f32 || vocab_cap == 0u || !out_vocab_len) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2) {
        if (slot->v2_eval_logits) {
            rc = slot->v2_eval_logits(slot->v2_eng, session_id, token_id, out_logits_f32, vocab_cap, out_vocab_len, out_stats);
            if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
                out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
            }
        } else if (out_stats) {
            out_stats->status_code = BE_ERR_UNSUPPORTED;
        }
    } else if (slot->mode == BE_STUB_MODE_V1_ADAPTER) {
        pthread_mutex_lock(&slot->mu);
        if (slot->active_session_id != session_id || slot->active_session_id == 0ULL) {
            rc = slot->v1_reset_state(slot->v1_eng);
            if (rc != BE_OK) {
                pthread_mutex_unlock(&slot->mu);
                if (out_stats) out_stats->status_code = rc;
                release_slot(slot);
                return rc;
            }
            slot->cur_pos = 0u;
            slot->active_session_id = session_id;
        }

        double t0 = monotonic_now_us();
        rc = slot->v1_forward_logits(slot->v1_eng, &token_id, 1u, slot->cur_pos, slot->logits_buf);
        double t1 = monotonic_now_us();
        double elapsed_us = (t1 >= t0) ? (t1 - t0) : 0.0;

        if (rc == BE_OK) {
            slot->cur_pos += 1u;
            uint32_t copy_n = (slot->vocab_size < vocab_cap) ? slot->vocab_size : vocab_cap;
            if (copy_n > 0u) {
                memcpy(out_logits_f32, slot->logits_buf, (size_t)copy_n * sizeof(float));
            }
            *out_vocab_len = copy_n;
            if (out_stats) {
                out_stats->emitted_count = 1u;
                out_stats->status_code = BE_OK;
                out_stats->ttft_or_step_us = elapsed_us;
                out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
                out_stats->kv_bytes_resident = slot->kv_bytes;
                out_stats->total_tokens_in_ctx = (uint64_t)slot->cur_pos;
            }
        } else if (out_stats) {
            out_stats->status_code = rc;
            out_stats->ttft_or_step_us = elapsed_us;
        }
        pthread_mutex_unlock(&slot->mu);
    }

    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_decode_batch_v2(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (slot_count == 0u || slot_count > 64u || !session_ids || !last_tokens || !out_tokens) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_decode_batch_v2) {
        rc = slot->v2_decode_batch_v2(slot->v2_eng, slot_count, session_ids, last_tokens, out_tokens, out_stats);
        if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
            out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
        }
    } else if (out_stats) {
        out_stats->status_code = BE_ERR_UNSUPPORTED;
    }

    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_decode_batch_sampled_v2(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const BeSampleParams *slot_params,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (slot_count == 0u || slot_count > 64u || !session_ids || !last_tokens ||
        !slot_params || !out_tokens) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    for (uint32_t i = 0u; i < slot_count; i++) {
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

    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_decode_batch_sampled_v2) {
        BeSampleParams local_params[64];
        for (uint32_t i = 0u; i < slot_count; i++) {
            local_params[i] = slot_params[i];
            if (local_params[i].struct_size == 0u && local_params[i].abi_version == 0u) {
                local_params[i].struct_size = (uint32_t)sizeof(BeSampleParams);
                local_params[i].abi_version = BLOODENGINE_ABI_VERSION_V2;
            }
            if (local_params[i].session_id == 0ULL) {
                local_params[i].session_id = (session_ids[i] != 0ULL) ? session_ids[i] : 1ULL;
            }
        }
        rc = slot->v2_decode_batch_sampled_v2(
            slot->v2_eng, slot_count, session_ids, last_tokens, local_params, out_tokens, out_stats);
        if (out_stats && out_stats->phys_footprint_bytes == 0ULL) {
            out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
        }
    } else if (out_stats) {
        out_stats->status_code = BE_ERR_UNSUPPORTED;
    }

    release_slot(slot);
    return rc;
}

uint32_t be_metal_v2_batch_slots(uint64_t handle) {
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) return 0u;
    const uint32_t n = (slot->mode == BE_STUB_MODE_V2 && slot->v2_batch_slots) ? slot->v2_batch_slots(slot->v2_eng) : 0u;
    release_slot(slot);
    return n;
}

int32_t be_metal_v2_prefill_part(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    uint32_t end_pos,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!ids || n == 0u) return BE_ERR_INVALID_ARG;
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) return BE_ERR_INVALID_ARG;
    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_prefill_part) {
        rc = slot->v2_prefill_part(slot->v2_eng, session_id, ids, n, end_pos, out_stats);
    }
    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_step_batch(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const uint32_t *max_out,
    int32_t *out_tokens,
    uint32_t *out_counts,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (out_vocab_len) *out_vocab_len = 0u;
    BeStubHandleSlot *slot = acquire_slot(handle);
    int32_t rc = slot ? BE_ERR_UNSUPPORTED : BE_ERR_INVALID_ARG;
    if (slot && slot->mode == BE_STUB_MODE_V2 && slot->v2_step_batch) {
        rc = slot->v2_step_batch(slot->v2_eng, slot_count, session_ids, last_tokens, max_out, out_tokens, out_counts,
            out_logits_f32, vocab_cap, out_vocab_len, out_stats);
    }
    if (out_stats && rc != BE_OK) out_stats->status_code = rc;
    if (slot) release_slot(slot);
    return rc;
}

uint32_t be_metal_v2_context_tokens(uint64_t handle) {
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) return 0u;
    const uint32_t n = (slot->mode == BE_STUB_MODE_V2 && slot->v2_context_tokens) ? slot->v2_context_tokens(slot->v2_eng) : 0u;
    release_slot(slot);
    return n;
}

uint32_t be_metal_v2_kv_mode(uint64_t handle) {
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) return 0u;
    const uint32_t n = (slot->mode == BE_STUB_MODE_V2 && slot->v2_kv_mode) ? slot->v2_kv_mode(slot->v2_eng) : 0u;
    release_slot(slot);
    return n;
}

int32_t be_metal_v2_decode_next_logprobs(
    uint64_t handle,
    uint64_t session_id,
    int32_t token_id,
    const BeSampleParams *params,
    uint32_t top_logprobs_k,
    int32_t *out_next_token,
    float *out_chosen_logprob,
    BeTopLogprob *out_top_logprobs,
    uint32_t *out_top_count,
    be_session_step_out_v2_t *out_stats
) {
    if (out_next_token) *out_next_token = -1;
    if (out_chosen_logprob) *out_chosen_logprob = -1000.0f;
    if (out_top_count) *out_top_count = 0u;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));

    if (!out_next_token || token_id < 0 || top_logprobs_k > BE_TOP_LOGPROBS_MAX ||
        (top_logprobs_k > 0u && !out_top_logprobs)) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    if (params != NULL) {
        uint32_t hdr_size = 0u;
        uint32_t hdr_ver = 0u;
        const uint8_t *raw = (const uint8_t *)params;
        memcpy(&hdr_size, raw, sizeof(hdr_size));
        memcpy(&hdr_ver, raw + sizeof(hdr_size), sizeof(hdr_ver));
        if ((hdr_size != 0u || hdr_ver != 0u) &&
            (hdr_size != (uint32_t)sizeof(BeSampleParams) || hdr_ver != BLOODENGINE_ABI_VERSION_V2)) {
            if (out_stats) out_stats->status_code = BE_ERR_ABI_MISMATCH;
            return BE_ERR_ABI_MISMATCH;
        }
    }

    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) {
        if (out_stats) out_stats->status_code = BE_ERR_INVALID_ARG;
        return BE_ERR_INVALID_ARG;
    }

    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_decode_next_logprobs) {
        BeSampleParams local_p;
        if (params != NULL) {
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

        double t0 = monotonic_now_us();
        rc = slot->v2_decode_next_logprobs(
            slot->v2_eng, token_id, &local_p, top_logprobs_k,
            out_next_token, out_chosen_logprob, out_top_logprobs, out_top_count);
        double t1 = monotonic_now_us();
        if (out_stats) {
            out_stats->emitted_count = (rc == BE_OK) ? 1u : 0u;
            out_stats->status_code = rc;
            out_stats->ttft_or_step_us = (t1 >= t0) ? (t1 - t0) : 0.0;
            out_stats->phys_footprint_bytes = be_metal_phys_footprint_bytes();
        }
    } else if (out_stats) {
        out_stats->status_code = BE_ERR_UNSUPPORTED;
    }

    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_set_prefix_controls(
    uint64_t handle,
    uint64_t cache_salt_hash,
    uint32_t bypass_cache_read
) {
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) return BE_ERR_INVALID_ARG;
    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_set_prefix_controls) {
        rc = slot->v2_set_prefix_controls(slot->v2_eng, cache_salt_hash, bypass_cache_read);
    }
    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_unload(uint64_t handle) {
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) return BE_ERR_INVALID_ARG;
    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_unload) {
        rc = slot->v2_unload(slot->v2_eng);
    }
    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_submit_decode_async(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    uint32_t max_out,
    uint64_t *out_ticket
) {
    if (!out_ticket || max_out == 0u) return BE_ERR_INVALID_ARG;
    *out_ticket = 0ULL;
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) return BE_ERR_INVALID_ARG;
    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_submit_decode_async) {
        be_flight_ticket_v2_t tkt = 0ULL;
        rc = slot->v2_submit_decode_async(slot->v2_eng, session_id, last_tok, temp, top_p, top_k, seed, max_out, &tkt);
        if (rc == BE_OK) *out_ticket = (uint64_t)tkt;
    }
    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_await_decode_async(
    uint64_t handle,
    uint64_t ticket,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (ticket == 0ULL || !out_toks || max_out == 0u) return BE_ERR_INVALID_ARG;
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) return BE_ERR_INVALID_ARG;
    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_await_decode_async) {
        rc = slot->v2_await_decode_async(slot->v2_eng, (be_flight_ticket_v2_t)ticket, out_toks, max_out, out_stats);
    } else if (out_stats) {
        out_stats->status_code = BE_ERR_UNSUPPORTED;
    }
    release_slot(slot);
    return rc;
}

int32_t be_metal_v2_set_prefix_save_cutoff(
    uint64_t handle,
    uint64_t session_id,
    uint32_t save_token_count
) {
    BeStubHandleSlot *slot = acquire_slot(handle);
    if (!slot) return BE_ERR_INVALID_ARG;
    int32_t rc = BE_ERR_UNSUPPORTED;
    if (slot->mode == BE_STUB_MODE_V2 && slot->v2_set_prefix_save_cutoff) {
        rc = slot->v2_set_prefix_save_cutoff(slot->v2_eng, session_id, save_token_count);
    }
    release_slot(slot);
    return rc;
}

int32_t be_metal_imp_soa_verify(uint32_t dispatch_count, be_kernel_probe_t *out_probe) {
    (void)dispatch_count;
    if (out_probe) {
        memset(out_probe, 0, sizeof(*out_probe));
        out_probe->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

#else /* Non-Linux / Windows clean fail-closed stubs */

uint64_t be_metal_phys_footprint_bytes(void) {
    return 0ULL;
}

int32_t be_metal_v2_load_dylib(const char *explicit_path) {
    (void)explicit_path;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_load(const char *path) {
    (void)path;
    return BE_ERR_UNAVAILABLE;
}

uint32_t be_metal_v2_is_loaded(void) {
    return 0u;
}

uint32_t be_metal_v2_backend_label(uint8_t *out_buf, size_t out_cap) {
    return write_label_str("None", out_buf, out_cap);
}

uint64_t be_metal_v2_create(
    const be_runtime_config_v2_t *cfg,
    const char *model_dir,
    const char *draft_dir,
    const char *prefix_cache_dir,
    const char *expert_ssd_dir,
    const char *engram_dir
) {
    (void)cfg; (void)model_dir; (void)draft_dir;
    (void)prefix_cache_dir; (void)expert_ssd_dir; (void)engram_dir;
    return 0ULL;
}

void be_metal_v2_destroy(uint64_t handle) {
    (void)handle;
}

int32_t be_metal_v2_prefill_ids(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    int32_t *out_tok,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)ids; (void)n;
    if (out_tok) *out_tok = -1;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_prefill_sampled(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    float temp,
    float top_p,
    uint32_t top_k,
    float min_p,
    uint64_t seed,
    int32_t *out_tok,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)ids; (void)n; (void)temp; (void)top_p;
    (void)top_k; (void)min_p; (void)seed;
    if (out_tok) *out_tok = -1;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNSUPPORTED; }
    return BE_ERR_UNSUPPORTED;
}

int32_t be_metal_v2_decode_next(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)last_tok; (void)temp; (void)top_p;
    (void)top_k; (void)seed; (void)out_toks; (void)max_out;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_decode_sampled(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    float min_p,
    float repetition_penalty,
    float frequency_penalty,
    float presence_penalty,
    uint64_t seed,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)last_tok; (void)temp; (void)top_p;
    (void)top_k; (void)min_p; (void)repetition_penalty; (void)frequency_penalty;
    (void)presence_penalty; (void)seed; (void)out_toks; (void)max_out;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNSUPPORTED; }
    return BE_ERR_UNSUPPORTED;
}

int32_t be_metal_v2_save_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)cache_key_hex;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_load_prefix_ssd(
    uint64_t handle,
    uint64_t session_id,
    const char *cache_key_hex,
    uint32_t *out_restored_tokens,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)cache_key_hex;
    if (out_restored_tokens) *out_restored_tokens = 0u;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_reset_session(uint64_t handle, uint64_t session_id) {
    (void)handle; (void)session_id;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_submit_step(
    uint64_t handle,
    uint32_t ring_slot,
    const be_batch_ragged_desc_v2_t *desc,
    uint64_t *out_ticket
) {
    (void)handle; (void)ring_slot; (void)desc;
    if (out_ticket) *out_ticket = 0ULL;
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_await_step(
    uint64_t handle,
    uint64_t ticket,
    be_step_plan_v2_t *out_plan,
    be_step_result_v2_t *out_result
) {
    (void)handle; (void)ticket;
    if (out_plan) { memset(out_plan, 0, sizeof(*out_plan)); out_plan->status_code = BE_ERR_UNAVAILABLE; }
    if (out_result) { memset(out_result, 0, sizeof(*out_result)); out_result->status_code = BE_ERR_UNAVAILABLE; }
    return BE_ERR_UNAVAILABLE;
}

int32_t be_metal_v2_eval_logits(
    uint64_t handle,
    uint64_t session_id,
    int32_t token_id,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)token_id; (void)out_logits_f32; (void)vocab_cap;
    if (out_vocab_len) *out_vocab_len = 0u;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNSUPPORTED; }
    return BE_ERR_UNSUPPORTED;
}

int32_t be_metal_v2_decode_batch_v2(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)slot_count; (void)session_ids; (void)last_tokens; (void)out_tokens;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNSUPPORTED; }
    return BE_ERR_UNSUPPORTED;
}

int32_t be_metal_v2_decode_batch_sampled_v2(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const BeSampleParams *slot_params,
    int32_t *out_tokens,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)slot_count; (void)session_ids; (void)last_tokens; (void)slot_params; (void)out_tokens;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNSUPPORTED; }
    return BE_ERR_UNSUPPORTED;
}

uint32_t be_metal_v2_batch_slots(uint64_t handle) {
    (void)handle;
    return 0u;
}

int32_t be_metal_v2_prefill_part(
    uint64_t handle,
    uint64_t session_id,
    const int32_t *ids,
    uint32_t n,
    uint32_t end_pos,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)ids; (void)n; (void)end_pos;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    return BE_ERR_UNSUPPORTED;
}

int32_t be_metal_v2_step_batch(
    uint64_t handle,
    uint32_t slot_count,
    const uint64_t *session_ids,
    const int32_t *last_tokens,
    const uint32_t *max_out,
    int32_t *out_tokens,
    uint32_t *out_counts,
    float *out_logits_f32,
    uint32_t vocab_cap,
    uint32_t *out_vocab_len,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)slot_count; (void)session_ids; (void)last_tokens; (void)max_out;
    (void)out_tokens; (void)out_counts; (void)out_logits_f32; (void)vocab_cap;
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (out_vocab_len) *out_vocab_len = 0u;
    if (out_stats) out_stats->status_code = BE_ERR_UNSUPPORTED;
    return BE_ERR_UNSUPPORTED;
}

uint32_t be_metal_v2_context_tokens(uint64_t handle) {
    (void)handle;
    return 0u;
}

uint32_t be_metal_v2_kv_mode(uint64_t handle) {
    (void)handle;
    return 0u;
}

int32_t be_metal_v2_decode_next_logprobs(
    uint64_t handle,
    uint64_t session_id,
    int32_t token_id,
    const BeSampleParams *params,
    uint32_t top_logprobs_k,
    int32_t *out_next_token,
    float *out_chosen_logprob,
    BeTopLogprob *out_top_logprobs,
    uint32_t *out_top_count,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)session_id; (void)token_id; (void)params; (void)top_logprobs_k;
    (void)out_top_logprobs;
    if (out_next_token) *out_next_token = -1;
    if (out_chosen_logprob) *out_chosen_logprob = -1000.0f;
    if (out_top_count) *out_top_count = 0u;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNSUPPORTED; }
    return BE_ERR_UNSUPPORTED;
}

int32_t be_metal_v2_set_prefix_controls(
    uint64_t handle,
    uint64_t cache_salt_hash,
    uint32_t bypass_cache_read
) {
    (void)handle; (void)cache_salt_hash; (void)bypass_cache_read;
    return BE_ERR_UNSUPPORTED;
}

int32_t be_metal_v2_unload(uint64_t handle) {
    (void)handle;
    return BE_ERR_UNSUPPORTED;
}

int32_t be_metal_v2_submit_decode_async(
    uint64_t handle,
    uint64_t session_id,
    int32_t last_tok,
    float temp,
    float top_p,
    uint32_t top_k,
    uint64_t seed,
    uint32_t max_out,
    uint64_t *out_ticket
) {
    (void)handle; (void)session_id; (void)last_tok; (void)temp; (void)top_p;
    (void)top_k; (void)seed; (void)max_out;
    if (out_ticket) *out_ticket = 0ULL;
    return BE_ERR_UNSUPPORTED;
}

int32_t be_metal_v2_await_decode_async(
    uint64_t handle,
    uint64_t ticket,
    int32_t *out_toks,
    uint32_t max_out,
    be_session_step_out_v2_t *out_stats
) {
    (void)handle; (void)ticket; (void)out_toks; (void)max_out;
    if (out_stats) { memset(out_stats, 0, sizeof(*out_stats)); out_stats->status_code = BE_ERR_UNSUPPORTED; }
    return BE_ERR_UNSUPPORTED;
}

int32_t be_metal_v2_set_prefix_save_cutoff(
    uint64_t handle,
    uint64_t session_id,
    uint32_t save_token_count
) {
    (void)handle; (void)session_id; (void)save_token_count;
    return BE_ERR_UNSUPPORTED;
}

int32_t be_metal_imp_soa_verify(uint32_t dispatch_count, be_kernel_probe_t *out_probe) {
    (void)dispatch_count;
    if (out_probe) {
        memset(out_probe, 0, sizeof(*out_probe));
        out_probe->status = BE_ERR_UNAVAILABLE;
    }
    return BE_ERR_UNAVAILABLE;
}

#endif /* defined(__linux__) || defined(BE_STUB_ENABLE_POSIX_DLOPEN) */

#endif /* !defined(__APPLE__) || defined(BE_STUB_ENABLE_POSIX_DLOPEN) */

/*
 * hexagon_bridge.c — Hexagon NPU discovery through libcdsprpc.so, the library that comes with the phone.
 *
 * Needs no Hexagon SDK and starts nothing on the NPU, so `discover` stays cheap.
 *
 * Licensed under the MIT License.
 */
#include "hexagon_bridge.h"

#include <stdio.h>
#include <string.h>

#if defined(__ANDROID__) && defined(__aarch64__)
#include <dlfcn.h>
#include <unistd.h>

/* remote_handle_control(GET_DSP_INFO, {domain, attribute, answer}). The numbers are from inc/remote.h in Qualcomm's public
 * FastRPC repository, https://github.com/qualcomm/fastrpc. */
typedef int (*remote_handle_control_fn)(uint32_t request, void *data, uint32_t bytes);
enum { GET_DSP_INFO = 2, COMPUTE_DSP = 3 };
enum { ATTR_UNSIGNED_PROGRAMS = 1, ATTR_VECTOR_UNITS = 3, ATTR_MEMORY_PAGE = 4, ATTR_MEMORY_PAGES = 5, ATTR_VERSION = 6 };

static uint32_t ask(remote_handle_control_fn control, uint32_t attribute) {
    uint32_t q[3] = {COMPUTE_DSP, attribute, 0u};
    return control(GET_DSP_INFO, q, (uint32_t)sizeof(q)) == 0 ? q[2] : 0u;
}

static int32_t describe(be_device_info_t *out) {
    /* Android lets a program load this library only when its folder is in LD_LIBRARY_PATH. */
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        out->device_count = access("/vendor/lib64/libcdsprpc.so", F_OK) == 0 ? 1u : 0u;
        return BE_ERR_UNAVAILABLE;
    }
    remote_handle_control_fn control = NULL;
    *(void **)(&control) = dlsym(lib, "remote_handle_control");
    out->device_count = 1u;
    if (control) {
        /* The version's low byte is written in hexadecimal: 0x73 is v73. */
        const uint32_t version = ask(control, ATTR_VERSION) & 0xFFu;
        out->compute_major = (version >> 4) * 10u + (version & 15u);
        out->sm_or_core_count = ask(control, ATTR_VECTOR_UNITS);
        out->vram_bytes = (uint64_t)ask(control, ATTR_MEMORY_PAGE) * ask(control, ATTR_MEMORY_PAGES);
        out->available = version != 0u && ask(control, ATTR_UNSIGNED_PROGRAMS) == 1u ? 1u : 0u;
    }
    dlclose(lib);
    if (!out->available) return BE_ERR_UNAVAILABLE;
    out->unified_memory = 1u;
    out->feature_flags = BE_FEAT_UNIFIED_MEMORY;
    out->name_len = (uint32_t)snprintf((char *)out->name, sizeof(out->name), "Hexagon v%u", out->compute_major);
    out->arch_len = (uint32_t)snprintf((char *)out->arch, sizeof(out->arch), "hexagon_v%u", out->compute_major);
    return BE_OK;
}
#else
static int32_t describe(be_device_info_t *out) {
    (void)out;
    return BE_ERR_UNAVAILABLE;
}
#endif

int32_t be_hexagon_probe(be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_HEXAGON;
    return describe(out_info);
}

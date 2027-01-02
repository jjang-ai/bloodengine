/*
 * hip_bridge.c — read-only AMD HIP device discovery.
 *
 * Licensed under the MIT License.
 */
#include "hip_bridge.h"

#include <string.h>

#if defined(__linux__) && !defined(__ANDROID__)
#include <dlfcn.h>
#include <stdio.h>

enum {
    HIP_ATTR_CLOCK_RATE = 5,
    HIP_ATTR_INTEGRATED = 16,
    HIP_ATTR_COMPUTE_MAJOR = 23,
    HIP_ATTR_COMPUTE_MINOR = 61,
    HIP_ATTR_MULTIPROCESSOR_COUNT = 63,
    HIP_ATTR_WARP_SIZE = 87,
    HIP_R0600_ARCH_OFFSET = 1160,
    HIP_R0600_ARCH_LIMIT = 64,
};

typedef int (*hip_get_count_fn)(int *);
typedef int (*hip_get_name_fn)(char *, int, int);
typedef int (*hip_get_mem_fn)(size_t *, int);
typedef int (*hip_get_attr_fn)(int *, int, int);
typedef int (*hip_get_props_fn)(void *, int);

#define LOAD_HIP_SYMBOL(dst, handle, name) do { \
    void *symbol = dlsym((handle), (name)); \
    _Static_assert(sizeof(dst) == sizeof(symbol), "POSIX function pointer size"); \
    memcpy(&(dst), &symbol, sizeof(dst)); \
} while (0)

static void *open_hip(void) {
    const char *const paths[] = {
        "libamdhip64.so.6",
        "libamdhip64.so",
        "/opt/rocm/lib/libamdhip64.so.6",
        "/opt/rocm/lib/libamdhip64.so",
    };
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); ++i) {
        void *handle = dlopen(paths[i], RTLD_NOW | RTLD_LOCAL);
        if (handle) return handle;
    }
    return NULL;
}

static uint32_t get_attr(hip_get_attr_fn get, int attr, int device) {
    int value = 0;
    return get(&value, attr, device) == 0 && value > 0 ? (uint32_t)value : 0;
}

static void get_arch(void *handle, int device, be_device_info_t *info) {
    hip_get_props_fn get_props;
    LOAD_HIP_SYMBOL(get_props, handle, "hipGetDevicePropertiesR0600");
    if (get_props) {
        /* R0600 fixes the layout independently of the unversioned HIP API. */
        _Alignas(max_align_t) unsigned char props[4096] = {0};
        const unsigned char *arch = props + HIP_R0600_ARCH_OFFSET;
        if (get_props(props, device) == 0 && memcmp(arch, "gfx", 3) == 0) {
            size_t len = 0;
            while (len < HIP_R0600_ARCH_LIMIT && arch[len] && arch[len] != ':') ++len;
            memcpy(info->arch, arch, len);
            info->arch_len = (uint32_t)len;
            return;
        }
    }
    if (info->compute_major > 0) {
        snprintf((char *)info->arch, sizeof(info->arch), "gfx%u%u",
                 info->compute_major, info->compute_minor);
        info->arch_len = (uint32_t)strlen((const char *)info->arch);
    }
}

static int32_t probe_hip(void *handle, uint32_t index, be_device_info_t *info) {
    hip_get_count_fn get_count;
    hip_get_name_fn get_name;
    hip_get_mem_fn get_mem;
    hip_get_attr_fn get_attribute;
    LOAD_HIP_SYMBOL(get_count, handle, "hipGetDeviceCount");
    LOAD_HIP_SYMBOL(get_name, handle, "hipDeviceGetName");
    LOAD_HIP_SYMBOL(get_mem, handle, "hipDeviceTotalMem");
    LOAD_HIP_SYMBOL(get_attribute, handle, "hipDeviceGetAttribute");
    if (!get_count || !get_name || !get_mem || !get_attribute) return BE_ERR_UNAVAILABLE;

    int count = 0;
    if (get_count(&count) != 0 || count <= 0) return BE_ERR_UNAVAILABLE;
    info->device_count = (uint32_t)count;
    if (index >= info->device_count) return BE_ERR_UNAVAILABLE;

    const int device = (int)index;
    char name[sizeof(info->name)] = {0};
    size_t memory = 0;
    if (get_name(name, sizeof(name), device) != 0 || get_mem(&memory, device) != 0) {
        return BE_ERR_UNAVAILABLE;
    }
    name[sizeof(name) - 1] = '\0';
    info->name_len = (uint32_t)strlen(name);
    memcpy(info->name, name, info->name_len);
    info->vram_bytes = memory;
    info->compute_major = get_attr(get_attribute, HIP_ATTR_COMPUTE_MAJOR, device);
    info->compute_minor = get_attr(get_attribute, HIP_ATTR_COMPUTE_MINOR, device);
    info->sm_or_core_count = get_attr(get_attribute, HIP_ATTR_MULTIPROCESSOR_COUNT, device);
    info->unified_memory = get_attr(get_attribute, HIP_ATTR_INTEGRATED, device) != 0;
    info->current_clock_mhz = get_attr(get_attribute, HIP_ATTR_CLOCK_RATE, device) / 1000;
    info->feature_flags = info->unified_memory ? BE_FEAT_UNIFIED_MEMORY : 0;
    get_arch(handle, device, info);
    info->available = 1;
    return BE_OK;
}
#endif

int32_t be_hip_probe_index(uint32_t index, be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_HIP;

#if defined(__linux__) && !defined(__ANDROID__)
    void *handle = open_hip();
    if (!handle) return BE_ERR_UNAVAILABLE;
    int32_t result = probe_hip(handle, index, out_info);
    dlclose(handle);
    return result;
#else
    (void)index;
    return BE_ERR_UNAVAILABLE;
#endif
}

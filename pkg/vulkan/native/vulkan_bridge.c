/*
 * vulkan_bridge.c — Vulkan device discovery through the run-time loaded system loader.
 *
 * Needs neither the Vulkan SDK nor libbloodengine_vulkan, and opens no device, so `discover` stays cheap
 * and a machine without Vulkan only sees "unavailable".
 *
 * Licensed under the MIT License.
 */
#include "vulkan_bridge.h"

#include "../../../native/vulkan/vk_min_abi.h"

#include <stdio.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
static PFN_vkGetInstanceProcAddr open_loader(void **lib) {
    HMODULE h = LoadLibraryA("vulkan-1.dll");
    *lib = (void *)h;
    return h ? (PFN_vkGetInstanceProcAddr)(void *)GetProcAddress(h, "vkGetInstanceProcAddr") : NULL;
}
static void close_loader(void *lib) { if (lib) FreeLibrary((HMODULE)lib); }
#else
#include <dlfcn.h>
static PFN_vkGetInstanceProcAddr open_loader(void **lib) {
#if defined(__APPLE__)
    static const char *const names[] = {"libvulkan.1.dylib", "libMoltenVK.dylib"};
#else
    static const char *const names[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
    PFN_vkGetInstanceProcAddr fn = NULL;
    *lib = NULL;
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]) && !*lib; i++) *lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (*lib) *(void **)(&fn) = dlsym(*lib, "vkGetInstanceProcAddr");
    return fn;
}
static void close_loader(void *lib) { if (lib) dlclose(lib); }
#endif

#define MAX_DEVICES 16u

static int32_t describe(PFN_vkGetInstanceProcAddr gipa, VkInstance inst, uint32_t index, be_device_info_t *out) {
#define LOAD(f) PFN_##f f = (PFN_##f)gipa(inst, #f)
    LOAD(vkEnumeratePhysicalDevices);
    LOAD(vkGetPhysicalDeviceProperties);
    LOAD(vkGetPhysicalDeviceMemoryProperties);
    LOAD(vkGetPhysicalDeviceQueueFamilyProperties);
#undef LOAD
    if (!vkEnumeratePhysicalDevices || !vkGetPhysicalDeviceProperties || !vkGetPhysicalDeviceMemoryProperties ||
        !vkGetPhysicalDeviceQueueFamilyProperties) return BE_ERR_UNAVAILABLE;

    VkPhysicalDevice devs[MAX_DEVICES];
    uint32_t n = MAX_DEVICES;
    const VkResult r = vkEnumeratePhysicalDevices(inst, &n, devs);
    if (r < 0 || n > MAX_DEVICES) return BE_ERR_UNAVAILABLE;
    out->device_count = n;
    if (index >= n) return BE_ERR_UNAVAILABLE;

    VkPhysicalDeviceProperties p;
    memset(&p, 0, sizeof(p));
    vkGetPhysicalDeviceProperties(devs[index], &p);
    VkPhysicalDeviceMemoryProperties mem;
    memset(&mem, 0, sizeof(mem));
    vkGetPhysicalDeviceMemoryProperties(devs[index], &mem);
    VkQueueFamilyProperties qf[32];
    uint32_t qn = 32;
    memset(qf, 0, sizeof(qf));
    vkGetPhysicalDeviceQueueFamilyProperties(devs[index], &qn, qf);
    int compute = 0;
    for (uint32_t i = 0; i < qn && i < 32u; i++) compute |= qf[i].queueCount > 0u && (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT);

    uint64_t local = 0, other = 0;
    for (uint32_t i = 0; i < mem.memoryHeapCount && i < 16u; i++) {
        if (mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) local += mem.memoryHeaps[i].size;
        else other += mem.memoryHeaps[i].size;
    }
    out->compute_major = VK_API_VERSION_MAJOR(p.apiVersion);
    out->compute_minor = VK_API_VERSION_MINOR(p.apiVersion);
    out->sm_or_core_count = (uint32_t)p.deviceType;
    out->unified_memory = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) ? 1u : 0u;
    out->vram_bytes = local;
    out->host_ram_bytes = other ? other : local;
    out->feature_flags = out->unified_memory ? BE_FEAT_UNIFIED_MEMORY : 0u;
    while (out->name_len < sizeof(out->name) - 1 && p.deviceName[out->name_len]) out->name_len++;
    memcpy(out->name, p.deviceName, out->name_len);
    const int a = snprintf((char *)out->arch, sizeof(out->arch), "vulkan_%u.%u_%04x", out->compute_major, out->compute_minor, p.vendorID);
    out->arch_len = a > 0 ? (uint32_t)a : 0u;
    out->available = (p.apiVersion >= VK_API_VERSION_1_1 && compute) ? 1u : 0u;
    return out->available ? BE_OK : BE_ERR_UNAVAILABLE;
}

int32_t be_vulkan_probe_index(uint32_t index, be_device_info_t *out_info) {
    if (!out_info) return BE_ERR_INVALID_ARG;
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = BLOODENGINE_ABI_VERSION;
    out_info->backend_kind = BE_BACKEND_VULKAN;

    void *lib = NULL;
    int32_t rc = BE_ERR_UNAVAILABLE;
    const PFN_vkGetInstanceProcAddr gipa = open_loader(&lib);
    const PFN_vkCreateInstance create = gipa ? (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance") : NULL;
    if (create) {
        VkApplicationInfo app;
        VkInstanceCreateInfo ci;
        VkInstance inst = NULL;
        memset(&app, 0, sizeof(app));
        memset(&ci, 0, sizeof(ci));
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "BloodEngine";
        app.apiVersion = VK_API_VERSION_1_1;
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pApplicationInfo = &app;
        if (create(&ci, NULL, &inst) == VK_SUCCESS && inst) {
            rc = describe(gipa, inst, index, out_info);
            const PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)gipa(inst, "vkDestroyInstance");
            if (destroy) destroy(inst, NULL);
        }
    }
    close_loader(lib);
    return rc;
}

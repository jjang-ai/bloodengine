/*
 * vvm_mem_bridge.c — Vulkan device-memory bridge for the Blood VulkanVM
 * memory-control plane (port of Vulkan-VM's VulkanMemoryBackend).
 *
 * Dynamically loads the system Vulkan loader; no SDK headers, no link-time
 * Vulkan dependency. One context owns an instance + physical device +
 * queue-less memory-only VkDevice (one queue from a compute/graphics family
 * is requested so device creation succeeds on every 1.1 driver).
 *
 * Licensed under the MIT License.
 */
#include "vvm_mem_bridge.h"

#include <stdlib.h>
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
    size_t i;
    *lib = NULL;
    for (i = 0; i < sizeof(names) / sizeof(names[0]) && !*lib; i++) *lib = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (*lib) *(void **)(&fn) = dlsym(*lib, "vkGetInstanceProcAddr");
    return fn;
}
static void close_loader(void *lib) { if (lib) dlclose(lib); }
#endif

#define VVM_MAX_DEVICES 16u
#define VVM_MAX_QUEUE_FAMILIES 32u

typedef struct vvm_mem_ctx {
    void                    *lib;
    VkInstance               inst;
    VkPhysicalDevice         phys;
    VkDevice                 dev;
    VkPhysicalDeviceMemoryProperties mem_props;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkGetDeviceProcAddr   gdpa;
    PFN_vkDestroyInstance     destroy_instance;
    PFN_vkDestroyDevice       destroy_device;
    PFN_vkGetPhysicalDeviceMemoryProperties2 pfn_props2;
    PFN_vkAllocateMemory   allocate_memory;
    PFN_vkFreeMemory       free_memory;
    PFN_vkMapMemory        map_memory;
    PFN_vkUnmapMemory      unmap_memory;
    PFN_vkCreateBuffer     create_buffer;
    PFN_vkDestroyBuffer    destroy_buffer;
    PFN_vkBindBufferMemory2 bind_buffer_memory2;
    PFN_vkBindBufferMemory  bind_buffer_memory;
    PFN_vkGetBufferDeviceAddress get_buffer_device_address;
    uint32_t has_device_address;
} vvm_mem_ctx;

static vvm_mem_ctx *ctx_of(uint64_t h) {
    if (h == 0ULL) return NULL;
    return (vvm_mem_ctx *)(uintptr_t)h;
}

static void ctx_cleanup(vvm_mem_ctx *c) {
    if (!c) return;
    if (c->dev && c->destroy_device) c->destroy_device(c->dev, NULL);
    if (c->inst && c->destroy_instance) c->destroy_instance(c->inst, NULL);
    if (c->lib) close_loader(c->lib);
    free(c);
}

int32_t be_vvm_mem_open(uint32_t device_index, uint64_t *out_ctx) {
    if (!out_ctx) return -6;
    *out_ctx = 0ULL;

    void *lib = NULL;
    PFN_vkGetInstanceProcAddr gipa = open_loader(&lib);
    if (!gipa) { close_loader(lib); return -1; }

    PFN_vkCreateInstance create_instance =
        (PFN_vkCreateInstance)(void *)gipa(NULL, "vkCreateInstance");
    if (!create_instance) { close_loader(lib); return -2; }

    /* Request 1.2 when the loader supports it: core 1.2 device commands such
     * as vkGetBufferDeviceAddress are only exposed through vkGetDeviceProcAddr
     * when the instance API version is 1.2+. Fall back to 1.1 otherwise. */
    typedef VkResult (*PFN_vkEnumerateInstanceVersion)(uint32_t *);
    uint32_t inst_api = VK_API_VERSION_1_1;
    PFN_vkEnumerateInstanceVersion enum_ver =
        (PFN_vkEnumerateInstanceVersion)(void *)gipa(NULL, "vkEnumerateInstanceVersion");
    if (enum_ver) {
        uint32_t loader_ver = 0u;
        if (enum_ver(&loader_ver) == VK_SUCCESS && loader_ver >= VK_API_VERSION_1_2) {
            inst_api = VK_API_VERSION_1_2;
        }
    }

    VkApplicationInfo app;
    VkInstanceCreateInfo ci;
    VkInstance inst = VK_NULL_HANDLE;
    memset(&app, 0, sizeof(app));
    memset(&ci, 0, sizeof(ci));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "BloodEngine";
    app.apiVersion = inst_api;
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    if (create_instance(&ci, NULL, &inst) != VK_SUCCESS || !inst) {
        close_loader(lib);
        return -2;
    }

    vvm_mem_ctx *c = (vvm_mem_ctx *)calloc(1, sizeof(vvm_mem_ctx));
    if (!c) {
        PFN_vkDestroyInstance di = (PFN_vkDestroyInstance)(void *)gipa(inst, "vkDestroyInstance");
        if (di) di(inst, NULL);
        close_loader(lib);
        return -7;
    }
    c->lib = lib;
    c->inst = inst;
    c->gipa = gipa;
    c->destroy_instance = (PFN_vkDestroyInstance)(void *)gipa(inst, "vkDestroyInstance");

    PFN_vkEnumeratePhysicalDevices enum_phys =
        (PFN_vkEnumeratePhysicalDevices)(void *)gipa(inst, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties get_props =
        (PFN_vkGetPhysicalDeviceProperties)(void *)gipa(inst, "vkGetPhysicalDeviceProperties");
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qf =
        (PFN_vkGetPhysicalDeviceQueueFamilyProperties)(void *)gipa(inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem =
        (PFN_vkGetPhysicalDeviceMemoryProperties)(void *)gipa(inst, "vkGetPhysicalDeviceMemoryProperties");
    PFN_vkGetPhysicalDeviceFeatures2 get_feat2 =
        (PFN_vkGetPhysicalDeviceFeatures2)(void *)gipa(inst, "vkGetPhysicalDeviceFeatures2");
    PFN_vkCreateDevice create_device =
        (PFN_vkCreateDevice)(void *)gipa(inst, "vkCreateDevice");
    if (!enum_phys || !get_props || !get_qf || !get_mem || !create_device) {
        ctx_cleanup(c);
        return -2;
    }

    VkPhysicalDevice phys_list[VVM_MAX_DEVICES];
    uint32_t n = VVM_MAX_DEVICES;
    VkResult r = enum_phys(inst, &n, phys_list);
    if (r != VK_SUCCESS || n > VVM_MAX_DEVICES || device_index >= n) {
        ctx_cleanup(c);
        return -3;
    }
    VkPhysicalDevice phys = phys_list[device_index];
    c->phys = phys;

    /* Pick a queue family: compute-capable preferred, else first with queues. */
    VkQueueFamilyProperties qf[VVM_MAX_QUEUE_FAMILIES];
    uint32_t qn = VVM_MAX_QUEUE_FAMILIES;
    memset(qf, 0, sizeof(qf));
    get_qf(phys, &qn, qf);
    if (qn > VVM_MAX_QUEUE_FAMILIES) qn = VVM_MAX_QUEUE_FAMILIES;
    int32_t family = -1;
    uint32_t i;
    for (i = 0; i < qn; i++) {
        if (qf[i].queueCount > 0u && (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) { family = (int32_t)i; break; }
    }
    for (i = 0; family < 0 && i < qn; i++) {
        if (qf[i].queueCount > 0u) family = (int32_t)i;
    }
    if (family < 0) {
        ctx_cleanup(c);
        return -4;
    }

    VkPhysicalDeviceProperties props;
    memset(&props, 0, sizeof(props));
    get_props(phys, &props);
    int has_v12 = props.apiVersion >= VK_API_VERSION_1_2 && inst_api >= VK_API_VERSION_1_2;

    /* HARDENING over C++: the C++ chained the 1.2 features struct into
     * vkGetPhysicalDeviceFeatures2 unconditionally; on a 1.1 device that is
     * invalid usage. Query it only when the physical device is 1.2+. */
    VkPhysicalDeviceVulkan12Features f12;
    memset(&f12, 0, sizeof(f12));
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    uint32_t bda = 0u;
    if (has_v12 && get_feat2) {
        VkPhysicalDeviceFeatures2 f2;
        memset(&f2, 0, sizeof(f2));
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.pNext = &f12;
        get_feat2(phys, &f2);
        bda = f12.bufferDeviceAddress != VK_FALSE ? 1u : 0u;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    VkDeviceCreateInfo dci;
    VkDevice dev = VK_NULL_HANDLE;
    memset(&qci, 0, sizeof(qci));
    memset(&dci, 0, sizeof(dci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = (uint32_t)family;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &prio;
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    if (bda != 0u) {
        /* Enable bufferDeviceAddress (all other 1.2 features stay off). */
        memset(&f12, 0, sizeof(f12));
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f12.bufferDeviceAddress = VK_TRUE;
        dci.pNext = &f12;
    }
    c->gdpa = (PFN_vkGetDeviceProcAddr)(void *)gipa(inst, "vkGetDeviceProcAddr");
    if (!c->gdpa) {
        ctx_cleanup(c);
        return -5;
    }
    if (create_device(phys, &dci, NULL, &dev) != VK_SUCCESS || !dev) {
        ctx_cleanup(c);
        return -5;
    }
    c->dev = dev;
    c->has_device_address = bda;
    /* Resolve destroy first so every later error path frees the device. */
    c->destroy_device = (PFN_vkDestroyDevice)(void *)c->gdpa(dev, "vkDestroyDevice");
    c->allocate_memory = (PFN_vkAllocateMemory)(void *)c->gdpa(dev, "vkAllocateMemory");
    c->free_memory = (PFN_vkFreeMemory)(void *)c->gdpa(dev, "vkFreeMemory");
    c->map_memory = (PFN_vkMapMemory)(void *)c->gdpa(dev, "vkMapMemory");
    c->unmap_memory = (PFN_vkUnmapMemory)(void *)c->gdpa(dev, "vkUnmapMemory");
    c->create_buffer = (PFN_vkCreateBuffer)(void *)c->gdpa(dev, "vkCreateBuffer");
    c->destroy_buffer = (PFN_vkDestroyBuffer)(void *)c->gdpa(dev, "vkDestroyBuffer");
    c->bind_buffer_memory2 = (PFN_vkBindBufferMemory2)(void *)c->gdpa(dev, "vkBindBufferMemory2");
    c->bind_buffer_memory = (PFN_vkBindBufferMemory)(void *)c->gdpa(dev, "vkBindBufferMemory");
    c->get_buffer_device_address = (PFN_vkGetBufferDeviceAddress)(void *)c->gdpa(dev, "vkGetBufferDeviceAddress");
    if (!c->destroy_device || !c->allocate_memory || !c->free_memory || !c->map_memory ||
        !c->unmap_memory || !c->create_buffer || !c->destroy_buffer ||
        (!c->bind_buffer_memory2 && !c->bind_buffer_memory)) {
        ctx_cleanup(c);
        return -5;
    }
    if (!bda) c->get_buffer_device_address = NULL;

    memset(&c->mem_props, 0, sizeof(c->mem_props));
    get_mem(phys, &c->mem_props);
    c->pfn_props2 = (PFN_vkGetPhysicalDeviceMemoryProperties2)(void *)gipa(inst, "vkGetPhysicalDeviceMemoryProperties2");

    *out_ctx = (uint64_t)(uintptr_t)c;
    return 0;
}

void be_vvm_mem_close(uint64_t ctx) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (c) ctx_cleanup(c);
}

uint32_t be_vvm_mem_heap_count(uint64_t ctx) {
    vvm_mem_ctx *c = ctx_of(ctx);
    return c ? c->mem_props.memoryHeapCount : 0u;
}

uint64_t be_vvm_mem_heap_size(uint64_t ctx, uint32_t index) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (!c || index >= c->mem_props.memoryHeapCount) return 0ULL;
    return c->mem_props.memoryHeaps[index].size;
}

uint32_t be_vvm_mem_heap_flags(uint64_t ctx, uint32_t index) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (!c || index >= c->mem_props.memoryHeapCount) return 0u;
    return (uint32_t)c->mem_props.memoryHeaps[index].flags;
}

uint32_t be_vvm_mem_type_count(uint64_t ctx) {
    vvm_mem_ctx *c = ctx_of(ctx);
    return c ? c->mem_props.memoryTypeCount : 0u;
}

uint32_t be_vvm_mem_type_heap(uint64_t ctx, uint32_t index) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (!c || index >= c->mem_props.memoryTypeCount) return 0u;
    return c->mem_props.memoryTypes[index].heapIndex;
}

uint32_t be_vvm_mem_type_flags(uint64_t ctx, uint32_t index) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (!c || index >= c->mem_props.memoryTypeCount) return 0u;
    return (uint32_t)c->mem_props.memoryTypes[index].propertyFlags;
}

int32_t be_vvm_mem_type_host_visible(uint64_t ctx, uint32_t index) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (!c || index >= c->mem_props.memoryTypeCount) return 0;
    return (c->mem_props.memoryTypes[index].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u ? 1 : 0;
}

void be_vvm_mem_budget(uint64_t ctx, uint32_t heap_index, be_vvm_budget_t *out) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!c || !c->pfn_props2 || heap_index >= VK_MAX_MEMORY_HEAPS) return;

    VkPhysicalDeviceMemoryProperties2 props2;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget;
    memset(&props2, 0, sizeof(props2));
    memset(&budget, 0, sizeof(budget));
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    props2.pNext = &budget;
    c->pfn_props2(c->phys, &props2);
    out->budget_bytes = (uint64_t)budget.heapBudget[heap_index];
    out->used_bytes = (uint64_t)budget.heapUsage[heap_index];
    out->valid = out->budget_bytes != 0ULL ? 1u : 0u;
}

uint64_t be_vvm_mem_allocate(uint64_t ctx, uint64_t size, uint32_t type_index,
                             uint32_t chain_mask, float priority,
                             uint64_t dedicated_for, int32_t *out_error) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (out_error) *out_error = 0;
    if (!c || !c->allocate_memory) {
        if (out_error) *out_error = -1;
        return 0ULL;
    }

    /* These must outlive the vkAllocateMemory call: the pNext chain points
     * at them (RADV gfx1151 crashed on a dangling chain). */
    VkMemoryAllocateFlagsInfo flags_info;
    VkMemoryPriorityAllocateInfoEXT priority_info;
    VkMemoryDedicatedAllocateInfo dedicated_info;
    VkExportMemoryAllocateInfo export_info;
    VkMemoryAllocateInfo alloc_info;
    memset(&flags_info, 0, sizeof(flags_info));
    memset(&priority_info, 0, sizeof(priority_info));
    memset(&dedicated_info, 0, sizeof(dedicated_info));
    memset(&export_info, 0, sizeof(export_info));
    memset(&alloc_info, 0, sizeof(alloc_info));

    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    priority_info.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
    priority_info.priority = priority;
    dedicated_info.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dedicated_info.buffer = (VkBuffer)dedicated_for;
    export_info.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
#if defined(_WIN32)
    export_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
    export_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif

    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = (VkDeviceSize)size;
    alloc_info.memoryTypeIndex = type_index;

    /* Chain (tail -> head): priority, device-address flags, dedicated hint,
     * export. Export is head-most: an exported dedicated allocation carries
     * both requirements. Order mirrors the C++ (RADV gfx1151 comment). */
    void *tail = NULL;
    if ((chain_mask & 1u) != 0u) {
        priority_info.pNext = tail;
        tail = &priority_info;
    }
    void *no_dedicated_head = tail;
    if ((chain_mask & 2u) != 0u) {
        flags_info.pNext = tail;
        no_dedicated_head = &flags_info;
    }
    if ((chain_mask & 4u) != 0u) {
        dedicated_info.pNext = no_dedicated_head;
        alloc_info.pNext = &dedicated_info;
    } else {
        alloc_info.pNext = no_dedicated_head;
    }
    if ((chain_mask & 8u) != 0u) {
        export_info.pNext = alloc_info.pNext;
        alloc_info.pNext = &export_info;
    }

    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkResult result = c->allocate_memory(c->dev, &alloc_info, NULL, &memory);
    if (result != VK_SUCCESS) {
        if (out_error) *out_error = (int32_t)result;
        return 0ULL;
    }
    return (uint64_t)memory;
}

void be_vvm_mem_free(uint64_t ctx, uint64_t mem) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (c && c->free_memory && mem != 0ULL) {
        c->free_memory(c->dev, (VkDeviceMemory)mem, NULL);
    }
}

uint64_t be_vvm_mem_map(uint64_t ctx, uint64_t mem, int32_t *out_ok) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (out_ok) *out_ok = 0;
    if (!c || !c->map_memory || mem == 0ULL) return 0ULL;
    void *ptr = NULL;
    VkResult result = c->map_memory(c->dev, (VkDeviceMemory)mem, 0ULL, VK_WHOLE_SIZE, 0u, &ptr);
    if (result != VK_SUCCESS || !ptr) return 0ULL;
    if (out_ok) *out_ok = 1;
    return (uint64_t)(uintptr_t)ptr;
}

void be_vvm_mem_unmap(uint64_t ctx, uint64_t mem) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (c && c->unmap_memory && mem != 0ULL) {
        c->unmap_memory(c->dev, (VkDeviceMemory)mem);
    }
}

static int32_t bind_buffer_raw(vvm_mem_ctx *c, VkBuffer buf, VkDeviceMemory memory, VkDeviceSize offset) {
    if (c->bind_buffer_memory2) {
        VkBindBufferMemoryInfo bind;
        memset(&bind, 0, sizeof(bind));
        bind.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
        bind.buffer = buf;
        bind.memory = memory;
        bind.memoryOffset = offset;
        return c->bind_buffer_memory2(c->dev, 1u, &bind);
    }
    if (c->bind_buffer_memory) {
        return c->bind_buffer_memory(c->dev, buf, memory, offset);
    }
    return -3; /* VK_ERROR_INITIALIZATION_FAILED */
}

uint64_t be_vvm_mem_create_buffer(uint64_t ctx, uint64_t mem, uint64_t offset,
                                  uint64_t size, uint64_t usage_bits,
                                  uint32_t exportable, int32_t *out_error) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (out_error) *out_error = 0;
    if (!c || !c->create_buffer) {
        if (out_error) *out_error = -1;
        return 0ULL;
    }

    VkExternalMemoryBufferCreateInfo ext_info;
    VkBufferCreateInfo info;
    memset(&ext_info, 0, sizeof(ext_info));
    memset(&info, 0, sizeof(info));
    ext_info.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
#if defined(_WIN32)
    ext_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
    ext_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif

    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = (VkDeviceSize)size;
    info.usage = (VkFlags)usage_bits;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (exportable != 0u) info.pNext = &ext_info;

    VkBuffer buffer = VK_NULL_HANDLE;
    VkResult result = c->create_buffer(c->dev, &info, NULL, &buffer);
    if (result != VK_SUCCESS) {
        if (out_error) *out_error = (int32_t)result;
        return 0ULL;
    }
    if (mem != 0ULL) {
        result = bind_buffer_raw(c, buffer, (VkDeviceMemory)mem, (VkDeviceSize)offset);
        if (result != VK_SUCCESS) {
            if (out_error) *out_error = (int32_t)result;
            c->destroy_buffer(c->dev, buffer, NULL);
            return 0ULL;
        }
    }
    return (uint64_t)buffer;
}

int32_t be_vvm_mem_bind_buffer(uint64_t ctx, uint64_t buf, uint64_t mem) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (!c || buf == 0ULL || mem == 0ULL) return 0;
    if (!c->bind_buffer_memory2 && !c->bind_buffer_memory) return 0;
    return bind_buffer_raw(c, (VkBuffer)buf, (VkDeviceMemory)mem, 0ULL) == VK_SUCCESS ? 1 : 0;
}

void be_vvm_mem_destroy_buffer(uint64_t ctx, uint64_t buf) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (c && c->destroy_buffer && buf != 0ULL) {
        c->destroy_buffer(c->dev, (VkBuffer)buf, NULL);
    }
}

uint64_t be_vvm_mem_buffer_device_address(uint64_t ctx, uint64_t buf) {
    vvm_mem_ctx *c = ctx_of(ctx);
    if (!c || !c->get_buffer_device_address || buf == 0ULL) return 0ULL;
    VkBufferDeviceAddressInfo info;
    memset(&info, 0, sizeof(info));
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = (VkBuffer)buf;
    return (uint64_t)c->get_buffer_device_address(c->dev, &info);
}

int32_t be_vvm_mem_has_device_address(uint64_t ctx) {
    vvm_mem_ctx *c = ctx_of(ctx);
    return c ? (c->has_device_address ? 1 : 0) : 0;
}

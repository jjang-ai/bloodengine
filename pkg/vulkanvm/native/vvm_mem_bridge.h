/*
 * vvm_mem_bridge.h — Vulkan device-memory bridge for the Blood VulkanVM
 * memory-control plane.
 *
 * Self-contained: the Vulkan ABI subset below is declared here so the bridge
 * needs neither the Vulkan SDK headers nor a link-time Vulkan dependency.
 * The system loader (vulkan-1.dll / libvulkan.so.1 / libvulkan.1.dylib /
 * libMoltenVK.dylib) is opened at runtime.
 *
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_VVM_MEM_BRIDGE_H
#define BLOODENGINE_VVM_MEM_BRIDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================== */
/* Vulkan ABI subset (big-endian-free, source-compatible with <vulkan.h>)     */
/* ========================================================================== */

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef uint64_t VkDeviceAddress;
typedef uint32_t VkExternalMemoryHandleTypeFlags;
typedef uint32_t VkMemoryAllocateFlags;
typedef int32_t  VkResult;
typedef int32_t  VkStructureType;

#define VK_NULL_HANDLE 0
#define VK_TRUE  1u
#define VK_FALSE 0u
#define VK_SUCCESS 0
#define VK_WHOLE_SIZE (~0ULL)

#define VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256u
#define VK_UUID_SIZE 16u
#define VK_MAX_MEMORY_TYPES 32u
#define VK_MAX_MEMORY_HEAPS 16u

#define VK_MAKE_API_VERSION(variant, major, minor, patch) \
    ((((uint32_t)(variant)) << 29) | (((uint32_t)(major)) << 22) | (((uint32_t)(minor)) << 12) | ((uint32_t)(patch)))
#define VK_API_VERSION_1_1 VK_MAKE_API_VERSION(0, 1, 1, 0)
#define VK_API_VERSION_1_2 VK_MAKE_API_VERSION(0, 1, 2, 0)

typedef struct VkInstance_T*       VkInstance;
typedef struct VkPhysicalDevice_T* VkPhysicalDevice;
typedef struct VkDevice_T*         VkDevice;
typedef struct VkQueue_T*          VkQueue;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkBuffer;

/* sType values (core + the extensions the memory backend uses). */
#define VK_STRUCTURE_TYPE_APPLICATION_INFO                               0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO                           1
#define VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO                       2
#define VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO                             3
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO                           5
#define VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO                             12
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES            51
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2                     1000059000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2            1000059006
#define VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO                     1000060000
#define VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO             1000072000
#define VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO                    1000072002
#define VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO                 1000127001
#define VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO                        1000157000
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT   1000237000
#define VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT              1000238001
#define VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO                     1000244001

/* Flags (universal vocabulary used by the Blood pool policy). */
#define VK_QUEUE_GRAPHICS_BIT 0x00000001u
#define VK_QUEUE_COMPUTE_BIT  0x00000002u

#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT  0x00000001u
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT  0x00000002u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004u
#define VK_MEMORY_PROPERTY_HOST_CACHED_BIT   0x00000008u

#define VK_MEMORY_HEAP_DEVICE_LOCAL_BIT 0x00000001u

#define VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT 0x00000002u

#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT      0x00000001u
#define VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT   0x00000002u

#define VK_SHARING_MODE_EXCLUSIVE 0

typedef struct VkApplicationInfo {
    VkStructureType sType;
    const void*     pNext;
    const char*     pApplicationName;
    uint32_t        applicationVersion;
    const char*     pEngineName;
    uint32_t        engineVersion;
    uint32_t        apiVersion;
} VkApplicationInfo;

typedef struct VkInstanceCreateInfo {
    VkStructureType          sType;
    const void*              pNext;
    VkFlags                  flags;
    const VkApplicationInfo* pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char* const*       ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char* const*       ppEnabledExtensionNames;
} VkInstanceCreateInfo;

/* Fully sized so the driver's whole-struct write stays in bounds:
 * limits (504 B, 8-byte aligned at offset 296) + sparseProperties (20 B)
 * fit inside the 72 x 8-byte reserve. */
typedef struct VkPhysicalDeviceProperties {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char     deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t  pipelineCacheUUID[VK_UUID_SIZE];
    uint64_t limits_and_sparse[72];
} VkPhysicalDeviceProperties;

typedef struct VkPhysicalDeviceFeatures2 {
    VkStructureType sType;
    void*           pNext;
    VkBool32        features[55];
} VkPhysicalDeviceFeatures2;

/* VkPhysicalDeviceVulkan12Features: 47 Bool32 features; bufferDeviceAddress
 * is the 39th (index 38). */
typedef struct VkPhysicalDeviceVulkan12Features {
    VkStructureType sType;
    void*           pNext;
    VkBool32        before_buffer_device_address[38];
    VkBool32        bufferDeviceAddress;
    VkBool32        after_buffer_device_address[8];
} VkPhysicalDeviceVulkan12Features;

typedef struct VkExtent3D {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} VkExtent3D;

typedef struct VkQueueFamilyProperties {
    VkFlags    queueFlags;
    uint32_t   queueCount;
    uint32_t   timestampValidBits;
    VkExtent3D minImageTransferGranularity;
} VkQueueFamilyProperties;

typedef struct VkMemoryType {
    VkFlags  propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct VkMemoryHeap {
    VkDeviceSize size;
    VkFlags      flags;
} VkMemoryHeap;

typedef struct VkPhysicalDeviceMemoryProperties {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef struct VkPhysicalDeviceMemoryProperties2 {
    VkStructureType                    sType;
    void*                              pNext;
    VkPhysicalDeviceMemoryProperties   memoryProperties;
} VkPhysicalDeviceMemoryProperties2;

typedef struct VkPhysicalDeviceMemoryBudgetPropertiesEXT {
    VkStructureType sType;
    void*           pNext;
    VkDeviceSize    heapBudget[VK_MAX_MEMORY_HEAPS];
    VkDeviceSize    heapUsage[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryBudgetPropertiesEXT;

typedef struct VkDeviceQueueCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    uint32_t        queueFamilyIndex;
    uint32_t        queueCount;
    const float*    pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct VkDeviceCreateInfo {
    VkStructureType                sType;
    const void*                    pNext;
    VkFlags                        flags;
    uint32_t                       queueCreateInfoCount;
    const VkDeviceQueueCreateInfo* pQueueCreateInfos;
    uint32_t                       enabledLayerCount;
    const char* const*             ppEnabledLayerNames;
    uint32_t                       enabledExtensionCount;
    const char* const*             ppEnabledExtensionNames;
    const void*                    pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct VkBufferCreateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkFlags         flags;
    VkDeviceSize    size;
    VkFlags         usage;
    uint32_t        sharingMode;
    uint32_t        queueFamilyIndexCount;
    const uint32_t* pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct VkMemoryAllocateInfo {
    VkStructureType sType;
    const void*     pNext;
    VkDeviceSize    allocationSize;
    uint32_t        memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct VkMemoryAllocateFlagsInfo {
    VkStructureType      sType;
    const void*          pNext;
    VkMemoryAllocateFlags flags;
    uint32_t             deviceMask;
} VkMemoryAllocateFlagsInfo;

typedef struct VkMemoryDedicatedAllocateInfo {
    VkStructureType sType;
    const void*     pNext;
    uint64_t        image;  /* VkImage; unused (0) */
    VkBuffer        buffer;
} VkMemoryDedicatedAllocateInfo;

typedef struct VkMemoryPriorityAllocateInfoEXT {
    VkStructureType sType;
    const void*     pNext;
    float           priority;
} VkMemoryPriorityAllocateInfoEXT;

typedef struct VkExportMemoryAllocateInfo {
    VkStructureType                 sType;
    const void*                     pNext;
    VkExternalMemoryHandleTypeFlags handleTypes;
} VkExportMemoryAllocateInfo;

typedef struct VkExternalMemoryBufferCreateInfo {
    VkStructureType                 sType;
    const void*                     pNext;
    VkExternalMemoryHandleTypeFlags handleTypes;
} VkExternalMemoryBufferCreateInfo;

typedef struct VkBindBufferMemoryInfo {
    VkStructureType sType;
    const void*     pNext;
    VkBuffer        buffer;
    VkDeviceMemory  memory;
    VkDeviceSize    memoryOffset;
} VkBindBufferMemoryInfo;

typedef struct VkBufferDeviceAddressInfo {
    VkStructureType sType;
    const void*     pNext;
    VkBuffer        buffer;
} VkBufferDeviceAddressInfo;

/* Function pointers resolved through the loader. */
typedef void (*PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (*PFN_vkGetInstanceProcAddr)(VkInstance, const char*);
typedef PFN_vkVoidFunction (*PFN_vkGetDeviceProcAddr)(VkDevice, const char*);
typedef VkResult (*PFN_vkCreateInstance)(const VkInstanceCreateInfo*, const void*, VkInstance*);
typedef void (*PFN_vkDestroyInstance)(VkInstance, const void*);
typedef VkResult (*PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t*, VkPhysicalDevice*);
typedef void (*PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
typedef void (*PFN_vkGetPhysicalDeviceFeatures2)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
typedef void (*PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t*, VkQueueFamilyProperties*);
typedef void (*PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
typedef void (*PFN_vkGetPhysicalDeviceMemoryProperties2)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);
typedef VkResult (*PFN_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo*, const void*, VkDevice*);
typedef void (*PFN_vkDestroyDevice)(VkDevice, const void*);
typedef VkResult (*PFN_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo*, const void*, VkBuffer*);
typedef void (*PFN_vkDestroyBuffer)(VkDevice, VkBuffer, const void*);
typedef VkResult (*PFN_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo*, const void*, VkDeviceMemory*);
typedef void (*PFN_vkFreeMemory)(VkDevice, VkDeviceMemory, const void*);
typedef VkResult (*PFN_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
typedef void (*PFN_vkUnmapMemory)(VkDevice, VkDeviceMemory);
typedef VkResult (*PFN_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
typedef VkResult (*PFN_vkBindBufferMemory2)(VkDevice, uint32_t, const VkBindBufferMemoryInfo*);
typedef VkDeviceAddress (*PFN_vkGetBufferDeviceAddress)(VkDevice, const VkBufferDeviceAddressInfo*);

/* ========================================================================== */
/* Bridge C ABI (symbols: be_vvm_mem_*)                                       */
/* ========================================================================== */

/* Budget snapshot (`BackendBudget`). valid == 0 when the driver reports no
 * VK_EXT_memory_budget data for the heap. */
typedef struct be_vvm_budget_t {
    uint64_t budget_bytes;
    uint64_t used_bytes;
    uint32_t valid;
    uint32_t _pad;
} be_vvm_budget_t;

/* Chain-order mask bits computed by Blood (allocate_chain_mask):
 *   1 = VkMemoryPriorityAllocateInfoEXT (priority > 0)
 *   2 = VkMemoryAllocateFlagsInfo (device_address)
 *   4 = VkMemoryDedicatedAllocateInfo (dedicated_for != 0)
 *   8 = VkExportMemoryAllocateInfo (exportable)
 * The bridge builds tail -> head in the order 1, 2, 4, 8 (export head-most). */

/* Open a memory-only VkDevice on physical device `device_index` (loader
 * enumeration order). Writes the context handle to *out_ctx; returns 0 on
 * success, negative on failure. */
int32_t  be_vvm_mem_open(uint32_t device_index, uint64_t *out_ctx);
void     be_vvm_mem_close(uint64_t ctx);

uint32_t be_vvm_mem_heap_count(uint64_t ctx);
uint64_t be_vvm_mem_heap_size(uint64_t ctx, uint32_t index);
uint32_t be_vvm_mem_heap_flags(uint64_t ctx, uint32_t index);
uint32_t be_vvm_mem_type_count(uint64_t ctx);
uint32_t be_vvm_mem_type_heap(uint64_t ctx, uint32_t index);
uint32_t be_vvm_mem_type_flags(uint64_t ctx, uint32_t index);
int32_t  be_vvm_mem_type_host_visible(uint64_t ctx, uint32_t index);
void     be_vvm_mem_budget(uint64_t ctx, uint32_t heap_index, be_vvm_budget_t *out);

/* BackendMemory handles are opaque VkDeviceMemory tokens (0 == failure).
 * On failure *out_error carries the raw (native) VkResult; Blood encodes it
 * with the shared encode_backend_error convention. */
uint64_t be_vvm_mem_allocate(uint64_t ctx, uint64_t size, uint32_t type_index,
                             uint32_t chain_mask, float priority,
                             uint64_t dedicated_for, int32_t *out_error);
void     be_vvm_mem_free(uint64_t ctx, uint64_t mem);
/* Returns the host pointer as an integer (0 on failure); *out_ok is 1 on
 * success and 0 when the memory is not host-visible or mapping failed. */
uint64_t be_vvm_mem_map(uint64_t ctx, uint64_t mem, int32_t *out_ok);
void     be_vvm_mem_unmap(uint64_t ctx, uint64_t mem);

/* BackendBuffer handles are opaque VkBuffer tokens (0 == failure).
 * mem == 0 creates an UNBOUND buffer (dedicated-allocation flow). */
uint64_t be_vvm_mem_create_buffer(uint64_t ctx, uint64_t mem, uint64_t offset,
                                  uint64_t size, uint64_t usage_bits,
                                  uint32_t exportable, int32_t *out_error);
int32_t  be_vvm_mem_bind_buffer(uint64_t ctx, uint64_t buf, uint64_t mem);
void     be_vvm_mem_destroy_buffer(uint64_t ctx, uint64_t buf);
uint64_t be_vvm_mem_buffer_device_address(uint64_t ctx, uint64_t buf);
int32_t  be_vvm_mem_has_device_address(uint64_t ctx);

#ifdef __cplusplus
}
#endif

#endif /* BLOODENGINE_VVM_MEM_BRIDGE_H */

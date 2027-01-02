/*
 * vk_context.h — run-time loaded Vulkan 1.1 compute context: device choice, buffers, uploads, pipelines.
 *
 * Needs no Vulkan SDK and no optional device feature. Every failure throws std::runtime_error; the C entry
 * points turn that into a be_status_t.
 *
 * Licensed under the MIT License.
 */
#ifndef BLOODENGINE_VULKAN_CONTEXT_H
#define BLOODENGINE_VULKAN_CONTEXT_H

#include "bloodengine_abi.h"
#include "embedded_shaders.h"
#include "vk_min_abi.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX /* windows.h's min/max macros break std::min/std::max below */
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace bloodengine::vulkan {

inline uint64_t env_u64(const char* name, uint64_t def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    return (*end == '\0' && v[0] != '-') ? n : def;
}

struct Unavailable : std::runtime_error { using std::runtime_error::runtime_error; };
struct OutOfMemory : std::runtime_error { using std::runtime_error::runtime_error; };

inline void vk_check(VkResult r, const char* what) {
    if (r == VK_SUCCESS) return;
    const std::string m = std::string(what) + " failed (VkResult " + std::to_string(r) + ")";
    if (r == -1 || r == -2) throw OutOfMemory(m);
    throw std::runtime_error(m);
}

/* Where a buffer lives. Device = weights, caches, scratch. Upload = written by the CPU each step.
 * Readback = read by the CPU, so cached memory is preferred. */
enum class Mem { Device, Upload, Readback };

struct Buf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE; /* 0 when the memory belongs to a weight block */
    VkDeviceSize size = 0;
    uint8_t* mapped = nullptr;
    bool coherent = true;
};

enum PipeId : uint32_t {
    PIPE_LINEAR, PIPE_LINEAR_WIDE, PIPE_LINEAR_SPLITK, PIPE_LINEAR_COOPMAT, PIPE_EMBED, PIPE_ADD_BIAS, PIPE_RMSNORM, PIPE_ROPE_KV, PIPE_SDPA,
    PIPE_ROPE_KV_F16, PIPE_SDPA_F16, PIPE_SDPA_PARTS, PIPE_SDPA_PARTS_F16, PIPE_SDPA_JOIN,
    PIPE_SWIGLU, PIPE_GEGLU, PIPE_RESIDUAL_ADD, PIPE_ARGMAX,
    PIPE_EXPERT_CHOOSE, PIPE_EXPERT_LINEAR, PIPE_EXPERT_LINEAR_SPLITK, PIPE_EXPERT_ADD,
    PIPE_QWEN4_CONV1D_SILU, PIPE_QWEN4_GDN_RECURRENCE, PIPE_QWEN4_GATED_RMSNORM,
    PIPE_QWEN4_HC_NORM, PIPE_QWEN4_HC_MIX, PIPE_QWEN4_HC_INJECT, PIPE_QWEN4_ACT_ADD, PIPE_COUNT
};

#define BE_VK_INSTANCE_FUNCS(X) \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkGetPhysicalDeviceMemoryProperties) \
    X(vkCreateDevice) X(vkGetDeviceProcAddr)

#define BE_VK_DEVICE_FUNCS(X) \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) \
    X(vkAllocateMemory) X(vkFreeMemory) X(vkBindBufferMemory) X(vkMapMemory) X(vkInvalidateMappedMemoryRanges) X(vkCreateShaderModule) \
    X(vkDestroyShaderModule) X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout) \
    X(vkDestroyPipelineLayout) X(vkCreateComputePipelines) X(vkDestroyPipeline) X(vkCreateDescriptorPool) \
    X(vkDestroyDescriptorPool) X(vkAllocateDescriptorSets) X(vkResetDescriptorPool) X(vkUpdateDescriptorSets) \
    X(vkCreateCommandPool) X(vkDestroyCommandPool) X(vkAllocateCommandBuffers) X(vkFreeCommandBuffers) \
    X(vkBeginCommandBuffer) X(vkEndCommandBuffer) X(vkCmdBindPipeline) X(vkCmdBindDescriptorSets) \
    X(vkCmdPushConstants) X(vkCmdDispatch) X(vkCmdPipelineBarrier) X(vkCmdCopyBuffer) X(vkCreateFence) \
    X(vkDestroyFence) X(vkResetFences) X(vkWaitForFences) X(vkQueueSubmit) X(vkQueueWaitIdle)

class Context {
public:
    /* Limits the shaders and the splitting of big matrices depend on. */
    struct CoopMatShape {
        uint32_t M = 0, N = 0, K = 0;
        uint32_t a_type = 0, b_type = 0, c_type = 0, r_type = 0;
        uint32_t scope = 0;
    };
    struct Caps {
        uint32_t api_version = 0, vendor_id = 0, device_id = 0;
        uint32_t subgroup_size = 0, subgroup_ops = 0;
        uint32_t min_subgroup_size = 0, max_subgroup_size = 0, max_compute_workgroup_subgroups = 0;
        bool subgroup_size_control = false, compute_full_subgroups = false, required_subgroup_size_compute = false;
        bool vulkan_memory_model = false;
        bool storage_16bit = false, storage_8bit = false;
        bool shader_fp16 = false, shader_int8 = false;
        bool fp16_nearest = false; /* a shader can ask for FP16 results rounded to the nearest value */
        bool int_dot_product = false;
        bool int_dot_mixed = false; /* signed times unsigned bytes in hardware. AMD: RDNA3 and newer */
        bool shader_bf16 = false, bf16_dot = false, bf16_coopmat = false;
        bool coop_matrix = false;
        std::vector<CoopMatShape> coop_shapes;

        std::string summary() const {
            char buf[384];
            std::snprintf(
                buf, sizeof(buf),
                "api=%u.%u vendor=0x%04x device=0x%04x subgroup=%u(ctrl=%d,%u..%u) "
                "fp16=%d(nearest=%d) int8=%d s16=%d s8=%d dot=%d(mixed=%d) bf16=%d(dot=%d,cm=%d) coopmat=%d(shapes=%zu)",
                VK_API_VERSION_MAJOR(api_version), VK_API_VERSION_MINOR(api_version),
                vendor_id & 0xFFFFFFu, device_id & 0xFFFFu,
                subgroup_size, int(subgroup_size_control), min_subgroup_size, max_subgroup_size,
                int(shader_fp16), int(fp16_nearest), int(shader_int8), int(storage_16bit), int(storage_8bit),
                int(int_dot_product), int(int_dot_mixed), int(shader_bf16), int(bf16_dot), int(bf16_coopmat),
                int(coop_matrix), coop_shapes.size());
            return buf;
        }
    };

    uint64_t max_buffer = 0;
    uint32_t sdpa_parts = 0;
    uint32_t max_groups_x() const { return max_groups_[0]; }
    uint64_t device_bytes = 0, host_bytes = 0; /* memory in use, by kind of heap */
    be_device_info_t info{};
    Caps caps{};
    uint32_t cm_m = 0, cm_n = 0, cm_k = 0, cm_sg = 0;
    bool coopmat_ready = false;   /* the card offers cooperative matrices and they aren't switched off */
    bool coopmat_allowed = false; /* set by a model for a step that only reads a prompt */

    explicit Context(bool with_device = true) {
        try { init(with_device); } catch (...) { destroy(); throw; }
    }
    ~Context() { destroy(); }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    Buf alloc(VkDeviceSize bytes, Mem kind, bool weight = false) {
        Buf b;
        b.size = std::max<VkDeviceSize>((bytes + 3u) & ~VkDeviceSize{3}, 4u);
        if (b.size > max_buffer) throw std::runtime_error("a buffer of " + std::to_string(b.size) + " bytes is over this device's limit");
        VkBufferCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        ci.size = b.size;
        ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        vk_check(vkCreateBuffer(dev_, &ci, nullptr, &b.buf), "vkCreateBuffer");
        try {
            VkMemoryRequirements mr{};
            vkGetBufferMemoryRequirements(dev_, b.buf, &mr);
            if (weight) place_in_block(b, mr);
            else {
                const Block m = alloc_memory(mr.size, mr.memoryTypeBits, kind);
                b.mem = m.mem;
                b.mapped = m.mapped;
                b.coherent = m.coherent;
                vk_check(vkBindBufferMemory(dev_, b.buf, b.mem, 0), "vkBindBufferMemory");
            }
        } catch (...) { free(b); throw; }
        return b;
    }

    void free(Buf& b) {
        if (b.buf) vkDestroyBuffer(dev_, b.buf, nullptr);
        if (b.mem) vkFreeMemory(dev_, b.mem, nullptr);
        b = Buf{};
    }

    /* Copy into a buffer, through a staging buffer when the CPU can't write it directly. */
    void upload(const Buf& dst, VkDeviceSize off, const void* src, VkDeviceSize bytes) {
        if (off > dst.size || bytes > dst.size - off) throw std::runtime_error("upload past the end of a buffer");
        if (dst.mapped) { std::memcpy(dst.mapped + off, src, bytes); return; }
        if (!staging_.buf) staging_ = alloc(std::min<uint64_t>(16u << 20, max_buffer), Mem::Upload);
        const uint8_t* s = static_cast<const uint8_t*>(src);
        /* vkCmdCopyBuffer has no alignment rule for plain buffers, so odd tails need no special case. */
        while (bytes > 0) {
            const VkDeviceSize n = std::min(bytes, staging_.size);
            std::memcpy(staging_.mapped, s, n);
            begin(cmd_upload_, true);
            const VkBufferCopy c{0, off, n};
            vkCmdCopyBuffer(cmd_upload_, staging_.buf, dst.buf, 1, &c);
            barrier(cmd_upload_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            end_submit_wait(cmd_upload_);
            s += n; off += n; bytes -= n;
        }
    }

    VkCommandBuffer new_cmd() {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cmd_pool_;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb = nullptr;
        vk_check(vkAllocateCommandBuffers(dev_, &ai, &cb), "vkAllocateCommandBuffers");
        return cb;
    }
    void free_cmd(VkCommandBuffer& cb) { if (cb) vkFreeCommandBuffers(dev_, cmd_pool_, 1, &cb); cb = nullptr; }

    VkDescriptorPool new_pool(uint32_t sets) {
        VkDescriptorPoolSize ps{};
        ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ps.descriptorCount = sets * 7u;
        VkDescriptorPoolCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        ci.maxSets = sets;
        ci.poolSizeCount = 1;
        ci.pPoolSizes = &ps;
        VkDescriptorPool p = VK_NULL_HANDLE;
        vk_check(vkCreateDescriptorPool(dev_, &ci, nullptr, &p), "vkCreateDescriptorPool");
        return p;
    }
    void reset_pool(VkDescriptorPool p) { vk_check(vkResetDescriptorPool(dev_, p, 0), "vkResetDescriptorPool"); }
    void free_pool(VkDescriptorPool& p) { if (p) vkDestroyDescriptorPool(dev_, p, nullptr); p = VK_NULL_HANDLE; }

    void begin(VkCommandBuffer cb, bool once) { /* the pool's RESET flag makes this an implicit reset */
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = once ? static_cast<VkFlags>(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) : 0u;
        vk_check(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
    }
    void end(VkCommandBuffer cb) { vk_check(vkEndCommandBuffer(cb), "vkEndCommandBuffer"); }
    void submit_wait(VkCommandBuffer cb) {
        vk_check(vkResetFences(dev_, 1, &fence_), "vkResetFences");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vk_check(vkQueueSubmit(queue_, 1, &si, fence_), "vkQueueSubmit");
        vk_check(vkWaitForFences(dev_, 1, &fence_, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    }
    void end_submit_wait(VkCommandBuffer cb) { end(cb); submit_wait(cb); }
    void invalidate(const Buf& b) {
        if (b.coherent || !b.mem || !b.mapped) return;
        VkMappedMemoryRange r{};
        r.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        r.memory = b.mem;
        r.offset = 0;
        r.size = VK_WHOLE_SIZE;
        vk_check(vkInvalidateMappedMemoryRanges(dev_, 1, &r), "vkInvalidateMappedMemoryRanges");
    }

    void barrier(VkCommandBuffer cb, VkFlags src_stage, VkFlags src_access, VkFlags dst_stage, VkFlags dst_access) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = src_access;
        mb.dstAccessMask = dst_access;
        vkCmdPipelineBarrier(cb, src_stage, dst_stage, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void compute_barrier(VkCommandBuffer cb) {
        barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    void copy(VkCommandBuffer cb, const Buf& src, const Buf& dst, VkDeviceSize bytes) {
        const VkBufferCopy c{0, 0, bytes};
        vkCmdCopyBuffer(cb, src.buf, dst.buf, 1, &c);
    }

    void dispatch(VkCommandBuffer cb, VkDescriptorPool pool, PipeId id, std::initializer_list<const Buf*> bufs,
                  const void* push, uint32_t push_bytes, uint32_t gx, uint32_t gy = 1) {
        const Pipe& p = pipes_[id];
        if (bufs.size() != p.n_bind || push_bytes != p.push_bytes) throw std::logic_error("shader arguments don't match");
        if (gx > max_groups_[0] || gy > max_groups_[1]) throw std::runtime_error("a shader needs more workgroups than this device allows");
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &p.dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        vk_check(vkAllocateDescriptorSets(dev_, &ai, &ds), "vkAllocateDescriptorSets");
        VkDescriptorBufferInfo bi[8]{};
        VkWriteDescriptorSet w[8]{};
        uint32_t i = 0;
        for (const Buf* b : bufs) {
            bi[i].buffer = b->buf;
            bi[i].range = VK_WHOLE_SIZE;
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = ds;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            w[i].pBufferInfo = &bi[i];
            ++i;
        }
        vkUpdateDescriptorSets(dev_, i, w, 0, nullptr);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
        vkCmdDispatch(cb, gx, gy, 1);
    }

private:
    struct Pipe {
        VkShaderModule mod = VK_NULL_HANDLE;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        uint32_t n_bind = 0, push_bytes = 0;
    };
    struct Block {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkDeviceSize size = 0, used = 0;
        uint32_t type = 0;
        uint8_t* mapped = nullptr;
        bool coherent = true;
    };

    bool shared_instance_ = false, software_ = false;
    void* lib_ = nullptr;
    PFN_vkGetInstanceProcAddr gipa_ = nullptr;
    VkInstance instance_ = nullptr;
    VkPhysicalDevice phys_ = nullptr;
    VkDevice dev_ = nullptr;
    VkQueue queue_ = nullptr;
    uint32_t queue_family_ = 0;
    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_upload_ = nullptr;
    VkFence fence_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_{};
    uint32_t max_groups_[2] = {0, 0};
    bool uma_ = false, force_staging_ = false;
    Pipe pipes_[PIPE_COUNT]{};
    std::vector<Block> blocks_;
    Buf staging_;

#define X(f) PFN_##f f = nullptr;
    BE_VK_INSTANCE_FUNCS(X)
    BE_VK_DEVICE_FUNCS(X)
#undef X

    /* Memory types to try, best first. Device memory falls back to system memory, so a model that is too
     * big for the card still loads, only slower. */
    std::vector<uint32_t> memory_types(uint32_t bits, Mem kind) const {
        constexpr VkFlags L = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, V = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                          C = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, H = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        std::vector<std::pair<int, uint32_t>> found;
        for (uint32_t i = 0; i < mem_.memoryTypeCount; ++i) {
            if (!(bits & (1u << i))) continue;
            const VkFlags f = mem_.memoryTypes[i].propertyFlags;
            if (f & ~(L | V | C | H)) continue; /* lazily allocated, protected, or AMD device-coherent */
            const bool host = (f & (V | C)) == (V | C);
            const bool cached_readback = kind == Mem::Readback && ((f & (V | H)) == (V | H)) &&
                env_u64("BE_VULKAN_PLAIN", 0) == 0 && env_u64("BE_VULKAN_CACHED_READBACK", 1) != 0;
            int rank;
            if (kind == Mem::Device) {
                if (!(f & L) && !host) continue;
                rank = (f & L) ? ((host == uma_) ? 0 : 1) : 2;
            } else if (kind == Mem::Readback) {
                if (!host && !cached_readback) continue;
                if (host && (f & H)) rank = 0;
                else if (cached_readback) rank = 1;
                else rank = (f & L) ? 3 : 2;
            } else {
                if (!host) continue;
                rank = (f & L) ? 1 : (f & H) ? 2 : 0;
            }
            found.emplace_back(rank, i);
        }
        std::stable_sort(found.begin(), found.end(), [](auto& a, auto& b) { return a.first < b.first; });
        std::vector<uint32_t> out;
        for (auto& p : found) out.push_back(p.second);
        return out;
    }

    Block alloc_memory(VkDeviceSize bytes, uint32_t bits, Mem kind) {
        for (const uint32_t t : memory_types(bits, kind)) {
            const auto& type = mem_.memoryTypes[t];
            if (bytes > mem_.memoryHeaps[type.heapIndex].size) continue;
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.allocationSize = bytes;
            ai.memoryTypeIndex = t;
            Block b;
            b.size = bytes;
            b.type = t;
            if (vkAllocateMemory(dev_, &ai, nullptr, &b.mem) != VK_SUCCESS) continue;
            const bool vis = (type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
            const bool coh = (type.propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
            b.coherent = coh;
            if (vis && (coh || kind == Mem::Readback) && !(kind == Mem::Device && force_staging_)) {
                void* p = nullptr;
                if (vkMapMemory(dev_, b.mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) { vkFreeMemory(dev_, b.mem, nullptr); continue; }
                b.mapped = static_cast<uint8_t*>(p);
            }
            ((type.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? device_bytes : host_bytes) += bytes;
            return b;
        }
        throw OutOfMemory("no memory left for " + std::to_string(bytes) + " bytes");
    }

    /* Weights share big blocks: some drivers allow only 4,096 allocations. */
    void place_in_block(Buf& b, const VkMemoryRequirements& mr) {
        auto at = [&](const Block& k) { return (k.used + mr.alignment - 1) / mr.alignment * mr.alignment; };
        Block* k = nullptr;
        for (Block& c : blocks_) {
            if ((mr.memoryTypeBits & (1u << c.type)) && at(c) + mr.size <= c.size) { k = &c; break; }
        }
        if (!k) {
            constexpr VkDeviceSize want = 256u << 20;
            Block n;
            try { n = alloc_memory(std::max<VkDeviceSize>(mr.size, want), mr.memoryTypeBits, Mem::Device); }
            catch (const OutOfMemory&) { n = alloc_memory(mr.size, mr.memoryTypeBits, Mem::Device); }
            blocks_.push_back(n);
            k = &blocks_.back();
        }
        const VkDeviceSize off = at(*k);
        vk_check(vkBindBufferMemory(dev_, b.buf, k->mem, off), "vkBindBufferMemory");
        b.mapped = k->mapped ? k->mapped + off : nullptr;
        k->used = off + mr.size;
    }

    /* One loader and one instance for the whole process, never closed. Closing the last instance unloads the
     * driver, and NVIDIA's can't be loaded again and again: each time uses up some of the process's static TLS
     * space, after which the loader quietly offers only what is left, such as a software driver. */
    struct Shared {
        void* lib = nullptr;
        PFN_vkGetInstanceProcAddr gipa = nullptr;
        VkInstance instance = nullptr;
        uint32_t inst_ver = VK_API_VERSION_1_1;
    };
    uint32_t inst_ver_ = VK_API_VERSION_1_1;
    void open_instance() {
        static std::mutex lock;
        static Shared shared;
        const std::lock_guard<std::mutex> hold(lock);
        if (!shared.instance) {
            create_instance(); /* throws, and then the next engine tries again */
            shared = {lib_, gipa_, instance_, inst_ver_};
        }
        lib_ = nullptr; /* not ours to close */
        gipa_ = shared.gipa;
        instance_ = shared.instance;
        inst_ver_ = shared.inst_ver;
        shared_instance_ = true;
    }

    void open_library() {
#if defined(_WIN32)
        lib_ = reinterpret_cast<void*>(LoadLibraryA("vulkan-1.dll"));
        if (lib_) gipa_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib_), "vkGetInstanceProcAddr")));
#else
#if defined(__APPLE__)
        const char* names[] = {"libvulkan.1.dylib", "libMoltenVK.dylib"};
#else
        const char* names[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
        for (const char* n : names) if (!lib_) lib_ = dlopen(n, RTLD_NOW | RTLD_LOCAL);
        if (lib_) gipa_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib_, "vkGetInstanceProcAddr"));
#endif
        if (!gipa_) throw Unavailable("no Vulkan driver loader on this machine (libvulkan)");
    }

    void create_instance() {
        open_library();
        const auto create = reinterpret_cast<PFN_vkCreateInstance>(gipa_(nullptr, "vkCreateInstance"));
        if (!create) throw Unavailable("the Vulkan loader is broken");
        uint32_t inst_ver = VK_API_VERSION_1_1;
        using PFN_enum_ver = VkResult (*)(uint32_t*);
        const auto enum_ver = reinterpret_cast<PFN_enum_ver>(gipa_(nullptr, "vkEnumerateInstanceVersion"));
        if (enum_ver && enum_ver(&inst_ver) == VK_SUCCESS && inst_ver >= VK_API_VERSION_1_1) {
            inst_ver = std::min<uint32_t>(inst_ver, VK_API_VERSION_1_3);
        } else {
            inst_ver = VK_API_VERSION_1_1;
        }
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = app.pEngineName = "BloodEngine";
        inst_ver_ = inst_ver;
        app.apiVersion = inst_ver;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        if (create(&ici, nullptr, &instance_) != VK_SUCCESS) { instance_ = nullptr; throw Unavailable("no Vulkan driver could be started"); }
    }

    void init(bool with_device) {
        open_instance();
#define X(f) f = reinterpret_cast<PFN_##f>(gipa_(instance_, #f)); if (!f) throw Unavailable("the Vulkan loader has no " #f);
        BE_VK_INSTANCE_FUNCS(X)
#undef X
        pick_device();
        if (!with_device) return;

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueFamilyIndex = queue_family_;
        qi.queueCount = 1;
        qi.pQueuePriorities = &prio;
        uint32_t picked_m = 0, picked_n = 0, picked_k = 0, picked_sg = 0;
        bool want_cm = false, use_sg_ctrl = false;
        std::vector<const char*> dev_exts;
        const uint32_t eff_api = std::min(inst_ver_, caps.api_version);
        /* On by default for Intel, NVIDIA and AMD RDNA3 or newer. Other drivers offer the extension too, but nobody has tested them. */
        /* AMD's driver also offers it on RDNA2, which has no matrix hardware: reading is 6 to 7 times slower there. */
        const bool fast_coopmat = (caps.vendor_id == 0x1002 && caps.int_dot_mixed) || caps.vendor_id == 0x8086 || caps.vendor_id == 0x10de;
        if (!software_ && env_u64("BE_VULKAN_PLAIN", 0) == 0 && env_u64("BE_VULKAN_COOPMAT", fast_coopmat ? 1 : 0) != 0 &&
            eff_api >= VK_API_VERSION_1_2 && caps.coop_matrix && caps.shader_fp16 && caps.vulkan_memory_model) {
            for (const auto& c : caps.coop_shapes) {
                if (c.a_type == VK_COMPONENT_TYPE_FLOAT16_KHR && c.b_type == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    c.c_type == VK_COMPONENT_TYPE_FLOAT32_KHR && c.r_type == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    c.scope == VK_SCOPE_SUBGROUP_KHR &&
                    c.M > 0 && c.N > 0 && c.K > 0 &&
                    (16u % c.M) == 0 && (32u % c.N) == 0 && (32u % c.K) == 0) {
                    if (c.M * c.N * c.K > picked_m * picked_n * picked_k) {
                        picked_m = c.M; picked_n = c.N; picked_k = c.K;
                    }
                }
            }
            if (picked_m > 0) {
                const uint32_t req_env = static_cast<uint32_t>(env_u64("BE_VULKAN_COOPMAT_SG", 0));
                if (caps.subgroup_size_control && caps.compute_full_subgroups && caps.required_subgroup_size_compute) {
                    uint32_t want_sg = req_env;
                    if (want_sg == 0u) {
                        if (picked_m == 8u && picked_n == 8u && caps.min_subgroup_size <= 16u && caps.max_subgroup_size >= 16u) {
                            want_sg = 16u;
                        } else if (caps.min_subgroup_size <= 32u && caps.max_subgroup_size >= 32u) {
                            want_sg = 32u;
                        } else {
                            want_sg = caps.subgroup_size;
                        }
                    }
                    const bool fits_wg = caps.max_compute_workgroup_subgroups == 0u ||
                                         (128u / want_sg) <= caps.max_compute_workgroup_subgroups;
                    if ((want_sg == 16u || want_sg == 32u) &&
                        want_sg >= caps.min_subgroup_size && want_sg <= caps.max_subgroup_size && fits_wg) {
                        picked_sg = want_sg;
                        use_sg_ctrl = true;
                        want_cm = true;
                    }
                } else if (req_env == 0u && (caps.subgroup_size == 16u || caps.subgroup_size == 32u) &&
                           (!caps.subgroup_size_control ||
                            (caps.min_subgroup_size == caps.subgroup_size && caps.max_subgroup_size == caps.subgroup_size))) {
                    picked_sg = caps.subgroup_size;
                    want_cm = true;
                }
                if (want_cm) {
                    dev_exts.push_back("VK_KHR_cooperative_matrix");
                    if (use_sg_ctrl && eff_api < VK_API_VERSION_1_3) {
                        dev_exts.push_back("VK_EXT_subgroup_size_control");
                    }
                }
            }
        }

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qi;
        VkPhysicalDeviceShaderFloat16Int8Features en_f16{};
        VkPhysicalDeviceVulkanMemoryModelFeatures en_vmm{};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_cm{};
        VkPhysicalDeviceSubgroupSizeControlFeatures en_sg{};
        if (want_cm) {
            en_f16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
            en_f16.shaderFloat16 = VK_TRUE;
            en_vmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;
            en_vmm.vulkanMemoryModel = VK_TRUE;
            en_cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
            en_cm.cooperativeMatrix = VK_TRUE;
            en_f16.pNext = &en_vmm;
            en_vmm.pNext = &en_cm;
            if (use_sg_ctrl) {
                en_sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
                en_sg.subgroupSizeControl = VK_TRUE;
                en_sg.computeFullSubgroups = VK_TRUE;
                en_cm.pNext = &en_sg;
            }
            dci.pNext = &en_f16;
            dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
            dci.ppEnabledExtensionNames = dev_exts.data();
        }
        if (vkCreateDevice(phys_, &dci, nullptr, &dev_) != VK_SUCCESS) {
            dev_ = nullptr;
            if (want_cm) {
                /* Fall back cleanly to a plain Vulkan 1.1 device if optional coopmat creation fails. */
                want_cm = false;
                use_sg_ctrl = false;
                dci.pNext = nullptr;
                dci.enabledExtensionCount = 0;
                dci.ppEnabledExtensionNames = nullptr;
                if (vkCreateDevice(phys_, &dci, nullptr, &dev_) != VK_SUCCESS) {
                    dev_ = nullptr;
                    throw Unavailable("the Vulkan device could not be opened");
                }
            } else {
                throw Unavailable("the Vulkan device could not be opened");
            }
        }
#define X(f) f = reinterpret_cast<PFN_##f>(vkGetDeviceProcAddr(dev_, #f)); if (!f) throw Unavailable("the Vulkan driver has no " #f);
        BE_VK_DEVICE_FUNCS(X)
#undef X
        vkGetDeviceQueue(dev_, queue_family_, 0, &queue_);
        if (software_ && env_u64("BE_VULKAN_CPU_ONLY", 0) != 1) {
            std::fprintf(stderr, "BloodEngine Vulkan: warning: no graphics card found, so this runs on the processor (%.*s) and is very slow\n",
                         static_cast<int>(info.name_len), reinterpret_cast<const char*>(info.name));
        }

        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = queue_family_;
        vk_check(vkCreateCommandPool(dev_, &pci, nullptr, &cmd_pool_), "vkCreateCommandPool");
        cmd_upload_ = new_cmd();
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        vk_check(vkCreateFence(dev_, &fci, nullptr, &fence_), "vkCreateFence");

#define PIPE(id, name, binds, push) make_pipe(id, spv::k_##name, sizeof(spv::k_##name), binds, push)
        PIPE(PIPE_LINEAR, linear, 5, 52);
        PIPE(PIPE_LINEAR_WIDE, linear_wide, 5, 52);
        PIPE(PIPE_LINEAR_SPLITK, linear_splitk, 5, 52);
        if (want_cm) {
            cm_m = picked_m; cm_n = picked_n; cm_k = picked_k; cm_sg = picked_sg;
            const uint32_t spec_vals[4] = {cm_m, cm_n, cm_k, cm_sg};
            const VkSpecializationMapEntry entries[4] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}};
            const VkSpecializationInfo spec{4, entries, sizeof(spec_vals), spec_vals};
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rsg{};
            rsg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
            rsg.requiredSubgroupSize = cm_sg;
            try {
                const bool rte = caps.fp16_nearest;
                make_pipe(PIPE_LINEAR_COOPMAT, rte ? spv::k_linear_coopmat_rte : spv::k_linear_coopmat,
                          rte ? sizeof(spv::k_linear_coopmat_rte) : sizeof(spv::k_linear_coopmat), 5, 52,
                          &spec,
                          use_sg_ctrl ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0u,
                          use_sg_ctrl ? &rsg : nullptr);
                coopmat_ready = true;
            } catch (...) {
                Pipe& p = pipes_[PIPE_LINEAR_COOPMAT];
                if (p.pipe) vkDestroyPipeline(dev_, p.pipe, nullptr);
                if (p.layout) vkDestroyPipelineLayout(dev_, p.layout, nullptr);
                if (p.dsl) vkDestroyDescriptorSetLayout(dev_, p.dsl, nullptr);
                if (p.mod) vkDestroyShaderModule(dev_, p.mod, nullptr);
                p = Pipe{};
                cm_m = cm_n = cm_k = cm_sg = 0;
                coopmat_ready = false;
            }
        }
        PIPE(PIPE_EMBED, embed, 5, 44);
        PIPE(PIPE_ADD_BIAS, add_bias, 2, 8);
        PIPE(PIPE_RMSNORM, rmsnorm, 3, 20);
        PIPE(PIPE_ROPE_KV, rope_kv, 7, 20);
        PIPE(PIPE_ROPE_KV_F16, rope_kv_f16, 7, 20);
        /* Attention cuts the context into this many pieces. 0 or 1: one piece, one workgroup per head and row. */
        sdpa_parts = env_u64("BE_VULKAN_PLAIN", 0) ? 0u : static_cast<uint32_t>(std::min<uint64_t>(env_u64("BE_VULKAN_SDPA_PARTS", 32), 1024));
        if (sdpa_parts < 2) sdpa_parts = 0;
        for (const uint32_t split : {0u, 1u}) {
            if (split && !sdpa_parts) break;
            const uint32_t vals[2] = {std::max(sdpa_parts, 1u), split};
            const VkSpecializationMapEntry entries[2] = {{0, 0, 4}, {1, 4, 4}};
            const VkSpecializationInfo spec{2, entries, sizeof(vals), vals};
            make_pipe(split ? PIPE_SDPA_PARTS : PIPE_SDPA, spv::k_sdpa_causal, sizeof(spv::k_sdpa_causal), 5, 28, &spec);
            make_pipe(split ? PIPE_SDPA_PARTS_F16 : PIPE_SDPA_F16, spv::k_sdpa_causal_f16, sizeof(spv::k_sdpa_causal_f16), 5, 28, &spec);
            if (split) {
                const VkSpecializationInfo join{1, entries, 4, vals};
                make_pipe(PIPE_SDPA_JOIN, spv::k_sdpa_join, sizeof(spv::k_sdpa_join), 2, 12, &join);
            }
        }
        PIPE(PIPE_SWIGLU, swiglu, 3, 4);
        PIPE(PIPE_GEGLU, geglu, 3, 4);
        PIPE(PIPE_RESIDUAL_ADD, residual_add, 2, 8);
        PIPE(PIPE_ARGMAX, argmax_f32, 2, 8);
        PIPE(PIPE_EXPERT_CHOOSE, expert_choose, 3, 16);
        PIPE(PIPE_EXPERT_LINEAR, expert_linear, 6, 52);
        PIPE(PIPE_EXPERT_LINEAR_SPLITK, expert_linear_splitk, 6, 52);
        PIPE(PIPE_EXPERT_ADD, expert_add, 3, 12);
        PIPE(PIPE_QWEN4_CONV1D_SILU, qwen4_conv1d_silu, 4, 16);
        PIPE(PIPE_QWEN4_GDN_RECURRENCE, qwen4_gdn_recurrence, 7, 28);
        PIPE(PIPE_QWEN4_GATED_RMSNORM, qwen4_gated_rmsnorm, 4, 20);
        PIPE(PIPE_QWEN4_HC_NORM, qwen4_hc_norm, 3, 16);
        PIPE(PIPE_QWEN4_HC_MIX, qwen4_hc_mix, 3, 12);
        PIPE(PIPE_QWEN4_HC_INJECT, qwen4_hc_inject, 3, 16);
        PIPE(PIPE_QWEN4_ACT_ADD, qwen4_act_add, 3, 16);
#undef PIPE
    }

    static uint32_t limit_u32(const VkPhysicalDeviceProperties& p, size_t byte_off) {
        uint32_t v = 0; /* offsets in VkPhysicalDeviceLimits, fixed by the Vulkan ABI */
        std::memcpy(&v, reinterpret_cast<const uint8_t*>(p.limits_and_sparse) + byte_off, sizeof(v));
        return v;
    }

    void pick_device() {
        uint32_t n = 0;
        if (vkEnumeratePhysicalDevices(instance_, &n, nullptr) != VK_SUCCESS || n == 0) throw Unavailable("no Vulkan device found");
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(instance_, &n, devs.data());
        const bool cpu_only = env_u64("BE_VULKAN_CPU_ONLY", 0) == 1;
        const uint64_t want = env_u64("BE_VULKAN_DEVICE", UINT64_MAX);
        int best = -1;
        VkPhysicalDeviceProperties props{};
        for (uint32_t i = 0; i < n; ++i) {
            if (want != UINT64_MAX && want != i) continue;
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(devs[i], &p);
            if (cpu_only && p.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
            if (p.apiVersion < VK_API_VERSION_1_1) continue;
            /* Needs: 256 x 1 workgroups, 4,384 bytes of shared memory, 7 storage buffers, 52 bytes of push constants. */
            if (limit_u32(p, 232) < 256 || limit_u32(p, 236) < 256 || limit_u32(p, 216) < 4384 || limit_u32(p, 76) < 7) continue;
            uint32_t qn = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, nullptr);
            std::vector<VkQueueFamilyProperties> qf(qn);
            vkGetPhysicalDeviceQueueFamilyProperties(devs[i], &qn, qf.data());
            uint32_t q = 0;
            while (q < qn && !(qf[q].queueCount > 0 && (qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT))) ++q;
            if (q == qn) continue;
            const int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 4
                            : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 3
                            : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 2
                            : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU ? 0 : 1;
            if (score > best) { best = score; phys_ = devs[i]; queue_family_ = q; props = p; }
        }
        if (best < 0) throw Unavailable("no usable Vulkan 1.1 compute device (check BE_VULKAN_DEVICE and BE_VULKAN_CPU_ONLY)");
        vkGetPhysicalDeviceMemoryProperties(phys_, &mem_);
        max_groups_[0] = limit_u32(props, 220);
        max_groups_[1] = limit_u32(props, 224);
        /* Stay below 1 GiB per buffer: shaders index with 32 bits, and drivers may refuse bigger allocations. */
        max_buffer = std::min<uint64_t>(limit_u32(props, 28), 1u << 30);
        max_buffer = std::min<uint64_t>(max_buffer, std::max<uint64_t>(env_u64("BE_VULKAN_MAX_BUFFER", max_buffer), 4096)) & ~uint64_t{3};
        force_staging_ = env_u64("BE_VULKAN_FORCE_STAGING", 0) == 1;

        uint64_t local = 0, other = 0;
        for (uint32_t i = 0; i < mem_.memoryHeapCount; ++i) {
            ((mem_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? local : other) += mem_.memoryHeaps[i].size;
        }
        software_ = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        uma_ = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        info.abi_version = BLOODENGINE_ABI_VERSION;
        info.backend_kind = BE_BACKEND_VULKAN;
        info.available = 1;
        info.device_count = n;
        info.compute_major = VK_API_VERSION_MAJOR(props.apiVersion);
        info.compute_minor = VK_API_VERSION_MINOR(props.apiVersion);
        info.unified_memory = uma_ ? 1u : 0u;
        info.vram_bytes = local;
        info.host_ram_bytes = other ? other : local;
        info.feature_flags = uma_ ? BE_FEAT_UNIFIED_MEMORY : 0u;
        info.name_len = static_cast<uint32_t>(strnlen(props.deviceName, sizeof(info.name) - 1));
        std::memcpy(info.name, props.deviceName, info.name_len);
        char arch[64];
        std::snprintf(arch, sizeof(arch), "vulkan_%u.%u_%04x", info.compute_major, info.compute_minor, props.vendorID & 0xFFFFFFu);
        info.arch_len = static_cast<uint32_t>(std::strlen(arch));
        std::memcpy(info.arch, arch, info.arch_len);
        probe_caps(props);
        if (env_u64("BE_VULKAN_VERBOSE", 0) != 0) {
            std::fprintf(stderr, "BloodEngine Vulkan: caps %s\n", caps.summary().c_str());
        }
    }

    /* Probe optional Vulkan 1.1+ capabilities without requiring any extension at device creation time. */
    void probe_caps(const VkPhysicalDeviceProperties& props) {
        caps = Caps{};
        caps.api_version = props.apiVersion;
        caps.vendor_id = props.vendorID;
        caps.device_id = props.deviceID;

        const auto enum_exts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
            gipa_(instance_, "vkEnumerateDeviceExtensionProperties"));
        std::vector<VkExtensionProperties> exts;
        if (enum_exts) {
            uint32_t n = 0;
            if (enum_exts(phys_, nullptr, &n, nullptr) == VK_SUCCESS && n > 0) {
                exts.resize(n);
                if (enum_exts(phys_, nullptr, &n, exts.data()) != VK_SUCCESS) exts.clear();
            }
        }
        auto has_ext = [&](const char* name) {
            for (const auto& e : exts) if (std::strcmp(e.extensionName, name) == 0) return true;
            return false;
        };

        const bool has_16s = props.apiVersion >= VK_API_VERSION_1_1 || has_ext("VK_KHR_16bit_storage");
        const bool has_8s = props.apiVersion >= VK_API_VERSION_1_2 || has_ext("VK_KHR_8bit_storage");
        const bool has_f16i8 = props.apiVersion >= VK_API_VERSION_1_2 || has_ext("VK_KHR_shader_float16_int8");
        const bool has_vmm = props.apiVersion >= VK_API_VERSION_1_2 || has_ext("VK_KHR_vulkan_memory_model");
        const bool has_ssc = props.apiVersion >= VK_API_VERSION_1_3 || has_ext("VK_EXT_subgroup_size_control");
        const bool has_dot = props.apiVersion >= VK_API_VERSION_1_3 || has_ext("VK_KHR_shader_integer_dot_product");
        const bool has_bf16 = has_ext("VK_KHR_shader_bfloat16");
        const bool has_cm = has_ext("VK_KHR_cooperative_matrix");

        const auto get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            gipa_(instance_, "vkGetPhysicalDeviceProperties2"));
        if (get_props2) {
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            VkPhysicalDeviceSubgroupProperties sg{};
            sg.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
            VkPhysicalDeviceSubgroupSizeControlProperties sscp{};
            sscp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
            VkPhysicalDeviceCooperativeMatrixPropertiesKHR cmp{};
            cmp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;

            VkPhysicalDeviceFloatControlsProperties fcp{};
            fcp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
            const bool has_fc = props.apiVersion >= VK_API_VERSION_1_2;
            VkPhysicalDeviceShaderIntegerDotProductProperties dotp{};
            dotp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;

            void** tail = &p2.pNext;
            *tail = &sg; tail = &sg.pNext;
            if (has_ssc) { *tail = &sscp; tail = &sscp.pNext; }
            if (has_cm) { *tail = &cmp; tail = &cmp.pNext; }
            if (has_fc) { *tail = &fcp; tail = &fcp.pNext; }
            if (has_dot) { *tail = &dotp; tail = &dotp.pNext; }
            get_props2(phys_, &p2);

            if (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) {
                caps.subgroup_size = sg.subgroupSize;
                caps.subgroup_ops = sg.supportedOperations;
            }
            caps.fp16_nearest = has_fc && fcp.shaderRoundingModeRTEFloat16 != 0 && fcp.roundingModeIndependence != 2;
            caps.int_dot_mixed = has_dot && dotp.integerDotProduct4x8BitPackedMixedSignednessAccelerated != 0;
            if (has_ssc) {
                caps.min_subgroup_size = sscp.minSubgroupSize;
                caps.max_subgroup_size = sscp.maxSubgroupSize;
                caps.max_compute_workgroup_subgroups = sscp.maxComputeWorkgroupSubgroups;
                caps.required_subgroup_size_compute = (sscp.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
            }
            if (has_cm && (cmp.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) {
                caps.coop_matrix = true;
            }
        }

        const auto get_feats2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            gipa_(instance_, "vkGetPhysicalDeviceFeatures2"));
        if (get_feats2) {
            VkPhysicalDeviceFeatures2 f2{};
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            VkPhysicalDevice16BitStorageFeatures f16s{};
            f16s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
            VkPhysicalDevice8BitStorageFeatures f8s{};
            f8s.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
            VkPhysicalDeviceShaderFloat16Int8Features ff16{};
            ff16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
            VkPhysicalDeviceSubgroupSizeControlFeatures fssc{};
            fssc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
            VkPhysicalDeviceShaderIntegerDotProductFeatures fdot{};
            fdot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES;
            VkPhysicalDeviceShaderBfloat16FeaturesKHR fbf16{};
            fbf16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;
            VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm{};
            fcm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
            VkPhysicalDeviceVulkanMemoryModelFeatures fvmm{};
            fvmm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES;

            void** tail = &f2.pNext;
            if (has_16s) { *tail = &f16s; tail = &f16s.pNext; }
            if (has_8s) { *tail = &f8s; tail = &f8s.pNext; }
            if (has_f16i8) { *tail = &ff16; tail = &ff16.pNext; }
            if (has_ssc) { *tail = &fssc; tail = &fssc.pNext; }
            if (has_dot) { *tail = &fdot; tail = &fdot.pNext; }
            if (has_bf16) { *tail = &fbf16; tail = &fbf16.pNext; }
            if (has_cm) { *tail = &fcm; tail = &fcm.pNext; }
            if (has_vmm) { *tail = &fvmm; tail = &fvmm.pNext; }
            get_feats2(phys_, &f2);

            caps.storage_16bit = has_16s && f16s.storageBuffer16BitAccess != 0;
            caps.storage_8bit = has_8s && f8s.storageBuffer8BitAccess != 0;
            caps.shader_fp16 = has_f16i8 && ff16.shaderFloat16 != 0;
            caps.shader_int8 = has_f16i8 && ff16.shaderInt8 != 0;
            caps.subgroup_size_control = has_ssc && fssc.subgroupSizeControl != 0;
            caps.compute_full_subgroups = has_ssc && fssc.computeFullSubgroups != 0;
            caps.vulkan_memory_model = has_vmm && fvmm.vulkanMemoryModel != 0;
            caps.int_dot_product = has_dot && fdot.shaderIntegerDotProduct != 0;
            caps.shader_bf16 = has_bf16 && fbf16.shaderBFloat16Type != 0;
            caps.bf16_dot = has_bf16 && fbf16.shaderBFloat16DotProduct != 0;
            caps.bf16_coopmat = has_bf16 && fbf16.shaderBFloat16CooperativeMatrix != 0;
            caps.coop_matrix = caps.coop_matrix && has_cm && fcm.cooperativeMatrix != 0;
        }

        if (caps.coop_matrix) {
            const auto get_cm = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                gipa_(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            if (get_cm) {
                uint32_t n = 0;
                if (get_cm(phys_, &n, nullptr) == VK_SUCCESS && n > 0) {
                    std::vector<VkCooperativeMatrixPropertiesKHR> raw(n);
                    for (auto& r : raw) r.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    if (get_cm(phys_, &n, raw.data()) == VK_SUCCESS) {
                        for (uint32_t i = 0; i < n; ++i) {
                            if (raw[i].scope == VK_SCOPE_SUBGROUP_KHR) {
                                caps.coop_shapes.push_back({
                                    raw[i].MSize, raw[i].NSize, raw[i].KSize,
                                    raw[i].AType, raw[i].BType, raw[i].CType, raw[i].ResultType,
                                    raw[i].scope,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    void make_pipe(PipeId id, const uint32_t* code, size_t bytes, uint32_t n_bind, uint32_t push,
                   const VkSpecializationInfo* spec = nullptr, VkFlags stage_flags = 0, const void* stage_pnext = nullptr) {
        Pipe& p = pipes_[id];
        p.n_bind = n_bind;
        p.push_bytes = push;
        VkShaderModuleCreateInfo mi{};
        mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        mi.codeSize = bytes;
        mi.pCode = code;
        vk_check(vkCreateShaderModule(dev_, &mi, nullptr, &p.mod), "vkCreateShaderModule");
        VkDescriptorSetLayoutBinding b[8]{};
        for (uint32_t i = 0; i < n_bind; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        di.bindingCount = n_bind;
        di.pBindings = b;
        vk_check(vkCreateDescriptorSetLayout(dev_, &di, nullptr, &p.dsl), "vkCreateDescriptorSetLayout");
        VkPushConstantRange r{};
        r.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        r.size = push;
        VkPipelineLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        li.setLayoutCount = 1;
        li.pSetLayouts = &p.dsl;
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &r;
        vk_check(vkCreatePipelineLayout(dev_, &li, nullptr, &p.layout), "vkCreatePipelineLayout");
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.pNext = stage_pnext;
        ci.stage.flags = stage_flags;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = p.mod;
        ci.stage.pName = "main";
        ci.stage.pSpecializationInfo = spec;
        ci.layout = p.layout;
        vk_check(vkCreateComputePipelines(dev_, VK_NULL_HANDLE, 1, &ci, nullptr, &p.pipe), "vkCreateComputePipelines");
    }

    void destroy() {
        if (dev_ && vkDestroyDevice) {
            if (vkQueueWaitIdle && queue_) vkQueueWaitIdle(queue_);
            if (vkDestroyBuffer && vkFreeMemory) free(staging_);
            if (vkFreeMemory) for (Block& b : blocks_) vkFreeMemory(dev_, b.mem, nullptr);
            blocks_.clear();
            for (Pipe& p : pipes_) {
                if (p.pipe) vkDestroyPipeline(dev_, p.pipe, nullptr);
                if (p.layout) vkDestroyPipelineLayout(dev_, p.layout, nullptr);
                if (p.dsl) vkDestroyDescriptorSetLayout(dev_, p.dsl, nullptr);
                if (p.mod) vkDestroyShaderModule(dev_, p.mod, nullptr);
                p = Pipe{};
            }
            if (fence_) vkDestroyFence(dev_, fence_, nullptr);
            if (cmd_pool_) vkDestroyCommandPool(dev_, cmd_pool_, nullptr);
            vkDestroyDevice(dev_, nullptr);
        }
        dev_ = nullptr;
        if (instance_ && !shared_instance_ && vkDestroyInstance) vkDestroyInstance(instance_, nullptr);
        instance_ = nullptr;
#if defined(_WIN32)
        if (lib_) FreeLibrary(static_cast<HMODULE>(lib_));
#else
        if (lib_) dlclose(lib_);
#endif
        lib_ = nullptr;
    }
};

} // namespace bloodengine::vulkan

#endif

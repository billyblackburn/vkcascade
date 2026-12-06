#include "vknumpy_context.h"
#include "vknumpy_ggml.h"
#include "vknumpy_vma.h"

#include <vulkan/vulkan.h>

#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include "vk_mem_alloc.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

extern "C" {
ggml_backend_buffer_t ggml_backend_vk_wrap_vma_buffer(
    ggml_backend_t backend,
    void* vk_buffer_raw,
    size_t size,
    uint32_t memory_property_flags,
    void* mapped_ptr,
    void (*destroy_cb)(void*),
    void* user_data
);
}

namespace {

struct VknVmaState {
    std::mutex     mutex;
    bool           active          = false;
    ggml_backend_t backend         = nullptr;
    VmaAllocator   allocator       = VK_NULL_HANDLE;
    int            uma             = 0;
    int            rebar           = 0;
    int            bda             = 0;
    int            prefer_host     = 0;
    int            disable_hvv     = 0;
    int            allow_sysmem    = 0;
    uint64_t       max_buffer_size = 0;
    uint64_t       total_allocs    = 0;
    uint64_t       total_frees     = 0;
};

struct VknVmaHandle {
    VmaAllocator  allocator  = VK_NULL_HANDLE;
    VkBuffer      buffer     = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
};

struct AllocCandidate {
    VkMemoryPropertyFlags  required_flags;
    VkMemoryPropertyFlags  preferred_flags;
    VmaAllocationCreateFlags vma_flags;
};

VknVmaState g_vma;

void vkn_vma_destroy_cb(void* user_data) {
    auto* h = static_cast<VknVmaHandle*>(user_data);
    if (!h) return;
    {
        std::lock_guard<std::mutex> lock(g_vma.mutex);
        if (h->allocator != VK_NULL_HANDLE && h->buffer != VK_NULL_HANDLE && h->allocation != VK_NULL_HANDLE) {
            vmaDestroyBuffer(h->allocator, h->buffer, h->allocation);
        }
        g_vma.total_frees++;
    }
    delete h;
}

} // namespace

bool vkn_vma_init(ggml_backend_t backend) {
    std::lock_guard<std::mutex> lock(g_vma.mutex);
    if (g_vma.active && g_vma.backend == backend && g_vma.allocator != VK_NULL_HANDLE) {
        return true;
    }
    if (g_vma.allocator != VK_NULL_HANDLE) {
        vmaDestroyAllocator(g_vma.allocator);
        g_vma.allocator = VK_NULL_HANDLE;
        g_vma.active = false;
    }

    if (!backend) {
        return false;
    }

    VkInstance inst = vkn_ctx_instance();
    VkPhysicalDevice phys_dev = vkn_ctx_physical_device();
    VkDevice dev = vkn_ctx_device();
    const VknMemoryProfile* mp = vkn_ctx_memory_profile();
    if (inst == VK_NULL_HANDLE || phys_dev == VK_NULL_HANDLE || dev == VK_NULL_HANDLE || !mp) {
        return false;
    }

    int uma = mp->uma ? 1 : 0;
    int rebar = mp->rebar ? 1 : 0;
    int bda = mp->buffer_device_address ? 1 : 0;
    int prefer_host = mp->prefer_host_memory ? 1 : 0;
    int disable_hvv = mp->disable_host_visible_vidmem ? 1 : 0;
    int allow_sysmem = mp->allow_sysmem_fallback ? 1 : 0;
    uint64_t max_buf_size = mp->max_buffer_size;

    uint32_t eff_api = vkn_ctx_effective_api_version();
    uint32_t vma_api = VK_API_VERSION_1_2;
#if defined(VK_API_VERSION_1_4) && VMA_VULKAN_VERSION >= 1004000
    if (eff_api >= VK_API_VERSION_1_4) {
        vma_api = VK_API_VERSION_1_4;
    } else
#endif
#if VMA_VULKAN_VERSION >= 1003000
    if (eff_api >= VK_API_VERSION_1_3) {
        vma_api = VK_API_VERSION_1_3;
    }
#endif

    VmaVulkanFunctions vma_funcs{};
    vma_funcs.vkGetInstanceProcAddr = &vkGetInstanceProcAddr;
    vma_funcs.vkGetDeviceProcAddr   = &vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo ci{};
    ci.physicalDevice              = phys_dev;
    ci.device                      = dev;
    ci.instance                    = inst;
    ci.vulkanApiVersion            = vma_api;
    ci.pVulkanFunctions            = &vma_funcs;
    ci.preferredLargeHeapBlockSize = 64ULL * 1024ULL * 1024ULL;
    if (bda) {
        ci.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    }
    if (mp->has_memory_budget) {
        ci.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    }
#if VMA_KHR_MAINTENANCE5
    // VK_KHR_maintenance5 is core in Vulkan 1.4 (or enabled as an extension by VknContext)
    const VknEnabledExtensions* en = vkn_ctx_enabled_extensions();
    if (en && en->khr_maintenance5) {
        ci.flags |= VMA_ALLOCATOR_CREATE_KHR_MAINTENANCE5_BIT;
    }
#endif

    VmaAllocator allocator = VK_NULL_HANDLE;
    if (vmaCreateAllocator(&ci, &allocator) != VK_SUCCESS || allocator == VK_NULL_HANDLE) {
        return false;
    }

    g_vma.allocator       = allocator;
    g_vma.backend         = backend;
    g_vma.uma             = uma;
    g_vma.rebar           = rebar;
    g_vma.bda             = bda;
    g_vma.prefer_host     = prefer_host;
    g_vma.disable_hvv     = disable_hvv;
    g_vma.allow_sysmem    = allow_sysmem;
    g_vma.max_buffer_size = max_buf_size;
    g_vma.total_allocs    = 0;
    g_vma.total_frees     = 0;
    g_vma.active          = true;
    return true;
}

void vkn_vma_shutdown() {
    std::lock_guard<std::mutex> lock(g_vma.mutex);
    if (g_vma.allocator != VK_NULL_HANDLE) {
        vmaDestroyAllocator(g_vma.allocator);
        g_vma.allocator = VK_NULL_HANDLE;
    }
    g_vma.backend = nullptr;
    g_vma.active  = false;
}

bool vkn_vma_is_active() {
    std::lock_guard<std::mutex> lock(g_vma.mutex);
    return g_vma.active && g_vma.allocator != VK_NULL_HANDLE;
}

ggml_backend_buffer_t vkn_vma_alloc_buffer(size_t alloc_size, std::string& err_out) {
    VmaAllocator allocator = VK_NULL_HANDLE;
    ggml_backend_t backend = nullptr;
    int uma = 0, rebar = 0, bda = 0, prefer_host = 0, disable_hvv = 0, allow_sysmem = 0;
    uint64_t max_buf_size = 0;

    {
        std::lock_guard<std::mutex> lock(g_vma.mutex);
        if (!g_vma.active || g_vma.allocator == VK_NULL_HANDLE || !g_vma.backend) {
            err_out = "VMA allocator is not active";
            return nullptr;
        }
        allocator    = g_vma.allocator;
        backend      = g_vma.backend;
        uma          = g_vma.uma;
        rebar        = g_vma.rebar;
        bda          = g_vma.bda;
        prefer_host  = g_vma.prefer_host;
        disable_hvv  = g_vma.disable_hvv;
        allow_sysmem = g_vma.allow_sysmem;
        max_buf_size = g_vma.max_buffer_size;
    }

    if (max_buf_size > 0 && static_cast<uint64_t>(alloc_size) > max_buf_size) {
        err_out = "Requested buffer size exceeds device max_buffer_size";
        return nullptr;
    }

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = static_cast<VkDeviceSize>(alloc_size);
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (bda) {
        bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    std::vector<AllocCandidate> candidates;
    if (prefer_host) {
        candidates.push_back({
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VMA_ALLOCATION_CREATE_MAPPED_BIT
        });
        candidates.push_back({
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0,
            0
        });
    } else if (uma || (rebar && !disable_hvv)) {
        candidates.push_back({
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            VMA_ALLOCATION_CREATE_MAPPED_BIT
        });
        candidates.push_back({
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0,
            0
        });
        if (uma || allow_sysmem) {
            candidates.push_back({
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0,
                VMA_ALLOCATION_CREATE_MAPPED_BIT
            });
        }
    } else {
        candidates.push_back({
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0,
            0
        });
        if (allow_sysmem) {
            candidates.push_back({
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0,
                VMA_ALLOCATION_CREATE_MAPPED_BIT
            });
        }
    }

    VkBuffer          vk_buf     = VK_NULL_HANDLE;
    VmaAllocation     allocation = VK_NULL_HANDLE;
    VmaAllocationInfo alloc_info{};
    VkResult          last_res   = VK_ERROR_OUT_OF_DEVICE_MEMORY;

    {
        std::lock_guard<std::mutex> lock(g_vma.mutex);
        if (!g_vma.active || g_vma.allocator != allocator) {
            err_out = "VMA allocator was shut down";
            return nullptr;
        }
        for (const auto& cand : candidates) {
            VmaAllocationCreateInfo aci{};
            aci.usage          = VMA_MEMORY_USAGE_UNKNOWN;
            aci.requiredFlags  = cand.required_flags;
            aci.preferredFlags = cand.preferred_flags;
            aci.flags          = cand.vma_flags;

            vk_buf     = VK_NULL_HANDLE;
            allocation = VK_NULL_HANDLE;
            alloc_info = {};
            last_res   = vmaCreateBuffer(allocator, &bci, &aci, &vk_buf, &allocation, &alloc_info);
            if (last_res == VK_SUCCESS && vk_buf != VK_NULL_HANDLE && allocation != VK_NULL_HANDLE) {
                break;
            }
        }
        if (last_res != VK_SUCCESS || vk_buf == VK_NULL_HANDLE || allocation == VK_NULL_HANDLE) {
            err_out = "vmaCreateBuffer failed (VkResult=" + std::to_string(static_cast<int>(last_res)) + ")";
            return nullptr;
        }
        g_vma.total_allocs++;
    }

    VkMemoryPropertyFlags actual_mem_props = 0;
    vmaGetAllocationMemoryProperties(allocator, allocation, &actual_mem_props);

    void* mapped_ptr = nullptr;
    uint32_t ggml_mem_props = static_cast<uint32_t>(actual_mem_props);
    if (alloc_info.pMappedData != nullptr &&
        (actual_mem_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
        (actual_mem_props & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        mapped_ptr = alloc_info.pMappedData;
    } else {
        // Never allow ggml-vulkan to treat an unmapped/non-coherent buffer as CPU-dereferenceable
        ggml_mem_props &= ~static_cast<uint32_t>(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }

    auto* handle = new VknVmaHandle{allocator, vk_buf, allocation};
    ggml_backend_buffer_t wrapped = ggml_backend_vk_wrap_vma_buffer(
        backend,
        static_cast<void*>(vk_buf),
        alloc_size,
        ggml_mem_props,
        mapped_ptr,
        &vkn_vma_destroy_cb,
        handle
    );

    if (!wrapped) {
        vkn_vma_destroy_cb(handle);
        err_out = "ggml_backend_vk_wrap_vma_buffer failed";
        return nullptr;
    }
    return wrapped;
}

extern "C" {

int vkn_vma_stats(VknVmaStats* out) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));

    if (!vkn_vma_is_active()) {
        vkn_init();
    }

    std::lock_guard<std::mutex> lock(g_vma.mutex);
    out->total_allocs = g_vma.total_allocs;
    out->total_frees  = g_vma.total_frees;
    if (!g_vma.active || g_vma.allocator == VK_NULL_HANDLE) {
        out->active = 0;
        return 0;
    }

    VmaTotalStatistics stats{};
    vmaCalculateStatistics(g_vma.allocator, &stats);
    out->active           = 1;
    out->block_count      = stats.total.statistics.blockCount;
    out->allocation_count = stats.total.statistics.allocationCount;
    out->block_bytes      = static_cast<uint64_t>(stats.total.statistics.blockBytes);
    out->allocation_bytes = static_cast<uint64_t>(stats.total.statistics.allocationBytes);
    return 0;
}

} // extern "C"

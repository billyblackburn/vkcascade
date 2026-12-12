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
#include <unordered_map>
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
    ggml_backend_buffer_t wrapped = nullptr;
};

std::unordered_map<ggml_backend_buffer_t, VkBuffer> g_wrapped_buffers;
std::unordered_map<ggml_backend_buffer_t, void*> g_wrapped_host;
std::unordered_map<ggml_backend_buffer_t, VknVmaHandle*> g_wrapped_handles;
std::mutex g_wrapped_mutex;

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
    {
        std::lock_guard<std::mutex> lock(g_wrapped_mutex);
        if (h->wrapped != nullptr) {
            g_wrapped_buffers.erase(h->wrapped);
            g_wrapped_host.erase(h->wrapped);
            g_wrapped_handles.erase(h->wrapped);
        }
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
        // Guard against CPU/software drivers (notably Mesa Lavapipe / llvmpipe)
        // whose VK_EXT_memory_budget puts system-wide used RAM into heapUsage
        // instead of per-process usage. When host RAM is >50% full,
        // heapUsage >= heapBudget at startup, causing VMA to see 0 free memory
        // and fall back to a dedicated VkDeviceMemory allocation per buffer.
        bool use_budget = true;
        auto pfn_gpdp = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties"));
        if (pfn_gpdp) {
            VkPhysicalDeviceProperties dev_props{};
            pfn_gpdp(phys_dev, &dev_props);
            if (dev_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
                use_budget = false;
            }
        }
        if (use_budget) {
            auto pfn_gmp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(
                vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceMemoryProperties2"));
            if (pfn_gmp2) {
                VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
                budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
                VkPhysicalDeviceMemoryProperties2 mp2{};
                mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
                mp2.pNext = &budget;
                pfn_gmp2(phys_dev, &mp2);
                bool any_device_local = false;
                bool any_free_budget = false;
                for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount && i < VK_MAX_MEMORY_HEAPS; ++i) {
                    const VkMemoryHeap& h = mp2.memoryProperties.memoryHeaps[i];
                    if (h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                        any_device_local = true;
                        VkDeviceSize b = std::min(budget.heapBudget[i], h.size);
                        if (b > budget.heapUsage[i]) {
                            any_free_budget = true;
                        }
                    }
                }
                if (any_device_local && !any_free_budget) {
                    use_budget = false;
                }
            }
        }
        if (use_budget) {
            ci.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
        }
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

VkBuffer vkn_vma_handle_buffer(void* context) {
    auto* h = static_cast<VknVmaHandle*>(context);
    return h ? h->buffer : VK_NULL_HANDLE;
}

void* vkn_vma_lookup_host_ptr(ggml_backend_buffer_t buf) {
    std::lock_guard<std::mutex> lock(g_wrapped_mutex);
    auto it = g_wrapped_host.find(buf);
    return it == g_wrapped_host.end() ? nullptr : it->second;
}

VkBuffer vkn_vma_lookup_buffer(ggml_backend_buffer_t buf) {
    std::lock_guard<std::mutex> lock(g_wrapped_mutex);
    auto it = g_wrapped_buffers.find(buf);
    return it == g_wrapped_buffers.end() ? VK_NULL_HANDLE : it->second;
}

bool vkn_vma_is_active() {
    std::lock_guard<std::mutex> lock(g_vma.mutex);
    return g_vma.active && g_vma.allocator != VK_NULL_HANDLE;
}

ggml_backend_buffer_t vkn_vma_alloc_buffer(size_t alloc_size, std::string& err_out, bool host_only) {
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
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (bda) {
        bci.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    const uint32_t compute_qf  = vkn_ctx_compute_queue_family();
    const uint32_t transfer_qf = vkn_ctx_transfer_queue_family();
    const uint32_t concurrent_qfs[2] = { compute_qf, transfer_qf };
    if (compute_qf != UINT32_MAX && transfer_qf != UINT32_MAX && compute_qf != transfer_qf) {
        bci.sharingMode           = VK_SHARING_MODE_CONCURRENT;
        bci.queueFamilyIndexCount = 2;
        bci.pQueueFamilyIndices   = concurrent_qfs;
    } else {
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    std::vector<AllocCandidate> candidates;
    if (host_only) {
        candidates.push_back({
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            0,
            VMA_ALLOCATION_CREATE_MAPPED_BIT
        });
    } else if (prefer_host) {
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

    auto* handle = new VknVmaHandle{allocator, vk_buf, allocation, nullptr};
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
    {
        std::lock_guard<std::mutex> lock(g_wrapped_mutex);
        handle->wrapped = wrapped;
        g_wrapped_buffers[wrapped] = vk_buf;
        g_wrapped_host[wrapped] = alloc_info.pMappedData;
        g_wrapped_handles[wrapped] = handle;
    }
    return wrapped;
}

bool vkn_vma_alloc_staging(size_t nbytes, VknVmaStagingBuf* out) {
    if (!out) return false;
    *out = VknVmaStagingBuf{};
    size_t alloc_size = nbytes > 0 ? nbytes : 64;

    std::lock_guard<std::mutex> lock(g_vma.mutex);
    if (!g_vma.active || g_vma.allocator == VK_NULL_HANDLE) {
        return false;
    }

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = static_cast<VkDeviceSize>(alloc_size);
    bci.usage       = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage          = VMA_MEMORY_USAGE_UNKNOWN;
    aci.requiredFlags  = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    aci.preferredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    aci.flags          = VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VkBuffer          vk_buf     = VK_NULL_HANDLE;
    VmaAllocation     allocation = VK_NULL_HANDLE;
    VmaAllocationInfo alloc_info{};
    VkResult rc = vmaCreateBuffer(g_vma.allocator, &bci, &aci, &vk_buf, &allocation, &alloc_info);
    if (rc != VK_SUCCESS || vk_buf == VK_NULL_HANDLE || allocation == VK_NULL_HANDLE || !alloc_info.pMappedData) {
        if (vk_buf != VK_NULL_HANDLE && allocation != VK_NULL_HANDLE) {
            vmaDestroyBuffer(g_vma.allocator, vk_buf, allocation);
        }
        return false;
    }

    out->buffer     = vk_buf;
    out->allocation = static_cast<void*>(allocation);
    out->mapped     = alloc_info.pMappedData;
    out->size       = alloc_size;
    return true;
}

void vkn_vma_free_staging(VknVmaStagingBuf* buf) {
    if (!buf) return;
    std::lock_guard<std::mutex> lock(g_vma.mutex);
    if (g_vma.allocator != VK_NULL_HANDLE &&
        buf->buffer != VK_NULL_HANDLE &&
        buf->allocation != nullptr) {
        vmaDestroyBuffer(
            g_vma.allocator,
            buf->buffer,
            static_cast<VmaAllocation>(buf->allocation)
        );
    }
    *buf = VknVmaStagingBuf{};
}

bool vkn_vma_create_image2d(
    uint32_t          width,
    uint32_t          height,
    VkFormat          format,
    VkImageUsageFlags usage,
    VkImage*          out_image,
    void**            out_allocation
) {
    if (!out_image || !out_allocation || width == 0 || height == 0) {
        return false;
    }
    *out_image = VK_NULL_HANDLE;
    *out_allocation = nullptr;

    std::lock_guard<std::mutex> lock(g_vma.mutex);
    if (!g_vma.active || g_vma.allocator == VK_NULL_HANDLE) {
        return false;
    }

    VkImageCreateInfo ici{};
    ici.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType     = VK_IMAGE_TYPE_2D;
    ici.format        = format;
    ici.extent        = { width, height, 1 };
    ici.mipLevels     = 1;
    ici.arrayLayers   = 1;
    ici.samples       = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling        = VK_IMAGE_TILING_OPTIMAL;
    ici.usage         = usage;
    ici.sharingMode   = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage         = VMA_MEMORY_USAGE_UNKNOWN;
    aci.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    VkImage       img   = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VkResult rc = vmaCreateImage(g_vma.allocator, &ici, &aci, &img, &alloc, nullptr);
    if (rc != VK_SUCCESS) {
        aci.requiredFlags  = 0;
        aci.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        img = VK_NULL_HANDLE;
        alloc = VK_NULL_HANDLE;
        rc = vmaCreateImage(g_vma.allocator, &ici, &aci, &img, &alloc, nullptr);
    }
    if (rc != VK_SUCCESS || img == VK_NULL_HANDLE || alloc == nullptr) {
        return false;
    }

    *out_image = img;
    *out_allocation = static_cast<void*>(alloc);
    return true;
}

void vkn_vma_destroy_image2d(VkImage image, void* allocation) {
    if (image == VK_NULL_HANDLE || allocation == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_vma.mutex);
    if (g_vma.allocator != VK_NULL_HANDLE) {
        vmaDestroyImage(g_vma.allocator, image, static_cast<VmaAllocation>(allocation));
    }
}

extern "C" {

int vkn_vma_buffer_info(void* buf_raw, VknVmaBufferInfo* out) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    if (!buf_raw) return -2;
    auto buf = static_cast<ggml_backend_buffer_t>(buf_raw);

    std::lock_guard<std::mutex> lock(g_vma.mutex);
    if (!g_vma.active || g_vma.allocator == VK_NULL_HANDLE) return -3;

    VknVmaHandle* handle = nullptr;
    {
        std::lock_guard<std::mutex> wl(g_wrapped_mutex);
        auto it = g_wrapped_handles.find(buf);
        if (it == g_wrapped_handles.end()) return -4;
        handle = it->second;
    }
    if (!handle || handle->allocation == VK_NULL_HANDLE) return -5;

    VmaAllocationInfo info{};
    vmaGetAllocationInfo(g_vma.allocator, handle->allocation, &info);
    VkMemoryPropertyFlags flags = 0;
    vmaGetAllocationMemoryProperties(g_vma.allocator, handle->allocation, &flags);

    const VkPhysicalDeviceMemoryProperties* props = nullptr;
    vmaGetMemoryProperties(g_vma.allocator, &props);
    const uint32_t type = info.memoryType;
    const uint32_t heap = (props && type < props->memoryTypeCount)
                              ? props->memoryTypes[type].heapIndex
                              : 0;

    VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
    vmaGetHeapBudgets(g_vma.allocator, budgets);

    out->memory_type_index = type;
    out->heap_index        = heap;
    out->flags             = static_cast<uint32_t>(flags);
    out->allocation_size   = info.size;
    out->allocation_offset = info.offset;
    out->heap_size         = (props && heap < props->memoryHeapCount)
                                 ? props->memoryHeaps[heap].size
                                 : 0;
    out->heap_usage        = (heap < VK_MAX_MEMORY_HEAPS) ? budgets[heap].usage : 0;
    out->heap_budget       = (heap < VK_MAX_MEMORY_HEAPS) ? budgets[heap].budget : 0;
    out->is_device_local   = (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    out->is_host_visible   = (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    out->is_host_coherent  = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    out->is_host_cached    = (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;
    out->is_mapped         = info.pMappedData != nullptr;
    return 0;
}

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

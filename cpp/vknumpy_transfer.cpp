#include "vknumpy_context.h"
#include "vknumpy_ggml.h"
#include "vknumpy_vma.h"

#include "ggml-backend.h"

#include <vulkan/vulkan.h>

extern "C" {
int vkn_spv_flush(void);
}

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_set>
#include <vector>

ggml_backend_t vkn_internal_get_backend();
ggml_backend_buffer_t vkn_internal_get_buffer(const VknBuffer* buf);

extern "C" {
void* ggml_backend_vk_get_raw_buffer(ggml_backend_buffer_t buffer);
}

struct VknImage2D {
    VkImage         image      = VK_NULL_HANDLE;
    void*           allocation = nullptr;
    uint32_t        width      = 0;
    uint32_t        height     = 0;
    int             format     = VKN_IMG_RGBA8_UNORM;
    VkFormat        vk_format  = VK_FORMAT_R8G8B8A8_UNORM;
    size_t          bpp        = 4;
    VkImageLayout   layout     = VK_IMAGE_LAYOUT_UNDEFINED;
    bool            use_hic    = false;
};

namespace {

struct TransferSlot {
    VkCommandBuffer  cmd         = VK_NULL_HANDLE;
    VknVmaStagingBuf staging{};
    bool             in_flight   = false;
    uint64_t         ticket      = 0;
    bool             is_download = false;
    void*            dst_host    = nullptr;
    size_t           dst_bytes   = 0;
};

struct TransferState {
    bool          initialized        = false;
    bool          ok                 = false;
    VkDevice      dev                = VK_NULL_HANDLE;
    uint32_t      queue_family       = UINT32_MAX;
    bool          dedicated_queue    = false;
    bool          use_sync2          = false;
    bool          use_timeline       = false;
    bool          host_image_copy_ok = false;

    VkCommandPool cmd_pool           = VK_NULL_HANDLE;
    VkCommandBuffer sync_img_cmd     = VK_NULL_HANDLE;
    VkFence       fallback_fence     = VK_NULL_HANDLE;
    VkSemaphore   timeline           = VK_NULL_HANDLE;
    uint64_t      timeline_value     = 0;
    uint64_t      completed_value    = 0;
    uint64_t      last_upload_ticket = 0;
    uint64_t      consumed_upload_ticket = 0;

    uint64_t      async_transfer_submits = 0;
    uint64_t      host_image_copy_ops    = 0;

    std::vector<TransferSlot>        slots;
    std::unordered_set<VknImage2D*>  live_images;
};

std::mutex g_transfer_mutex;
TransferState g_xfer;

const char* vkn_getenv(const char* primary, const char* legacy = nullptr) {
    if (const char* v = std::getenv(primary); v && v[0]) return v;
    if (legacy) {
        if (const char* v = std::getenv(legacy); v && v[0]) return v;
    }
    return nullptr;
}

bool env_truthy(const char* name, const char* legacy = nullptr) {
    const char* v = vkn_getenv(name, legacy);
    if (!v || !v[0]) return false;
    return std::strcmp(v, "1") == 0 ||
           std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 ||
           std::strcmp(v, "yes") == 0;
}

bool map_image_format(int format, VkFormat* out_fmt, size_t* out_bpp) {
    switch (format) {
        case VKN_IMG_RGBA8_UNORM:
            *out_fmt = VK_FORMAT_R8G8B8A8_UNORM;
            *out_bpp = 4;
            return true;
        case VKN_IMG_R32_SFLOAT:
            *out_fmt = VK_FORMAT_R32_SFLOAT;
            *out_bpp = 4;
            return true;
        case VKN_IMG_RGBA32_SFLOAT:
            *out_fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
            *out_bpp = 16;
            return true;
        default:
            return false;
    }
}

bool probe_host_image_copy_layouts(VkInstance inst, VkPhysicalDevice phys, const VknEnabledExtensions* en) {
#if !defined(VK_VERSION_1_4) && !defined(VK_EXT_host_image_copy)
    (void)inst;
    (void)phys;
    (void)en;
    return false;
#else
    if (!en || !en->ext_host_image_copy || env_truthy("VKCASCADE_DISABLE_HOST_IMAGE_COPY", "VKDATA_DISABLE_HOST_IMAGE_COPY")) {
        return false;
    }
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
    if (!disp || !disp->copyMemoryToImage || !disp->copyImageToMemory || !disp->transitionImageLayout) {
        return false;
    }
    auto pfn_gp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2"));
    if (!pfn_gp2) {
        return false;
    }

    auto has_general_layout = [](const VkImageLayout* layouts, uint32_t count) -> bool {
        if (!layouts || count == 0) return false;
        for (uint32_t i = 0; i < count; ++i) {
            if (layouts[i] == VK_IMAGE_LAYOUT_GENERAL) {
                return true;
            }
        }
        return false;
    };

#if defined(VK_VERSION_1_4)
    if (en->vk_14) {
        VkPhysicalDeviceVulkan14Properties vk14p{};
        vk14p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &vk14p;
        pfn_gp2(phys, &props2);

        if (vk14p.copySrcLayoutCount == 0 || vk14p.copyDstLayoutCount == 0) {
            return false;
        }
        std::vector<VkImageLayout> src_layouts(vk14p.copySrcLayoutCount);
        std::vector<VkImageLayout> dst_layouts(vk14p.copyDstLayoutCount);
        vk14p.pCopySrcLayouts = src_layouts.data();
        vk14p.pCopyDstLayouts = dst_layouts.data();
        pfn_gp2(phys, &props2);
        return has_general_layout(src_layouts.data(), vk14p.copySrcLayoutCount) &&
               has_general_layout(dst_layouts.data(), vk14p.copyDstLayoutCount);
    }
#endif
#ifdef VK_EXT_host_image_copy
    VkPhysicalDeviceHostImageCopyPropertiesEXT hicp{};
    hicp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &hicp;
    pfn_gp2(phys, &props2);
    if (hicp.copySrcLayoutCount == 0 || hicp.copyDstLayoutCount == 0) {
        return false;
    }
    std::vector<VkImageLayout> src_layouts(hicp.copySrcLayoutCount);
    std::vector<VkImageLayout> dst_layouts(hicp.copyDstLayoutCount);
    hicp.pCopySrcLayouts = src_layouts.data();
    hicp.pCopyDstLayouts = dst_layouts.data();
    pfn_gp2(phys, &props2);
    return has_general_layout(src_layouts.data(), hicp.copySrcLayoutCount) &&
           has_general_layout(dst_layouts.data(), hicp.copyDstLayoutCount);
#else
    return false;
#endif
#endif
}

bool ensure_transfer_locked() {
    if (g_xfer.initialized) {
        return g_xfer.ok;
    }
    g_xfer.initialized = true;

    VkInstance inst = vkn_ctx_instance();
    VkPhysicalDevice phys = vkn_ctx_physical_device();
    g_xfer.dev = vkn_ctx_device();
    g_xfer.queue_family = vkn_ctx_transfer_queue_family();
    if (inst == VK_NULL_HANDLE || phys == VK_NULL_HANDLE ||
        g_xfer.dev == VK_NULL_HANDLE || g_xfer.queue_family == UINT32_MAX) {
        g_xfer.ok = false;
        return false;
    }

    const VknEnabledExtensions* en = vkn_ctx_enabled_extensions();
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();

    g_xfer.dedicated_queue = vkn_ctx_has_dedicated_transfer_queue();
    g_xfer.use_sync2 = (en && en->khr_synchronization2 && disp &&
                        disp->cmdPipelineBarrier2 && disp->queueSubmit2 &&
                        !env_truthy("VKCASCADE_DISABLE_SYNC2", "VKDATA_DISABLE_SYNC2"));
    g_xfer.use_timeline = (en && en->khr_timeline_semaphore && disp &&
                           disp->waitSemaphores && disp->getSemaphoreCounterValue &&
                           !env_truthy("VKCASCADE_DISABLE_TIMELINE_SEMAPHORE", "VKDATA_DISABLE_TIMELINE_SEMAPHORE"));
    g_xfer.host_image_copy_ok = probe_host_image_copy_layouts(inst, phys, en);

    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = g_xfer.queue_family;
    if (vkCreateCommandPool(g_xfer.dev, &cp_ci, nullptr, &g_xfer.cmd_pool) != VK_SUCCESS) {
        g_xfer.ok = false;
        return false;
    }

    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = g_xfer.cmd_pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(g_xfer.dev, &cb_ai, &g_xfer.sync_img_cmd) != VK_SUCCESS) {
        g_xfer.ok = false;
        return false;
    }

    VkFenceCreateInfo f_ci{};
    f_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(g_xfer.dev, &f_ci, nullptr, &g_xfer.fallback_fence) != VK_SUCCESS) {
        g_xfer.ok = false;
        return false;
    }

    if (g_xfer.use_timeline) {
        VkSemaphoreTypeCreateInfo st_ci{};
        st_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        st_ci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        st_ci.initialValue = 0;

        VkSemaphoreCreateInfo s_ci{};
        s_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        s_ci.pNext = &st_ci;
        if (vkCreateSemaphore(g_xfer.dev, &s_ci, nullptr, &g_xfer.timeline) != VK_SUCCESS) {
            g_xfer.timeline = VK_NULL_HANDLE;
            g_xfer.use_timeline = false;
        }
    }

    g_xfer.ok = true;
    return true;
}

uint64_t query_timeline_locked() {
    if (!g_xfer.use_timeline || g_xfer.timeline == VK_NULL_HANDLE) {
        return g_xfer.completed_value;
    }
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
    if (!disp || !disp->getSemaphoreCounterValue) {
        return g_xfer.completed_value;
    }
    uint64_t val = g_xfer.completed_value;
    if (disp->getSemaphoreCounterValue(g_xfer.dev, g_xfer.timeline, &val) == VK_SUCCESS) {
        if (val > g_xfer.completed_value) {
            g_xfer.completed_value = val;
        }
    }
    return g_xfer.completed_value;
}

void reclaim_slots_locked(uint64_t completed_ticket) {
    for (auto& slot : g_xfer.slots) {
        if (slot.in_flight && slot.ticket <= completed_ticket) {
            if (slot.is_download && slot.dst_host && slot.dst_bytes > 0 && slot.staging.mapped) {
                std::memcpy(slot.dst_host, slot.staging.mapped, slot.dst_bytes);
            }
            slot.in_flight = false;
            slot.ticket = 0;
            slot.is_download = false;
            slot.dst_host = nullptr;
            slot.dst_bytes = 0;
        }
    }
}

int wait_timeline_locked(uint64_t target) {
    if (target == 0 || target <= g_xfer.completed_value) {
        reclaim_slots_locked(g_xfer.completed_value);
        return 0;
    }
    if (!g_xfer.use_timeline || g_xfer.timeline == VK_NULL_HANDLE) {
        return 0;
    }
    uint64_t cur = query_timeline_locked();
    if (cur >= target) {
        reclaim_slots_locked(cur);
        return 0;
    }
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
    if (!disp || !disp->waitSemaphores) {
        return -1;
    }
    VkSemaphoreWaitInfo wi{};
    wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores = &g_xfer.timeline;
    wi.pValues = &target;
    VkResult rc = disp->waitSemaphores(g_xfer.dev, &wi, UINT64_MAX);
    if (rc != VK_SUCCESS) {
        return -1;
    }
    if (target > g_xfer.completed_value) {
        g_xfer.completed_value = target;
    }
    reclaim_slots_locked(g_xfer.completed_value);
    return 0;
}

int acquire_slot_locked(size_t needed_bytes, size_t* out_idx) {
    uint64_t completed = query_timeline_locked();
    reclaim_slots_locked(completed);

    size_t idx = SIZE_MAX;
    for (size_t i = 0; i < g_xfer.slots.size(); ++i) {
        if (!g_xfer.slots[i].in_flight) {
            idx = i;
            break;
        }
    }
    if (idx == SIZE_MAX) {
        if (g_xfer.slots.size() >= 8) {
            // Reclaim oldest in-flight slot to keep staging bounded
            uint64_t oldest = UINT64_MAX;
            for (const auto& s : g_xfer.slots) {
                if (s.in_flight && s.ticket < oldest) {
                    oldest = s.ticket;
                }
            }
            if (oldest != UINT64_MAX) {
                if (wait_timeline_locked(oldest) != 0) {
                    return -1;
                }
            }
            for (size_t i = 0; i < g_xfer.slots.size(); ++i) {
                if (!g_xfer.slots[i].in_flight) {
                    idx = i;
                    break;
                }
            }
        }
    }
    if (idx == SIZE_MAX) {
        TransferSlot fresh{};
        VkCommandBufferAllocateInfo cb_ai{};
        cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cb_ai.commandPool = g_xfer.cmd_pool;
        cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_ai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(g_xfer.dev, &cb_ai, &fresh.cmd) != VK_SUCCESS) {
            return -1;
        }
        g_xfer.slots.push_back(fresh);
        idx = g_xfer.slots.size() - 1;
    }

    TransferSlot& slot = g_xfer.slots[idx];
    size_t req = needed_bytes > 0 ? needed_bytes : 64;
    if (slot.staging.size < req) {
        vkn_vma_free_staging(&slot.staging);
        if (!vkn_vma_alloc_staging(req, &slot.staging)) {
            return -1;
        }
    }

    *out_idx = idx;
    return 0;
}

VkBuffer get_vk_buf(const VknBuffer* buf) {
    ggml_backend_buffer_t gbuf = vkn_internal_get_buffer(buf);
    if (!gbuf) return VK_NULL_HANDLE;
    return static_cast<VkBuffer>(ggml_backend_vk_get_raw_buffer(gbuf));
}

void record_image_barrier_transfer(
    VkCommandBuffer cmd,
    VkImage         image,
    VkImageLayout   old_layout,
    VkImageLayout   new_layout,
    bool            src_is_transfer,
    bool            dst_is_transfer
) {
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
    if (g_xfer.use_sync2 && disp && disp->cmdPipelineBarrier2) {
        VkImageMemoryBarrier2 imb{};
        imb.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        imb.srcStageMask        = src_is_transfer ? VK_PIPELINE_STAGE_2_COPY_BIT : VK_PIPELINE_STAGE_2_NONE;
        imb.srcAccessMask       = src_is_transfer ? (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT) : 0;
        imb.dstStageMask        = dst_is_transfer ? VK_PIPELINE_STAGE_2_COPY_BIT : VK_PIPELINE_STAGE_2_NONE;
        imb.dstAccessMask       = dst_is_transfer ? (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT) : 0;
        imb.oldLayout           = old_layout;
        imb.newLayout           = new_layout;
        imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        imb.image               = image;
        imb.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

        VkDependencyInfo dep{};
        dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers    = &imb;
        disp->cmdPipelineBarrier2(cmd, &dep);
        return;
    }
#endif

    VkImageMemoryBarrier imb{};
    imb.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    imb.srcAccessMask       = src_is_transfer ? (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT) : 0;
    imb.dstAccessMask       = dst_is_transfer ? (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT) : 0;
    imb.oldLayout           = old_layout;
    imb.newLayout           = new_layout;
    imb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imb.image               = image;
    imb.subresourceRange    = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

    vkCmdPipelineBarrier(
        cmd,
        src_is_transfer ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        dst_is_transfer ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &imb
    );
}

bool format_supports_host_transfer(VkFormat vk_fmt) {
#if defined(VK_VERSION_1_4) || defined(VK_EXT_host_image_copy)
    VkInstance inst = vkn_ctx_instance();
    VkPhysicalDevice phys = vkn_ctx_physical_device();
    if (inst == VK_NULL_HANDLE || phys == VK_NULL_HANDLE) {
        return false;
    }
    auto pfn_gfp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties2>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceFormatProperties2"));
    if (!pfn_gfp2) {
        return false;
    }
    VkFormatProperties3 fp3{};
    fp3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
    VkFormatProperties2 fp2{};
    fp2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    fp2.pNext = &fp3;
    pfn_gfp2(phys, vk_fmt, &fp2);
#if defined(VK_VERSION_1_4)
    return (fp3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT) != 0;
#else
    return (fp3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT) != 0;
#endif
#else
    (void)vk_fmt;
    return false;
#endif
}

int copy_image2d_buffer_sync_locked(VknImage2D* img, VkBuffer vk_buf, size_t offset, bool to_image) {
    wait_timeline_locked(g_xfer.timeline_value);

    if (vkResetCommandBuffer(g_xfer.sync_img_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(g_xfer.sync_img_cmd, &bi) != VK_SUCCESS) return -1;

    const VkImageLayout xfer_layout = to_image ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
                                               : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    record_image_barrier_transfer(g_xfer.sync_img_cmd, img->image, img->layout, xfer_layout, false, true);

    VkBufferImageCopy region{};
    region.bufferOffset      = static_cast<VkDeviceSize>(offset);
    region.bufferRowLength   = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource  = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.imageOffset       = { 0, 0, 0 };
    region.imageExtent       = { img->width, img->height, 1 };
    if (to_image) {
        vkCmdCopyBufferToImage(g_xfer.sync_img_cmd, vk_buf, img->image, xfer_layout, 1, &region);
    } else {
        vkCmdCopyImageToBuffer(g_xfer.sync_img_cmd, img->image, xfer_layout, vk_buf, 1, &region);
    }

    record_image_barrier_transfer(g_xfer.sync_img_cmd, img->image, xfer_layout, VK_IMAGE_LAYOUT_GENERAL, true, false);

    if (vkEndCommandBuffer(g_xfer.sync_img_cmd) != VK_SUCCESS) return -1;
    if (vkn_ctx_submit_transfer_sync2(
            g_xfer.sync_img_cmd,
            VK_NULL_HANDLE, 0, 0,
            VK_NULL_HANDLE, 0, 0,
            g_xfer.fallback_fence,
            g_xfer.use_sync2
        ) != 0) {
        return -1;
    }
    VkResult wrc = vkWaitForFences(g_xfer.dev, 1, &g_xfer.fallback_fence, VK_TRUE, UINT64_MAX);
    VkResult rrc = vkResetFences(g_xfer.dev, 1, &g_xfer.fallback_fence);
    if (wrc != VK_SUCCESS || rrc != VK_SUCCESS) return -1;
    img->layout = VK_IMAGE_LAYOUT_GENERAL;
    return 0;
}

} // namespace

void vkn_internal_transfer_wait_all_unlocked() {
    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (!g_xfer.initialized || !g_xfer.ok) {
        return;
    }
    wait_timeline_locked(g_xfer.timeline_value);
}

bool vkn_internal_transfer_consume_upload_wait(VkSemaphore* out_sem, uint64_t* out_val) {
    if (!out_sem || !out_val) return false;
    *out_sem = VK_NULL_HANDLE;
    *out_val = 0;

    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (!g_xfer.initialized || !g_xfer.ok || !g_xfer.use_timeline || g_xfer.timeline == VK_NULL_HANDLE) {
        return false;
    }
    if (g_xfer.last_upload_ticket <= g_xfer.consumed_upload_ticket) {
        return false;
    }
    uint64_t target = g_xfer.last_upload_ticket;
    uint64_t completed = query_timeline_locked();
    reclaim_slots_locked(completed);
    g_xfer.consumed_upload_ticket = target;
    if (completed >= target) {
        return false;
    }
    *out_sem = g_xfer.timeline;
    *out_val = target;
    return true;
}

void vkn_internal_transfer_runtime_stats(
    int32_t*  out_dedicated_q,
    int32_t*  out_hic_active,
    uint64_t* out_async_submits,
    uint64_t* out_hic_ops
) {
    // Call ensure_transfer_locked lazily so runtime_info() always reflects live HIC & transfer-queue status
    vkn_internal_get_backend();
    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    bool ready = ensure_transfer_locked();
    if (out_dedicated_q)   *out_dedicated_q   = (ready && g_xfer.dedicated_queue) ? 1 : 0;
    if (out_hic_active)    *out_hic_active    = (ready && g_xfer.host_image_copy_ok) ? 1 : 0;
    if (out_async_submits) *out_async_submits = g_xfer.async_transfer_submits;
    if (out_hic_ops)       *out_hic_ops       = g_xfer.host_image_copy_ops;
}

void vkn_transfer_shutdown() {
    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (g_xfer.dev != VK_NULL_HANDLE) {
        if (g_xfer.use_timeline && g_xfer.timeline != VK_NULL_HANDLE && g_xfer.timeline_value > g_xfer.completed_value) {
            wait_timeline_locked(g_xfer.timeline_value);
        }
        for (VknImage2D* img : g_xfer.live_images) {
            if (img && img->image != VK_NULL_HANDLE) {
                vkn_vma_destroy_image2d(img->image, img->allocation);
                img->image = VK_NULL_HANDLE;
                img->allocation = nullptr;
            }
        }
        g_xfer.live_images.clear();

        for (auto& slot : g_xfer.slots) {
            vkn_vma_free_staging(&slot.staging);
        }
        g_xfer.slots.clear();

        if (g_xfer.timeline != VK_NULL_HANDLE) {
            vkDestroySemaphore(g_xfer.dev, g_xfer.timeline, nullptr);
            g_xfer.timeline = VK_NULL_HANDLE;
        }
        if (g_xfer.fallback_fence != VK_NULL_HANDLE) {
            vkDestroyFence(g_xfer.dev, g_xfer.fallback_fence, nullptr);
            g_xfer.fallback_fence = VK_NULL_HANDLE;
        }
        if (g_xfer.cmd_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(g_xfer.dev, g_xfer.cmd_pool, nullptr);
            g_xfer.cmd_pool = VK_NULL_HANDLE;
        }
    } else {
        g_xfer.live_images.clear();
        g_xfer.slots.clear();
    }
    g_xfer.sync_img_cmd = VK_NULL_HANDLE;
    g_xfer.dev = VK_NULL_HANDLE;
    g_xfer.queue_family = UINT32_MAX;
    g_xfer.dedicated_queue = false;
    g_xfer.use_sync2 = false;
    g_xfer.use_timeline = false;
    g_xfer.host_image_copy_ok = false;
    g_xfer.timeline_value = 0;
    g_xfer.completed_value = 0;
    g_xfer.last_upload_ticket = 0;
    g_xfer.consumed_upload_ticket = 0;
    g_xfer.async_transfer_submits = 0;
    g_xfer.host_image_copy_ops = 0;
    g_xfer.ok = false;
    g_xfer.initialized = false;
}

extern "C" {

int vkn_buf_upload_async(
    VknBuffer*  buf,
    size_t      offset,
    const void* src,
    size_t      nbytes,
    uint64_t*   out_ticket
) {
    if (!buf || (!src && nbytes > 0)) return -1;
    size_t buf_sz = vkn_buf_size(buf);
    if (offset > buf_sz || nbytes > (buf_sz - offset)) return -1;

    if (!vkn_internal_get_backend()) return -1;

    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (!ensure_transfer_locked()) return -1;
    if (nbytes == 0) {
        if (out_ticket) *out_ticket = g_xfer.completed_value;
        return 0;
    }

    VkBuffer dst_vk = get_vk_buf(buf);
    if (dst_vk == VK_NULL_HANDLE) return -1;

    size_t slot_idx = 0;
    if (acquire_slot_locked(nbytes, &slot_idx) != 0) return -1;
    TransferSlot& slot = g_xfer.slots[slot_idx];

    std::memcpy(slot.staging.mapped, src, nbytes);

    if (vkResetCommandBuffer(slot.cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(slot.cmd, &bi) != VK_SUCCESS) return -1;

    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = static_cast<VkDeviceSize>(offset);
    region.size      = static_cast<VkDeviceSize>(nbytes);
    vkCmdCopyBuffer(slot.cmd, slot.staging.buffer, dst_vk, 1, &region);

    if (vkEndCommandBuffer(slot.cmd) != VK_SUCCESS) return -1;

    uint64_t ticket = ++g_xfer.timeline_value;
    VkSemaphore sig_sem = g_xfer.use_timeline ? g_xfer.timeline : VK_NULL_HANDLE;
    VkFence sub_fence = g_xfer.use_timeline ? VK_NULL_HANDLE : g_xfer.fallback_fence;
#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
    uint64_t stage_copy = VK_PIPELINE_STAGE_2_COPY_BIT;
#else
    uint64_t stage_copy = 0;
#endif
    if (vkn_ctx_submit_transfer_sync2(
            slot.cmd,
            VK_NULL_HANDLE, 0, 0,
            sig_sem, ticket, stage_copy,
            sub_fence,
            g_xfer.use_sync2
        ) != 0) {
        return -1;
    }

    g_xfer.async_transfer_submits++;
    if (g_xfer.use_timeline) {
        slot.in_flight   = true;
        slot.ticket      = ticket;
        slot.is_download = false;
        slot.dst_host    = nullptr;
        slot.dst_bytes   = 0;
        if (ticket > g_xfer.last_upload_ticket) {
            g_xfer.last_upload_ticket = ticket;
        }
    } else {
        VkResult wrc = vkWaitForFences(g_xfer.dev, 1, &g_xfer.fallback_fence, VK_TRUE, UINT64_MAX);
        VkResult rrc = vkResetFences(g_xfer.dev, 1, &g_xfer.fallback_fence);
        if (wrc != VK_SUCCESS || rrc != VK_SUCCESS) return -1;
        if (ticket > g_xfer.completed_value) {
            g_xfer.completed_value = ticket;
        }
    }

    if (out_ticket) *out_ticket = ticket;
    return 0;
}

int vkn_buf_download_async(
    const VknBuffer* buf,
    size_t           offset,
    void*            dst,
    size_t           nbytes,
    uint64_t*        out_ticket
) {
    if (!buf || (!dst && nbytes > 0)) return -1;
    size_t buf_sz = vkn_buf_size(buf);
    if (offset > buf_sz || nbytes > (buf_sz - offset)) return -1;

    if (!vkn_internal_get_backend()) return -1;
    // Ensure prior compute work writing `buf` finishes before transfer-queue copy reads it
    if (vkn_spv_flush() != 0) return -1;

    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (!ensure_transfer_locked()) return -1;
    if (nbytes == 0) {
        if (out_ticket) *out_ticket = g_xfer.completed_value;
        return 0;
    }

    VkBuffer src_vk = get_vk_buf(buf);
    if (src_vk == VK_NULL_HANDLE) return -1;

    size_t slot_idx = 0;
    if (acquire_slot_locked(nbytes, &slot_idx) != 0) return -1;
    TransferSlot& slot = g_xfer.slots[slot_idx];

    if (vkResetCommandBuffer(slot.cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(slot.cmd, &bi) != VK_SUCCESS) return -1;

    VkBufferCopy region{};
    region.srcOffset = static_cast<VkDeviceSize>(offset);
    region.dstOffset = 0;
    region.size      = static_cast<VkDeviceSize>(nbytes);
    vkCmdCopyBuffer(slot.cmd, src_vk, slot.staging.buffer, 1, &region);

    if (vkEndCommandBuffer(slot.cmd) != VK_SUCCESS) return -1;

    uint64_t ticket = ++g_xfer.timeline_value;
    VkSemaphore sig_sem = g_xfer.use_timeline ? g_xfer.timeline : VK_NULL_HANDLE;
    VkFence sub_fence = g_xfer.use_timeline ? VK_NULL_HANDLE : g_xfer.fallback_fence;
#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
    uint64_t stage_copy = VK_PIPELINE_STAGE_2_COPY_BIT;
#else
    uint64_t stage_copy = 0;
#endif
    if (vkn_ctx_submit_transfer_sync2(
            slot.cmd,
            VK_NULL_HANDLE, 0, 0,
            sig_sem, ticket, stage_copy,
            sub_fence,
            g_xfer.use_sync2
        ) != 0) {
        return -1;
    }

    g_xfer.async_transfer_submits++;
    if (g_xfer.use_timeline) {
        slot.in_flight   = true;
        slot.ticket      = ticket;
        slot.is_download = true;
        slot.dst_host    = dst;
        slot.dst_bytes   = nbytes;
    } else {
        VkResult wrc = vkWaitForFences(g_xfer.dev, 1, &g_xfer.fallback_fence, VK_TRUE, UINT64_MAX);
        VkResult rrc = vkResetFences(g_xfer.dev, 1, &g_xfer.fallback_fence);
        if (wrc != VK_SUCCESS || rrc != VK_SUCCESS) return -1;
        std::memcpy(dst, slot.staging.mapped, nbytes);
        if (ticket > g_xfer.completed_value) {
            g_xfer.completed_value = ticket;
        }
    }

    if (out_ticket) *out_ticket = ticket;
    return 0;
}

int vkn_transfer_wait(uint64_t ticket) {
    if (!vkn_internal_get_backend()) return -1;
    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (!ensure_transfer_locked()) return -1;
    return wait_timeline_locked(ticket);
}

int vkn_transfer_wait_all(void) {
    if (!vkn_internal_get_backend()) return -1;
    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (!ensure_transfer_locked()) return -1;
    return wait_timeline_locked(g_xfer.timeline_value);
}

VknImage2D* vkn_image2d_create(uint32_t width, uint32_t height, int format) {
    VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
    size_t bpp = 0;
    if (width == 0 || height == 0 || !map_image_format(format, &vk_fmt, &bpp)) {
        return nullptr;
    }
    if (!vkn_internal_get_backend()) return nullptr;

    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (!ensure_transfer_locked()) return nullptr;

    bool use_hic = g_xfer.host_image_copy_ok && format_supports_host_transfer(vk_fmt);
    VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
#if defined(VK_VERSION_1_4)
    if (use_hic) {
        usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
    }
#elif defined(VK_EXT_host_image_copy)
    if (use_hic) {
        usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
    }
#endif

    VkImage image = VK_NULL_HANDLE;
    void* alloc = nullptr;
    if (!vkn_vma_create_image2d(width, height, vk_fmt, usage, &image, &alloc)) {
        return nullptr;
    }

    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
#if defined(VK_VERSION_1_4) || defined(VK_EXT_host_image_copy)
    if (use_hic) {
        const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
        VkHostImageLayoutTransitionInfo tr{};
        tr.sType            = VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO;
        tr.image            = image;
        tr.oldLayout        = VK_IMAGE_LAYOUT_UNDEFINED;
        tr.newLayout        = VK_IMAGE_LAYOUT_GENERAL;
        tr.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        if (disp && disp->transitionImageLayout &&
            disp->transitionImageLayout(g_xfer.dev, 1, &tr) == VK_SUCCESS) {
            layout = VK_IMAGE_LAYOUT_GENERAL;
        } else {
            vkn_vma_destroy_image2d(image, alloc);
            return nullptr;
        }
    }
#endif

    auto* img = new VknImage2D();
    img->image      = image;
    img->allocation = alloc;
    img->width      = width;
    img->height     = height;
    img->format     = format;
    img->vk_format  = vk_fmt;
    img->bpp        = bpp;
    img->layout     = layout;
    img->use_hic    = use_hic;
    g_xfer.live_images.insert(img);
    return img;
}

void vkn_image2d_destroy(VknImage2D* img) {
    if (!img) return;
    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    g_xfer.live_images.erase(img);
    if (img->image != VK_NULL_HANDLE) {
        if (g_xfer.initialized && g_xfer.ok && g_xfer.timeline_value > g_xfer.completed_value) {
            wait_timeline_locked(g_xfer.timeline_value);
        }
        vkn_vma_destroy_image2d(img->image, img->allocation);
        img->image = VK_NULL_HANDLE;
        img->allocation = nullptr;
    }
    delete img;
}

int vkn_image2d_uses_host_copy(const VknImage2D* img) {
    return (img && img->use_hic) ? 1 : 0;
}

int vkn_image2d_upload(VknImage2D* img, const void* host_data, size_t nbytes) {
    if (!img || !host_data) return -1;
    size_t expected = static_cast<size_t>(img->width) * static_cast<size_t>(img->height) * img->bpp;
    if (nbytes != expected) return -1;
    if (!vkn_internal_get_backend()) return -1;

    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (!ensure_transfer_locked() || img->image == VK_NULL_HANDLE) return -1;

#if defined(VK_VERSION_1_4) || defined(VK_EXT_host_image_copy)
    if (img->use_hic) {
        const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
        if (!disp || !disp->copyMemoryToImage) return -1;

        VkMemoryToImageCopy region{};
        region.sType             = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY;
        region.pHostPointer      = host_data;
        region.memoryRowLength   = 0;
        region.memoryImageHeight = 0;
        region.imageSubresource  = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.imageOffset       = { 0, 0, 0 };
        region.imageExtent       = { img->width, img->height, 1 };

        VkCopyMemoryToImageInfo info{};
        info.sType          = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO;
        info.flags          = 0;
        info.dstImage       = img->image;
        info.dstImageLayout = img->layout;
        info.regionCount    = 1;
        info.pRegions       = &region;

        if (disp->copyMemoryToImage(g_xfer.dev, &info) != VK_SUCCESS) {
            return -1;
        }
        g_xfer.host_image_copy_ops++;
        return 0;
    }
#endif

    // Staging buffer + command-buffer fallback
    wait_timeline_locked(g_xfer.timeline_value);
    size_t slot_idx = 0;
    if (acquire_slot_locked(nbytes, &slot_idx) != 0) return -1;
    TransferSlot& slot = g_xfer.slots[slot_idx];
    std::memcpy(slot.staging.mapped, host_data, nbytes);

    if (vkResetCommandBuffer(g_xfer.sync_img_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(g_xfer.sync_img_cmd, &bi) != VK_SUCCESS) return -1;

    record_image_barrier_transfer(
        g_xfer.sync_img_cmd, img->image,
        img->layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        false, true
    );

    VkBufferImageCopy region{};
    region.bufferOffset      = 0;
    region.bufferRowLength   = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource  = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.imageOffset       = { 0, 0, 0 };
    region.imageExtent       = { img->width, img->height, 1 };
    vkCmdCopyBufferToImage(
        g_xfer.sync_img_cmd,
        slot.staging.buffer,
        img->image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1, &region
    );

    record_image_barrier_transfer(
        g_xfer.sync_img_cmd, img->image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
        true, false
    );

    if (vkEndCommandBuffer(g_xfer.sync_img_cmd) != VK_SUCCESS) return -1;
    if (vkn_ctx_submit_transfer_sync2(
            g_xfer.sync_img_cmd,
            VK_NULL_HANDLE, 0, 0,
            VK_NULL_HANDLE, 0, 0,
            g_xfer.fallback_fence,
            g_xfer.use_sync2
        ) != 0) {
        return -1;
    }
    VkResult wrc = vkWaitForFences(g_xfer.dev, 1, &g_xfer.fallback_fence, VK_TRUE, UINT64_MAX);
    VkResult rrc = vkResetFences(g_xfer.dev, 1, &g_xfer.fallback_fence);
    if (wrc != VK_SUCCESS || rrc != VK_SUCCESS) return -1;
    img->layout = VK_IMAGE_LAYOUT_GENERAL;
    return 0;
}

int vkn_image2d_download(const VknImage2D* img, void* host_data, size_t nbytes) {
    if (!img || !host_data) return -1;
    size_t expected = static_cast<size_t>(img->width) * static_cast<size_t>(img->height) * img->bpp;
    if (nbytes != expected) return -1;
    if (!vkn_internal_get_backend()) return -1;

    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (!ensure_transfer_locked() || img->image == VK_NULL_HANDLE) return -1;

#if defined(VK_VERSION_1_4) || defined(VK_EXT_host_image_copy)
    if (img->use_hic) {
        const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
        if (!disp || !disp->copyImageToMemory) return -1;

        VkImageToMemoryCopy region{};
        region.sType             = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY;
        region.pHostPointer      = host_data;
        region.memoryRowLength   = 0;
        region.memoryImageHeight = 0;
        region.imageSubresource  = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.imageOffset       = { 0, 0, 0 };
        region.imageExtent       = { img->width, img->height, 1 };

        VkCopyImageToMemoryInfo info{};
        info.sType          = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO;
        info.flags          = 0;
        info.srcImage       = img->image;
        info.srcImageLayout = img->layout;
        info.regionCount    = 1;
        info.pRegions       = &region;

        if (disp->copyImageToMemory(g_xfer.dev, &info) != VK_SUCCESS) {
            return -1;
        }
        g_xfer.host_image_copy_ops++;
        return 0;
    }
#endif

    wait_timeline_locked(g_xfer.timeline_value);
    size_t slot_idx = 0;
    if (acquire_slot_locked(nbytes, &slot_idx) != 0) return -1;
    TransferSlot& slot = g_xfer.slots[slot_idx];

    if (vkResetCommandBuffer(g_xfer.sync_img_cmd, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(g_xfer.sync_img_cmd, &bi) != VK_SUCCESS) return -1;

    VkImageLayout cur_layout = img->layout;
    record_image_barrier_transfer(
        g_xfer.sync_img_cmd, img->image,
        cur_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        false, true
    );

    VkBufferImageCopy region{};
    region.bufferOffset      = 0;
    region.bufferRowLength   = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource  = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
    region.imageOffset       = { 0, 0, 0 };
    region.imageExtent       = { img->width, img->height, 1 };
    vkCmdCopyImageToBuffer(
        g_xfer.sync_img_cmd,
        img->image,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        slot.staging.buffer,
        1, &region
    );

    record_image_barrier_transfer(
        g_xfer.sync_img_cmd, img->image,
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
        true, false
    );

    if (vkEndCommandBuffer(g_xfer.sync_img_cmd) != VK_SUCCESS) return -1;
    if (vkn_ctx_submit_transfer_sync2(
            g_xfer.sync_img_cmd,
            VK_NULL_HANDLE, 0, 0,
            VK_NULL_HANDLE, 0, 0,
            g_xfer.fallback_fence,
            g_xfer.use_sync2
        ) != 0) {
        return -1;
    }
    VkResult wrc = vkWaitForFences(g_xfer.dev, 1, &g_xfer.fallback_fence, VK_TRUE, UINT64_MAX);
    VkResult rrc = vkResetFences(g_xfer.dev, 1, &g_xfer.fallback_fence);
    if (wrc != VK_SUCCESS || rrc != VK_SUCCESS) return -1;
    const_cast<VknImage2D*>(img)->layout = VK_IMAGE_LAYOUT_GENERAL;
    std::memcpy(host_data, slot.staging.mapped, nbytes);
    return 0;
}

int vkn_image2d_copy_from_buffer(VknImage2D* img, const VknBuffer* buf, size_t offset) {
    if (!img || !buf) return -1;
    size_t expected = static_cast<size_t>(img->width) * static_cast<size_t>(img->height) * img->bpp;
    size_t buf_sz = vkn_buf_size(buf);
    if (offset > buf_sz || expected > (buf_sz - offset)) return -1;

    ggml_backend_t backend = vkn_internal_get_backend();
    if (!backend) return -1;
    if (vkn_spv_flush() != 0) return -1;
    ggml_backend_synchronize(backend);

    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (!ensure_transfer_locked() || img->image == VK_NULL_HANDLE) return -1;
    VkBuffer src_vk = get_vk_buf(buf);
    if (src_vk == VK_NULL_HANDLE) return -1;
    return copy_image2d_buffer_sync_locked(img, src_vk, offset, true);
}

int vkn_image2d_copy_to_buffer(const VknImage2D* img, VknBuffer* buf, size_t offset) {
    if (!img || !buf) return -1;
    size_t expected = static_cast<size_t>(img->width) * static_cast<size_t>(img->height) * img->bpp;
    size_t buf_sz = vkn_buf_size(buf);
    if (offset > buf_sz || expected > (buf_sz - offset)) return -1;

    ggml_backend_t backend = vkn_internal_get_backend();
    if (!backend) return -1;
    if (vkn_spv_flush() != 0) return -1;
    ggml_backend_synchronize(backend);

    std::lock_guard<std::mutex> lock(g_transfer_mutex);
    if (!ensure_transfer_locked() || img->image == VK_NULL_HANDLE) return -1;
    VkBuffer dst_vk = get_vk_buf(buf);
    if (dst_vk == VK_NULL_HANDLE) return -1;
    return copy_image2d_buffer_sync_locked(const_cast<VknImage2D*>(img), dst_vk, offset, false);
}

} // extern "C"

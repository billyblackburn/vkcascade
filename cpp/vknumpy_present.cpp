#include "vknumpy_present.h"
#include "vknumpy_context.h"

#include <vulkan/vulkan.h>

#include <cstring>
#include <string>
#include <vector>

namespace {

struct PresentState {
    VkSurfaceKHR      surface      = VK_NULL_HANDLE;
    VkSwapchainKHR    swapchain    = VK_NULL_HANDLE;
    VkFormat          format       = VK_FORMAT_UNDEFINED;
    VkExtent2D        extent{};
    uint32_t          queue_family = UINT32_MAX;
    VkQueue           queue        = VK_NULL_HANDLE;
    VkCommandPool     pool         = VK_NULL_HANDLE;
    VkCommandBuffer   cmd          = VK_NULL_HANDLE;
    VkSemaphore       acquired     = VK_NULL_HANDLE;
    VkSemaphore       rendered     = VK_NULL_HANDLE;
    VkFence           fence        = VK_NULL_HANDLE;
    std::vector<VkImage> images;

    PFN_vkCreateSwapchainKHR        CreateSwapchainKHR        = nullptr;
    PFN_vkDestroySwapchainKHR       DestroySwapchainKHR       = nullptr;
    PFN_vkGetSwapchainImagesKHR     GetSwapchainImagesKHR     = nullptr;
    PFN_vkAcquireNextImageKHR       AcquireNextImageKHR       = nullptr;
    PFN_vkQueuePresentKHR           QueuePresentKHR           = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR        GetCaps    = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR             GetFormats = nullptr;
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR        GetModes   = nullptr;
};

PresentState g;
std::string  g_error;

int fail(const std::string& msg) {
    g_error = msg;
    return -1;
}

template <typename T>
T iproc(const char* name) {
    return reinterpret_cast<T>(vkGetInstanceProcAddr(vkn_ctx_instance(), name));
}

template <typename T>
T dproc(const char* name) {
    return reinterpret_cast<T>(vkGetDeviceProcAddr(vkn_ctx_device(), name));
}

bool create_swapchain(uint32_t width, uint32_t height, VkSwapchainKHR old) {
    VkPhysicalDevice phys = vkn_ctx_physical_device();
    VkDevice         dev  = vkn_ctx_device();

    VkSurfaceCapabilitiesKHR caps{};
    VkResult r = g.GetCaps(phys, g.surface, &caps);
    if (r != VK_SUCCESS) return false;

    uint32_t nfmt = 0;
    g.GetFormats(phys, g.surface, &nfmt, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(nfmt);
    g.GetFormats(phys, g.surface, &nfmt, fmts.data());
    if (nfmt == 0) return false;

    // The console writes 0xAABBGGRR, i.e. bytes R,G,B,A in memory.
    VkSurfaceFormatKHR chosen = fmts[0];
    bool found = false;
    for (const auto& f : fmts) {
        if (f.format == VK_FORMAT_R8G8B8A8_UNORM) { chosen = f; found = true; break; }
    }
    if (!found) {
        for (const auto& f : fmts) {
            if (f.format == VK_FORMAT_R8G8B8A8_SRGB) { chosen = f; found = true; break; }
        }
    }
    if (!found) return false;  // caller may fall back; format() reports what would work

    VkExtent2D extent = caps.currentExtent;
    if (extent.width == UINT32_MAX) {
        extent.width  = width  < caps.minImageExtent.width  ? caps.minImageExtent.width  : width;
        extent.height = height < caps.minImageExtent.height ? caps.minImageExtent.height : height;
        if (extent.width  > caps.maxImageExtent.width)  extent.width  = caps.maxImageExtent.width;
        if (extent.height > caps.maxImageExtent.height) extent.height = caps.maxImageExtent.height;
    }

    uint32_t count = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && count > caps.maxImageCount) count = caps.maxImageCount;

    VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & alpha)) {
        if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR) {
            alpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
        } else if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR) {
            alpha = VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;
        } else {
            alpha = VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR;
        }
    }

    VkSwapchainCreateInfoKHR ci{};
    ci.sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    ci.surface          = g.surface;
    ci.minImageCount    = count;
    ci.imageFormat      = chosen.format;
    ci.imageColorSpace  = chosen.colorSpace;
    ci.imageExtent      = extent;
    ci.imageArrayLayers = 1;
    ci.imageUsage       = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform     = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    ci.compositeAlpha   = alpha;
    ci.presentMode      = VK_PRESENT_MODE_FIFO_KHR;
    ci.clipped          = VK_TRUE;
    ci.oldSwapchain     = old;
    r = g.CreateSwapchainKHR(dev, &ci, nullptr, &g.swapchain);
    if (r != VK_SUCCESS) return false;

    if (!g.GetSwapchainImagesKHR) { g_error = "vkGetSwapchainImagesKHR missing"; return false; }
    uint32_t nimg = 0;
    VkResult gr = g.GetSwapchainImagesKHR(dev, g.swapchain, &nimg, nullptr);
    g.images.resize(nimg);
    gr = g.GetSwapchainImagesKHR(dev, g.swapchain, &nimg, g.images.data());

    g.format = chosen.format;
    g.extent = extent;
    return true;
}

}  // namespace

extern "C" {

uint64_t vkn_present_instance() {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vkn_ctx_instance()));
}

uint32_t vkn_present_format() { return static_cast<uint32_t>(g.format); }
const char* vkn_present_error() { return g_error.c_str(); }

int vkn_present_init(uint64_t surface, uint32_t width, uint32_t height) {
    if (g.swapchain != VK_NULL_HANDLE) return 0;
    if (surface == 0) return fail("null surface");

    g.surface = reinterpret_cast<VkSurfaceKHR>(static_cast<uintptr_t>(surface));
    VkInstance       inst = vkn_ctx_instance();
    VkDevice         dev  = vkn_ctx_device();
    VkPhysicalDevice phys = vkn_ctx_physical_device();

    g.CreateSwapchainKHR    = iproc<PFN_vkCreateSwapchainKHR>("vkCreateSwapchainKHR");
    g.DestroySwapchainKHR   = dproc<PFN_vkDestroySwapchainKHR>("vkDestroySwapchainKHR");
    g.GetSwapchainImagesKHR = dproc<PFN_vkGetSwapchainImagesKHR>("vkGetSwapchainImagesKHR");
    g.AcquireNextImageKHR   = dproc<PFN_vkAcquireNextImageKHR>("vkAcquireNextImageKHR");
    g.QueuePresentKHR       = dproc<PFN_vkQueuePresentKHR>("vkQueuePresentKHR");
    g.GetCaps    = iproc<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>("vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    g.GetFormats = iproc<PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>("vkGetPhysicalDeviceSurfaceFormatsKHR");
    g.GetModes   = iproc<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>("vkGetPhysicalDeviceSurfacePresentModesKHR");
    if (!g.CreateSwapchainKHR || !g.AcquireNextImageKHR || !g.QueuePresentKHR || !g.GetCaps) {
        return fail("swapchain entry points unavailable");
    }

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qps(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, qps.data());
    for (uint32_t i = 0; i < qn; ++i) {
        VkBool32 support = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(phys, i, g.surface, &support);
        if (support == VK_TRUE && g.queue_family == UINT32_MAX) g.queue_family = i;
    }
    if (g.queue_family == UINT32_MAX) return fail("no present-capable queue family");

    auto pfn_get_queue2 = reinterpret_cast<PFN_vkGetDeviceQueue2>(
        vkGetDeviceProcAddr(dev, "vkGetDeviceQueue2"));
    if (!pfn_get_queue2) return fail("vkGetDeviceQueue2 unavailable");
    VkDeviceQueueInfo2 qi{};
    qi.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
    qi.queueFamilyIndex = g.queue_family;
    qi.queueIndex       = 0;
    pfn_get_queue2(dev, &qi, &g.queue);
    if (!g.queue) {
        qi.flags = VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR;
        pfn_get_queue2(dev, &qi, &g.queue);
    }
    if (!g.queue) return fail("no present queue");

    if (!create_swapchain(width, height, VK_NULL_HANDLE)) return fail("swapchain creation failed (no RGBA8 surface format?)");

    VkCommandPoolCreateInfo pci{};
    pci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = g.queue_family;
    VkResult pr = vkCreateCommandPool(dev, &pci, nullptr, &g.pool);
    if (pr != VK_SUCCESS) return fail("command pool");

    VkCommandBufferAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool        = g.pool;
    ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkResult ar = vkAllocateCommandBuffers(dev, &ai, &g.cmd);
    if (ar != VK_SUCCESS) return fail("command buffer");

    VkSemaphoreCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkResult sr1 = vkCreateSemaphore(dev, &si, nullptr, &g.acquired);
    VkResult sr2 = vkCreateSemaphore(dev, &si, nullptr, &g.rendered);
    if (sr1 != VK_SUCCESS || sr2 != VK_SUCCESS) return fail("semaphore");

    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkResult fr = vkCreateFence(dev, &fi, nullptr, &g.fence);
    if (fr != VK_SUCCESS) return fail("fence");
    vkn_ctx_device_wait_idle();
    return 0;
}

int vkn_present_recreate(uint32_t width, uint32_t height) {
    if (g.swapchain == VK_NULL_HANDLE) return fail("presenter not initialised");
    VkSwapchainKHR old = g.swapchain;
    g.swapchain = VK_NULL_HANDLE;
    vkn_ctx_device_wait_idle();
    if (!create_swapchain(width, height, old)) {
        g.swapchain = old;
        return fail("swapchain recreation failed");
    }
    if (g.DestroySwapchainKHR) g.DestroySwapchainKHR(vkn_ctx_device(), old, nullptr);
    return 0;
}

int vkn_present_frame(uint64_t vkbuffer) {
    if (g.swapchain == VK_NULL_HANDLE) return fail("presenter not initialised");
    VkBuffer src = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(vkbuffer));
    VkDevice dev = vkn_ctx_device();
    uint32_t index = 0;
    VkResult r = g.AcquireNextImageKHR(dev, g.swapchain, UINT64_MAX, g.acquired,
                                       VK_NULL_HANDLE, &index);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) return 1;
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return fail("acquire failed");
    vkResetFences(dev, 1, &g.fence);
    vkResetCommandBuffer(g.cmd, 0);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult br = vkBeginCommandBuffer(g.cmd, &bi);

    VkImageMemoryBarrier b{};
    b.sType               = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask       = 0;
    b.dstAccessMask       = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.oldLayout           = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout           = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image               = g.images[index];
    b.subresourceRange    = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(g.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b);

    VkBufferImageCopy copy{};
    copy.bufferOffset      = 0;
    copy.bufferRowLength   = 0;
    copy.bufferImageHeight = 0;
    copy.imageSubresource  = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageOffset       = {0, 0, 0};
    copy.imageExtent       = {g.extent.width, g.extent.height, 1};
    vkCmdCopyBufferToImage(g.cmd, src, g.images[index],
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

    VkImageMemoryBarrier b2 = b;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b2.dstAccessMask = 0;
    b2.oldLayout     = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b2.newLayout     = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier(g.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &b2);
    VkResult er = vkEndCommandBuffer(g.cmd);

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo submit{};
    submit.sType                = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.waitSemaphoreCount   = 1;
    submit.pWaitSemaphores      = &g.acquired;
    submit.pWaitDstStageMask    = &wait_stage;
    submit.commandBufferCount   = 1;
    submit.pCommandBuffers      = &g.cmd;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores    = &g.rendered;
    VkResult qr = vkQueueSubmit(g.queue, 1, &submit, g.fence);
    if (qr != VK_SUCCESS) return fail("submit");

    VkPresentInfoKHR pi{};
    pi.sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores    = &g.rendered;
    pi.swapchainCount     = 1;
    pi.pSwapchains        = &g.swapchain;
    pi.pImageIndices      = &index;
    r = g.QueuePresentKHR(g.queue, &pi);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) return 1;
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return fail("present failed");
    if (r == VK_SUBOPTIMAL_KHR) return 1;

    vkWaitForFences(dev, 1, &g.fence, VK_TRUE, UINT64_MAX);
    return 0;
}

void vkn_present_shutdown() {
    VkDevice dev = vkn_ctx_device();
    if (dev == VK_NULL_HANDLE) return;
    vkn_ctx_device_wait_idle();
    if (g.fence)    vkDestroyFence(dev, g.fence, nullptr);
    if (g.acquired) vkDestroySemaphore(dev, g.acquired, nullptr);
    if (g.rendered) vkDestroySemaphore(dev, g.rendered, nullptr);
    if (g.pool)     vkDestroyCommandPool(dev, g.pool, nullptr);
    if (g.swapchain && g.DestroySwapchainKHR) g.DestroySwapchainKHR(dev, g.swapchain, nullptr);
    g = PresentState{};
}
}  // extern "C"

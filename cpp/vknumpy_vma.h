#ifndef VKNUMPY_VMA_H
#define VKNUMPY_VMA_H

#include "ggml-backend.h"

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>

struct VknVmaStagingBuf {
    VkBuffer buffer     = VK_NULL_HANDLE;
    void*    allocation = nullptr;
    void*    mapped     = nullptr;
    size_t   size       = 0;
};

bool vkn_vma_init(ggml_backend_t backend);
void vkn_vma_shutdown();
bool vkn_vma_is_active();
VkBuffer vkn_vma_handle_buffer(void* context);
VkBuffer vkn_vma_lookup_buffer(ggml_backend_buffer_t buf);
void*    vkn_vma_lookup_host_ptr(ggml_backend_buffer_t buf);
ggml_backend_buffer_t vkn_vma_alloc_buffer(size_t alloc_size, std::string& err_out, bool host_only = false);
bool vkn_vma_alloc_staging(size_t nbytes, VknVmaStagingBuf* out);
void vkn_vma_free_staging(VknVmaStagingBuf* buf);
bool vkn_vma_create_image2d(
    uint32_t          width,
    uint32_t          height,
    VkFormat          format,
    VkImageUsageFlags usage,
    VkImage*          out_image,
    void**            out_allocation
);
void vkn_vma_destroy_image2d(VkImage image, void* allocation);
void vkn_caps_reset();
void vkn_direct_shutdown();
void vkn_transfer_shutdown();
void vkn_internal_transfer_wait_all_unlocked();
uint64_t vkn_internal_ggml_epoch();
bool vkn_internal_transfer_consume_upload_wait(VkSemaphore* out_sem, uint64_t* out_val);
void vkn_internal_transfer_runtime_stats(
    int32_t*  out_dedicated_q,
    int32_t*  out_hic_active,
    uint64_t* out_async_submits,
    uint64_t* out_hic_ops
);

#endif /* VKNUMPY_VMA_H */

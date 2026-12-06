#ifndef VKNUMPY_CONTEXT_H
#define VKNUMPY_CONTEXT_H

#include "vknumpy_ggml.h"
#include "ggml-backend.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <mutex>
#include <string>

struct VknMemoryProfile {
    bool     uma                         = false;
    bool     rebar                       = false;
    bool     buffer_device_address       = false;
    bool     prefer_host_memory          = false;
    bool     disable_host_visible_vidmem = false;
    bool     allow_sysmem_fallback       = false;
    bool     has_memory_budget           = false;
    uint64_t max_buffer_size             = 0;
};

struct VknEnabledExtensions {
    bool vk_13                            = false;
    bool vk_14                            = false;
    bool khr_16bit_storage                = false;
    bool khr_shader_float16_int8          = false;
    bool khr_maintenance4                 = false;
    bool khr_maintenance5                 = false;
    bool khr_maintenance6                 = false;
    bool khr_push_descriptor              = false;
    bool khr_synchronization2             = false;
    bool ext_subgroup_size_control        = false;
    bool compute_full_subgroups           = false;
    bool khr_timeline_semaphore           = false;
    bool khr_shader_integer_dot_product   = false;
    bool khr_shader_subgroup_rotate       = false;
    bool khr_shader_subgroup_rotate_clustered = false;
    bool khr_shader_float_controls2       = false;
    bool khr_shader_expect_assume         = false;
    bool ext_host_image_copy              = false;
    bool ext_pipeline_robustness          = false;
    bool robust_buffer_access             = false;
    bool khr_global_priority              = false;

    bool khr_cooperative_matrix           = false;
    bool nv_cooperative_matrix2           = false;
    bool ext_cooperative_matrix_maint1    = false;
    bool nv_coopmat_decode_vector         = false;
    bool khr_shader_bfloat16              = false;
    bool ext_shader_float8                = false;
    bool ext_shader_ocp_microscaling      = false;
    bool ext_shader_64bit_indexing        = false;
    bool khr_workgroup_memory_explicit    = false;
    bool valve_mixed_float_dot_product    = false;
    bool khr_shader_clock                 = false;
    bool khr_pipeline_executable_props    = false;
    bool khr_internally_sync_queues       = false;
    bool ext_memory_budget                = false;
    bool ext_memory_priority              = false;
    bool ext_external_memory_host         = false;
    bool khr_external_semaphore_fd        = false;
    bool ext_device_fault                 = false;

    bool ext_shader_atomic_float          = false;
    bool ext_shader_atomic_float2         = false;
    bool ext_cooperative_vector           = false;
    bool khr_shader_maximal_reconvergence = false;
    bool khr_shader_quad_control          = false;
    bool khr_compute_shader_derivatives   = false;
    bool khr_external_memory              = false;
    bool ext_descriptor_heap              = false;
    bool ext_shader_object                = false;
    bool ext_device_generated_commands    = false;

    bool shader_float64                   = false;
    bool shader_int64                     = false;
    bool shader_float16                   = false;
    bool shader_int8                      = false;
    bool storage_buffer_8bit_access       = false;
    bool shader_buffer_int64_atomics      = false;
    bool shader_shared_int64_atomics      = false;

    bool atomic_float32_add               = false;
    bool atomic_shared_float32_add        = false;
    bool atomic_float64_add               = false;
    bool atomic_float16_add               = false;
    bool atomic_float32_minmax            = false;
    bool atomic_shared_float32_minmax     = false;
    bool atomic_float64_minmax            = false;

    bool shader_subgroup_clock            = false;
    bool shader_device_clock              = false;
    bool compute_derivative_group_quads   = false;
    bool compute_derivative_group_linear  = false;
};

struct VknDeviceDispatch {
    PFN_vkGetDeviceQueue2            getDeviceQueue2            = nullptr;
    PFN_vkDeviceWaitIdle             deviceWaitIdle             = nullptr;
    PFN_vkQueueSubmit                queueSubmit                = nullptr;
    PFN_vkWaitSemaphores             waitSemaphores             = nullptr;
    PFN_vkGetSemaphoreCounterValue   getSemaphoreCounterValue   = nullptr;
    PFN_vkSignalSemaphore            signalSemaphore            = nullptr;
#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
    PFN_vkQueueSubmit2               queueSubmit2               = nullptr;
    PFN_vkCmdPipelineBarrier2        cmdPipelineBarrier2        = nullptr;
#endif
#if defined(VK_VERSION_1_4) || defined(VK_KHR_push_descriptor)
    PFN_vkCmdPushDescriptorSet       cmdPushDescriptorSet       = nullptr;
#endif
#if defined(VK_VERSION_1_4) || defined(VK_KHR_maintenance6)
    PFN_vkCmdPushDescriptorSet2      cmdPushDescriptorSet2      = nullptr;
#endif
#if defined(VK_VERSION_1_4)
    PFN_vkCopyMemoryToImage          copyMemoryToImage          = nullptr;
    PFN_vkCopyImageToMemory          copyImageToMemory          = nullptr;
    PFN_vkTransitionImageLayout      transitionImageLayout      = nullptr;
#elif defined(VK_EXT_host_image_copy)
    PFN_vkCopyMemoryToImageEXT       copyMemoryToImage          = nullptr;
    PFN_vkCopyImageToMemoryEXT       copyImageToMemory          = nullptr;
    PFN_vkTransitionImageLayoutEXT   transitionImageLayout      = nullptr;
#endif
    PFN_vkGetBufferDeviceAddress     getBufferDeviceAddress     = nullptr;
};

/* Instance lifecycle & instance-only enumeration */
int  vkn_ctx_ensure_instance(std::string& err_out);
void vkn_ctx_destroy_instance(void);
int  vkn_ctx_device_count(std::string& err_out);
int  vkn_ctx_list_devices(
    VknDeviceSummary* out_list,
    int max_count,
    int active_idx,
    bool active_initialized,
    std::string& err_out
);

/* Logical device lifecycle & ggml-vulkan injection */
int  vkn_ctx_init_device(uint32_t dev_idx, ggml_backend_t* out_ggml_backend, std::string& err_out);
void vkn_ctx_destroy_device(void);

/* Active handles & metadata */
VkInstance                   vkn_ctx_instance(void);
VkPhysicalDevice             vkn_ctx_physical_device(void);
VkDevice                     vkn_ctx_device(void);
uint32_t                     vkn_ctx_instance_api_version(void);
uint32_t                     vkn_ctx_effective_api_version(void);
uint32_t                     vkn_ctx_active_device_index(void);
uint64_t                     vkn_ctx_device_generation(void);
uint32_t                     vkn_ctx_compute_queue_family(void);
VkQueue                      vkn_ctx_compute_queue(void);
uint32_t                     vkn_ctx_transfer_queue_family(void);
VkQueue                      vkn_ctx_transfer_queue(void);
bool                         vkn_ctx_has_dedicated_transfer_queue(void);
int32_t                      vkn_ctx_compute_queue_global_priority(void);
int32_t                      vkn_ctx_supported_global_priorities_mask(void);
bool                         vkn_ctx_global_priority_applied(void);
std::mutex*                  vkn_ctx_compute_submit_mutex(void);
const VknMemoryProfile*      vkn_ctx_memory_profile(void);
const VknEnabledExtensions*  vkn_ctx_enabled_extensions(void);
const VknDeviceDispatch*     vkn_ctx_device_dispatch(void);
int                          vkn_ctx_coopmat_enabled(void);
int                          vkn_ctx_dp4a_enabled(void);
const char*                  vkn_ctx_device_name(uint32_t dev_idx);
void                         vkn_ctx_query_device_memory(uint32_t dev_idx, size_t* out_free, size_t* out_total);

/* Queue submission, wait, & deterministic downstream teardown hooks */
int  vkn_ctx_submit_compute(VkCommandBuffer cmd_buf, VkFence fence);
int  vkn_ctx_submit_compute_sync2(
    VkCommandBuffer cmd_buf,
    VkSemaphore     wait_sem,
    uint64_t        wait_value,
    uint64_t        wait_stage_mask,
    VkSemaphore     signal_sem,
    uint64_t        signal_value,
    uint64_t        signal_stage_mask,
    VkFence         fence,
    bool            allow_sync2
);
int  vkn_ctx_submit_transfer_sync2(
    VkCommandBuffer cmd_buf,
    VkSemaphore     wait_sem,
    uint64_t        wait_value,
    uint64_t        wait_stage_mask,
    VkSemaphore     signal_sem,
    uint64_t        signal_value,
    uint64_t        signal_stage_mask,
    VkFence         fence,
    bool            allow_sync2
);
void vkn_ctx_device_wait_idle(void);
int  vkn_ctx_register_shutdown_hook(void (*fn)(void));
void vkn_ctx_run_shutdown_hooks(void);

#endif /* VKNUMPY_CONTEXT_H */

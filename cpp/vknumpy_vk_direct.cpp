#include "vknumpy_context.h"
#include "vknumpy_ggml.h"
#include "vknumpy_vma.h"

#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <vulkan/vulkan.h>

#include "vkn_spv_bincount_i32.h"
#include "vkn_spv_bincount_wf32.h"
#include "vkn_spv_bincount_wf32_atomic.h"
#include "vkn_spv_histogram2d_f32.h"
#include "vkn_spv_histogram1d_f32.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define VKN_GETPID() _getpid()
#else
#include <unistd.h>
#define VKN_GETPID() static_cast<int>(getpid())
#endif

#if defined(VK_VERSION_1_4)
#define VKN_DSL_PUSH_DESC_BIT VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT
#define VKN_STYPE_PUSH_DESC_INFO VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO
#else
#ifdef VK_KHR_push_descriptor
#define VKN_DSL_PUSH_DESC_BIT VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR
#endif
#ifdef VK_KHR_maintenance6
#define VKN_STYPE_PUSH_DESC_INFO VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR
#endif
#endif

#if defined(VK_VERSION_1_3)
#define VKN_STYPE_REQ_SG_SIZE VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
#define VKN_STAGE_FULL_SUBGROUPS VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
using VknReqSubgroupSizeInfo = VkPipelineShaderStageRequiredSubgroupSizeCreateInfo;
#elif defined(VK_EXT_subgroup_size_control)
#define VKN_STYPE_REQ_SG_SIZE VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT
#define VKN_STAGE_FULL_SUBGROUPS VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT
using VknReqSubgroupSizeInfo = VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT;
#endif

#if defined(VK_VERSION_1_4)
#define VKN_STYPE_PIPELINE_ROBUSTNESS VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO
using VknPipelineRobustnessCI = VkPipelineRobustnessCreateInfo;
#define VKN_PR_BUF_DEFAULT  VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT
#define VKN_PR_BUF_DISABLED VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED
#define VKN_PR_BUF_ROBUST   VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS
#define VKN_PR_IMG_DEFAULT  VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DEVICE_DEFAULT
#elif defined(VK_EXT_pipeline_robustness)
#define VKN_STYPE_PIPELINE_ROBUSTNESS VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT
using VknPipelineRobustnessCI = VkPipelineRobustnessCreateInfoEXT;
#define VKN_PR_BUF_DEFAULT  VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT
#define VKN_PR_BUF_DISABLED VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT
#define VKN_PR_BUF_ROBUST   VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT
#define VKN_PR_IMG_DEFAULT  VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DEVICE_DEFAULT_EXT
#endif

ggml_backend_t vkn_internal_get_backend();
ggml_backend_buffer_t vkn_internal_get_buffer(const VknBuffer* buf);

extern "C" {
void  vkn_internal_free_buffer_now(VknBuffer* buf);
void  vkn_internal_free_buffer_unlocked(VknBuffer* buf);
void* ggml_backend_vk_get_raw_buffer(ggml_backend_buffer_t buffer);
}

namespace {

struct DirectPipeline {
    VkShaderModule        shader_module = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout   = VK_NULL_HANDLE;
    VkPipelineLayout      pipe_layout   = VK_NULL_HANDLE;
    VkPipeline            pipeline      = VK_NULL_HANDLE;
    VkDescriptorSet       desc_set      = VK_NULL_HANDLE;
    bool                  use_push_desc = false;
    // Accumulator kernels (bincount, histogram) need the output cleared first.
    // A kernel that writes every element does not, and skipping the fill saves a
    // full write pass over the output.
    bool                  zero_output   = true;
};

struct DynPipeline {
    VkShaderModule        shader_module = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout   = VK_NULL_HANDLE;
    VkPipelineLayout      pipe_layout   = VK_NULL_HANDLE;
    VkPipeline            pipeline      = VK_NULL_HANDLE;
    uint32_t              num_bufs      = 0;
    uint32_t              push_bytes    = 0;
    bool                  use_push_desc = false;
    uint32_t              applied_req_sg = 0;
    bool                  applied_full_sg = false;
    int32_t               applied_robustness = VKN_ROBUSTNESS_DEFAULT;
    /* Hash of (SPIR-V, buffer count, push size) so stats can find this pipeline
     * without reconstructing the full dispatch key. */
    uint64_t              lookup_hash = 0;
};

struct DirectState {
    bool             initialized    = false;
    bool             ok             = false;
    ggml_backend_t   cached_backend = nullptr;
    VkDevice         dev            = VK_NULL_HANDLE;
    uint32_t         queue_family   = UINT32_MAX;
    VkCommandPool    cmd_pool       = VK_NULL_HANDLE;
    VkCommandBuffer  cmd_buf        = VK_NULL_HANDLE;
    VkCommandBuffer  spv_cmd_bufs[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkFence          fence          = VK_NULL_HANDLE;
    VkFence          spv_fences[2]  = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkDescriptorPool desc_pool      = VK_NULL_HANDLE;
    VkDescriptorPool batch_pools[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };

    bool             use_push_desc            = false;
    bool             use_push_desc2           = false;
    uint32_t         max_push_descriptors     = 0;
    bool             use_inline_shader_module = false;
    bool             use_sync2                = false;
    bool             use_timeline_sem         = false;
    bool             use_subgroup_size_control = false;
    bool             use_compute_full_subgroups = false;
    uint32_t         min_subgroup_size        = 0;
    uint32_t         max_subgroup_size        = 0;
    VkPipelineCache  pipeline_cache           = VK_NULL_HANDLE;
    std::string      pipeline_cache_path;
    uint64_t         pipeline_cache_loaded_bytes = 0;
    bool             pipeline_cache_dirty     = false;

    VkSemaphore      spv_timeline             = VK_NULL_HANDLE;
    uint64_t         spv_timeline_value       = 0;
    uint64_t         spv_completed_value      = 0;
    uint64_t         slot_timeline[2]         = { 0, 0 };
    int              cur_slot                 = 0;
    uint64_t         last_synced_ggml_epoch   = UINT64_MAX;

    bool             batch_mode     = true;
    int              batch_pending  = 0;
    int              batch_pool_sets_used[2]  = { 0, 0 };
    uint32_t         batch_pool_descs_used[2] = { 0, 0 };
    std::vector<VknBuffer*> deferred_frees;

    uint64_t         push_descriptor_dispatches = 0;
    uint64_t         pool_descriptor_dispatches = 0;
    uint64_t         inline_pipelines_created   = 0;
    uint64_t         module_pipelines_created   = 0;
    uint64_t         sync2_submits              = 0;
    uint64_t         legacy_submits             = 0;
    uint64_t         indirect_dispatches        = 0;
    uint64_t         specialized_pipelines_created      = 0;
    uint64_t         subgroup_size_controlled_pipelines = 0;
    uint64_t         ggml_syncs_skipped         = 0;

    bool             use_subgroup_rotate          = false;
    bool             use_subgroup_rotate_clustered = false;
    bool             use_float_controls2          = false;
    bool             use_expect_assume            = false;
    bool             use_pipeline_robustness      = false;
    bool             has_robust_buffer_access     = false;
    bool             use_global_priority          = false;
    int32_t          default_robustness_mode      = VKN_ROBUSTNESS_DEFAULT;
    uint64_t         robust_bounds_pipelines_created   = 0;
    uint64_t         robust_disabled_pipelines_created = 0;

    bool             use_fp64                     = false;
    bool             use_int64                    = false;
    bool             use_fp16                     = false;
    bool             use_int8                     = false;
    bool             use_storage_8bit             = false;
    bool             use_int64_atomics            = false;
    bool             use_shared_int64_atomics     = false;
    bool             use_atomic_float32_add       = false;
    bool             use_atomic_shared_f32_add    = false;
    bool             use_atomic_float64_add       = false;
    bool             use_atomic_float16_add       = false;
    bool             use_atomic_float32_minmax    = false;
    bool             use_atomic_shared_f32_minmax = false;
    bool             use_atomic_float64_minmax    = false;
    bool             use_shader_subgroup_clock    = false;
    bool             use_shader_device_clock      = false;
    bool             use_maximal_reconvergence    = false;
    bool             use_quad_control             = false;
    bool             use_compute_derivs_quads     = false;
    bool             use_compute_derivs_linear    = false;

    DirectPipeline p_bincount_i32;
    DirectPipeline p_bincount_wf32;
    DirectPipeline p_bincount_wf32_atomic;
    DirectPipeline p_hist2d_f32;
    DirectPipeline p_hist1d_f32;

    std::unordered_map<uint64_t, DynPipeline> dyn_cache;
};

std::mutex g_direct_mutex;
DirectState g_state;

const char* vkn_getenv(const char* primary) {
    if (const char* v = std::getenv(primary); v && v[0]) return v;
    return nullptr;
}

bool env_truthy(const char* name) {
    const char* v = vkn_getenv(name);
    if (!v || !v[0]) return false;
    return std::strcmp(v, "1") == 0 ||
           std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 ||
           std::strcmp(v, "yes") == 0;
}

int32_t parse_robustness_mode(const char* raw) {
    if (!raw || !raw[0]) return VKN_ROBUSTNESS_DEFAULT;
    std::string s(raw);
    for (char& ch : s) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    if (s == "off" || s == "disabled" || s == "1") return VKN_ROBUSTNESS_OFF;
    if (s == "bounds" || s == "debug" || s == "robust" || s == "2") return VKN_ROBUSTNESS_BOUNDS;
    return VKN_ROBUSTNESS_DEFAULT;
}

std::string resolve_pipeline_cache_path(const VkPhysicalDeviceProperties& props) {
    std::filesystem::path dir_path;
    if (const char* env_dir = std::getenv("VKNUMPY_PIPELINE_CACHE_DIR")) {
        if (!env_dir[0]) {
            return "";
        }
        dir_path = env_dir;
    } else {
#ifdef _WIN32
        if (const char* local = std::getenv("LOCALAPPDATA"); local && local[0]) {
            dir_path = std::filesystem::path(local) / "vknumpy" / "pipeline_cache";
        } else if (const char* up = std::getenv("USERPROFILE"); up && up[0]) {
            dir_path = std::filesystem::path(up) / ".cache" / "vknumpy" / "pipeline_cache";
        }
#else
        if (const char* home = std::getenv("HOME"); home && home[0]) {
            dir_path = std::filesystem::path(home) / ".cache" / "vknumpy" / "pipeline_cache";
        }
#endif
    }
    if (dir_path.empty()) {
        return "";
    }

    std::ostringstream oss;
    oss << "vkn_pc_"
        << std::hex << std::setfill('0')
        << std::setw(4) << props.vendorID << "_"
        << std::setw(4) << props.deviceID << "_"
        << std::setw(8) << props.driverVersion << "_";
    for (size_t i = 0; i < VK_UUID_SIZE; ++i) {
        oss << std::setw(2) << static_cast<unsigned int>(props.pipelineCacheUUID[i]);
    }
    oss << ".bin";
    return (dir_path / oss.str()).string();
}

void destroy_direct_pipeline(VkDevice dev, DirectPipeline& p) {
    if (dev != VK_NULL_HANDLE) {
        if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(dev, p.pipeline, nullptr);
        if (p.pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, p.pipe_layout, nullptr);
        if (p.desc_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, p.desc_layout, nullptr);
        if (p.shader_module != VK_NULL_HANDLE) vkDestroyShaderModule(dev, p.shader_module, nullptr);
    }
    p = DirectPipeline{};
}

void destroy_dyn_pipeline(VkDevice dev, DynPipeline& p) {
    if (dev != VK_NULL_HANDLE) {
        if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(dev, p.pipeline, nullptr);
        if (p.pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, p.pipe_layout, nullptr);
        if (p.desc_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, p.desc_layout, nullptr);
        if (p.shader_module != VK_NULL_HANDLE) vkDestroyShaderModule(dev, p.shader_module, nullptr);
    }
    p = DynPipeline{};
}

bool ensure_desc_pool_locked() {
    if (g_state.desc_pool != VK_NULL_HANDLE) {
        return true;
    }
    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 64;

    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = 16;
    dp_ci.poolSizeCount = 1;
    dp_ci.pPoolSizes = &pool_size;
    return vkCreateDescriptorPool(g_state.dev, &dp_ci, nullptr, &g_state.desc_pool) == VK_SUCCESS;
}

bool ensure_batch_pool_locked(int slot) {
    if (g_state.batch_pools[slot] != VK_NULL_HANDLE) {
        return true;
    }
    VkDescriptorPoolSize bpool_size{};
    bpool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bpool_size.descriptorCount = 4096;

    VkDescriptorPoolCreateInfo bdp_ci{};
    bdp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    bdp_ci.maxSets = 512;
    bdp_ci.poolSizeCount = 1;
    bdp_ci.pPoolSizes = &bpool_size;
    return vkCreateDescriptorPool(g_state.dev, &bdp_ci, nullptr, &g_state.batch_pools[slot]) == VK_SUCCESS;
}

int save_pipeline_cache_locked() {
    if (g_state.dev == VK_NULL_HANDLE ||
        g_state.pipeline_cache == VK_NULL_HANDLE ||
        g_state.pipeline_cache_path.empty()) {
        return 0;
    }
    std::error_code ec;
    if (!g_state.pipeline_cache_dirty && std::filesystem::exists(g_state.pipeline_cache_path, ec)) {
        return 0;
    }

    size_t sz = 0;
    if (vkGetPipelineCacheData(g_state.dev, g_state.pipeline_cache, &sz, nullptr) != VK_SUCCESS || sz == 0) {
        return -1;
    }
    std::vector<uint8_t> bytes(sz);
    if (vkGetPipelineCacheData(g_state.dev, g_state.pipeline_cache, &sz, bytes.data()) != VK_SUCCESS || sz == 0) {
        return -1;
    }

    std::filesystem::path target(g_state.pipeline_cache_path);
    std::filesystem::create_directories(target.parent_path(), ec);
    if (ec) {
        return -1;
    }
    std::filesystem::path tmp = target;
    tmp += ".tmp." + std::to_string(VKN_GETPID());

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return -1;
        }
        ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(sz));
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp, ec);
            return -1;
        }
    }

    std::filesystem::rename(tmp, target, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return -1;
    }
    g_state.pipeline_cache_dirty = false;
    return 0;
}

bool create_pipeline(
    DirectState& st,
    const uint32_t* spv_words,
    size_t spv_bytes,
    uint32_t num_buffers,
    uint32_t push_constant_bytes,
    DirectPipeline& out
) {
    out = DirectPipeline{};
    out.use_push_desc = (st.use_push_desc && num_buffers <= st.max_push_descriptors);

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = spv_bytes;
    sm_ci.pCode = spv_words;

    const bool use_inline = st.use_inline_shader_module;
    if (!use_inline) {
        if (vkCreateShaderModule(st.dev, &sm_ci, nullptr, &out.shader_module) != VK_SUCCESS) {
            destroy_direct_pipeline(st.dev, out);
            return false;
        }
    }

    std::vector<VkDescriptorSetLayoutBinding> bindings(num_buffers);
    for (uint32_t i = 0; i < num_buffers; ++i) {
        bindings[i] = {};
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
#ifdef VKN_DSL_PUSH_DESC_BIT
    if (out.use_push_desc) {
        dsl_ci.flags = VKN_DSL_PUSH_DESC_BIT;
    }
#endif
    dsl_ci.bindingCount = num_buffers;
    dsl_ci.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(st.dev, &dsl_ci, nullptr, &out.desc_layout) != VK_SUCCESS) {
        destroy_direct_pipeline(st.dev, out);
        return false;
    }

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0;
    pc_range.size = push_constant_bytes;

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &out.desc_layout;
    pl_ci.pushConstantRangeCount = (push_constant_bytes > 0) ? 1 : 0;
    pl_ci.pPushConstantRanges = (push_constant_bytes > 0) ? &pc_range : nullptr;
    if (vkCreatePipelineLayout(st.dev, &pl_ci, nullptr, &out.pipe_layout) != VK_SUCCESS) {
        destroy_direct_pipeline(st.dev, out);
        return false;
    }

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.pName = "main";
    if (use_inline) {
        cp_ci.stage.module = VK_NULL_HANDLE;
        cp_ci.stage.pNext = &sm_ci;
    } else {
        cp_ci.stage.module = out.shader_module;
        cp_ci.stage.pNext = nullptr;
    }
    cp_ci.layout = out.pipe_layout;
    if (vkCreateComputePipelines(st.dev, st.pipeline_cache, 1, &cp_ci, nullptr, &out.pipeline) != VK_SUCCESS) {
        destroy_direct_pipeline(st.dev, out);
        return false;
    }

    if (!out.use_push_desc) {
        if (!ensure_desc_pool_locked()) {
            destroy_direct_pipeline(st.dev, out);
            return false;
        }
        VkDescriptorSetAllocateInfo dsa_ci{};
        dsa_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsa_ci.descriptorPool = st.desc_pool;
        dsa_ci.descriptorSetCount = 1;
        dsa_ci.pSetLayouts = &out.desc_layout;
        if (vkAllocateDescriptorSets(st.dev, &dsa_ci, &out.desc_set) != VK_SUCCESS) {
            destroy_direct_pipeline(st.dev, out);
            return false;
        }
    }

    st.pipeline_cache_dirty = true;
    if (use_inline) {
        st.inline_pipelines_created++;
    } else {
        st.module_pipelines_created++;
    }
    return true;
}

bool ensure_direct_locked(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_vk(backend)) {
        return false;
    }
    if (g_state.initialized) {
        return g_state.ok;
    }
    g_state.initialized = true;

    g_state.cached_backend = backend;
    g_state.dev = vkn_ctx_device();
    g_state.queue_family = vkn_ctx_compute_queue_family();
    VkInstance inst = vkn_ctx_instance();
    VkPhysicalDevice phys = vkn_ctx_physical_device();
    if (g_state.dev == VK_NULL_HANDLE || g_state.queue_family == UINT32_MAX ||
        inst == VK_NULL_HANDLE || phys == VK_NULL_HANDLE) {
        g_state.ok = false;
        return false;
    }

    const VknEnabledExtensions* en = vkn_ctx_enabled_extensions();
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    VkBaseOutStructure* p_tail = reinterpret_cast<VkBaseOutStructure*>(&props2);
    auto append_prop = [&](auto* node) {
        auto* b = reinterpret_cast<VkBaseOutStructure*>(node);
        b->pNext = nullptr;
        p_tail->pNext = b;
        p_tail = b;
    };
#if defined(VK_VERSION_1_4)
    VkPhysicalDeviceVulkan14Properties vk14_props{};
    vk14_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES;
#endif
#ifdef VK_KHR_push_descriptor
    VkPhysicalDevicePushDescriptorPropertiesKHR pd_props{};
    pd_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR;
#endif
    VkPhysicalDeviceVulkan13Properties vk13_props{};
    vk13_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    VkPhysicalDeviceSubgroupSizeControlPropertiesEXT sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES_EXT;

    bool used_vk14_props = false;
#if defined(VK_VERSION_1_4)
    if (en && en->vk_14) {
        append_prop(&vk14_props);
        used_vk14_props = true;
    }
#endif
#ifdef VK_KHR_push_descriptor
    if (!used_vk14_props && en && en->khr_push_descriptor) {
        append_prop(&pd_props);
    }
#endif
    const bool use_vk13_props = (en && en->vk_13);
    if (use_vk13_props) {
        append_prop(&vk13_props);
    } else if (en && en->ext_subgroup_size_control) {
        append_prop(&sg_props);
    }

    auto pfn_gp2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2"));
    if (pfn_gp2) {
        pfn_gp2(phys, &props2);
    } else {
        vkGetPhysicalDeviceProperties2(phys, &props2);
    }

    uint32_t max_push_desc = 0;
#if defined(VK_VERSION_1_4)
    if (used_vk14_props) {
        max_push_desc = vk14_props.maxPushDescriptors;
    }
#endif
#ifdef VK_KHR_push_descriptor
    if (!used_vk14_props && en && en->khr_push_descriptor) {
        max_push_desc = pd_props.maxPushDescriptors;
    }
#endif

    uint32_t min_sg = 0;
    uint32_t max_sg = 0;
    VkShaderStageFlags sg_stages = 0;
    if (use_vk13_props) {
        min_sg = vk13_props.minSubgroupSize;
        max_sg = vk13_props.maxSubgroupSize;
        sg_stages = vk13_props.requiredSubgroupSizeStages;
    } else if (en && en->ext_subgroup_size_control) {
        min_sg = sg_props.minSubgroupSize;
        max_sg = sg_props.maxSubgroupSize;
        sg_stages = sg_props.requiredSubgroupSizeStages;
    }
    g_state.min_subgroup_size = min_sg;
    g_state.max_subgroup_size = max_sg;

    g_state.max_push_descriptors = max_push_desc;
#ifdef VKN_DSL_PUSH_DESC_BIT
    g_state.use_push_desc = (en && en->khr_push_descriptor && disp &&
                             disp->cmdPushDescriptorSet != nullptr &&
                             max_push_desc > 0 &&
                             !env_truthy("VKOPS_DISABLE_PUSH_DESCRIPTORS"));
#else
    g_state.use_push_desc = false;
#endif

#if defined(VK_VERSION_1_4) || defined(VK_KHR_maintenance6)
    g_state.use_push_desc2 = (g_state.use_push_desc && en && en->khr_maintenance6 &&
                              disp && disp->cmdPushDescriptorSet2 != nullptr);
#else
    g_state.use_push_desc2 = false;
#endif

#if defined(VK_VERSION_1_4) || defined(VK_KHR_maintenance5)
    g_state.use_inline_shader_module = (en && en->khr_maintenance5 &&
                                        !env_truthy("VKOPS_DISABLE_INLINE_SHADER_MODULES"));
#else
    g_state.use_inline_shader_module = false;
#endif

    g_state.use_sync2 = (en && en->khr_synchronization2 && disp &&
                         disp->cmdPipelineBarrier2 != nullptr &&
                         disp->queueSubmit2 != nullptr &&
                         !env_truthy("VKOPS_DISABLE_SYNC2"));
    g_state.use_timeline_sem = (en && en->khr_timeline_semaphore && disp &&
                                disp->waitSemaphores != nullptr &&
                                disp->getSemaphoreCounterValue != nullptr &&
                                !env_truthy("VKOPS_DISABLE_TIMELINE_SEMAPHORE"));
#if defined(VKN_STYPE_REQ_SG_SIZE)
    g_state.use_subgroup_size_control = (en && en->ext_subgroup_size_control &&
                                         min_sg > 0 && max_sg >= min_sg &&
                                         (sg_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                                         !env_truthy("VKOPS_DISABLE_SUBGROUP_SIZE_CONTROL"));
    g_state.use_compute_full_subgroups = (g_state.use_subgroup_size_control && en && en->compute_full_subgroups);
#else
    g_state.use_subgroup_size_control = false;
    g_state.use_compute_full_subgroups = false;
#endif

    const bool disable_sgr = env_truthy("VKOPS_DISABLE_SUBGROUP_ROTATE");
    g_state.use_subgroup_rotate = (en && en->khr_shader_subgroup_rotate && !disable_sgr);
    g_state.use_subgroup_rotate_clustered =
        (g_state.use_subgroup_rotate && en && en->khr_shader_subgroup_rotate_clustered);
    g_state.use_float_controls2 =
        (en && en->khr_shader_float_controls2 && !env_truthy("VKOPS_DISABLE_FLOAT_CONTROLS2"));
    g_state.use_expect_assume =
        (en && en->khr_shader_expect_assume && !env_truthy("VKOPS_DISABLE_EXPECT_ASSUME"));
#if defined(VKN_STYPE_PIPELINE_ROBUSTNESS)
    g_state.use_pipeline_robustness =
        (en && en->ext_pipeline_robustness && !env_truthy("VKOPS_DISABLE_PIPELINE_ROBUSTNESS"));
#else
    g_state.use_pipeline_robustness = false;
#endif
    g_state.has_robust_buffer_access = (en && en->robust_buffer_access);
    g_state.use_global_priority = (en && en->khr_global_priority);
    g_state.default_robustness_mode =
        g_state.use_pipeline_robustness ? parse_robustness_mode(vkn_getenv("VKOPS_PIPELINE_ROBUSTNESS"))
                                        : VKN_ROBUSTNESS_DEFAULT;

    const bool disable_af = env_truthy("VKOPS_DISABLE_ATOMIC_FLOAT");
    const bool disable_cd = env_truthy("VKOPS_DISABLE_COMPUTE_DERIVATIVES");
    const bool disable_mr = env_truthy("VKOPS_DISABLE_MAXIMAL_RECONVERGENCE");
    const bool disable_qc = disable_mr || env_truthy("VKOPS_DISABLE_QUAD_CONTROL");
    const bool disable_ck = env_truthy("VKOPS_DISABLE_SHADER_CLOCK") ||
                            (std::getenv("GGML_VK_DISABLE_SHADER_CLOCK") != nullptr);

    g_state.use_fp64                  = (en && en->shader_float64);
    g_state.use_int64                 = (en && en->shader_int64);
    g_state.use_fp16                  = (en && en->shader_float16);
    g_state.use_int8                  = (en && en->shader_int8);
    g_state.use_storage_8bit          = (en && en->storage_buffer_8bit_access);
    g_state.use_int64_atomics         = (en && en->shader_int64 && en->shader_buffer_int64_atomics);
    g_state.use_shared_int64_atomics  = (en && en->shader_int64 && en->shader_shared_int64_atomics);
    g_state.use_atomic_float32_add    = (en && en->atomic_float32_add && !disable_af);
    g_state.use_atomic_shared_f32_add = (en && en->atomic_shared_float32_add && !disable_af);
    g_state.use_atomic_float64_add    = (en && en->atomic_float64_add && !disable_af);
    g_state.use_atomic_float16_add    = (en && en->atomic_float16_add && !disable_af);
    g_state.use_atomic_float32_minmax = (en && en->atomic_float32_minmax && !disable_af);
    g_state.use_atomic_shared_f32_minmax = (en && en->atomic_shared_float32_minmax && !disable_af);
    g_state.use_atomic_float64_minmax = (en && en->atomic_float64_minmax && !disable_af);
    g_state.use_shader_subgroup_clock = (en && en->shader_subgroup_clock && !disable_ck);
    g_state.use_shader_device_clock   = (en && en->shader_device_clock && !disable_ck);
    g_state.use_maximal_reconvergence = (en && en->khr_shader_maximal_reconvergence && !disable_mr);
    g_state.use_quad_control          = (en && en->khr_shader_quad_control && !disable_qc);
    g_state.use_compute_derivs_quads  = (en && en->compute_derivative_group_quads && !disable_cd);
    g_state.use_compute_derivs_linear = (en && en->compute_derivative_group_linear && !disable_cd);

    // Create persistent VkPipelineCache (loading prior GPU/driver-matched cache if present)
    g_state.pipeline_cache_path = resolve_pipeline_cache_path(props2.properties);
    g_state.pipeline_cache_loaded_bytes = 0;
    std::vector<uint8_t> init_cache;
    if (!g_state.pipeline_cache_path.empty()) {
        std::error_code ec;
        auto sz = std::filesystem::file_size(g_state.pipeline_cache_path, ec);
        if (!ec && sz > 0 && sz <= (64ULL * 1024ULL * 1024ULL)) {
            std::ifstream ifs(g_state.pipeline_cache_path, std::ios::binary);
            if (ifs.is_open()) {
                init_cache.resize(static_cast<size_t>(sz));
                if (!ifs.read(reinterpret_cast<char*>(init_cache.data()), static_cast<std::streamsize>(sz))) {
                    init_cache.clear();
                }
            }
        }
    }

    VkPipelineCacheCreateInfo pc_ci{};
    pc_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    pc_ci.initialDataSize = init_cache.size();
    pc_ci.pInitialData = init_cache.empty() ? nullptr : init_cache.data();
    if (vkCreatePipelineCache(g_state.dev, &pc_ci, nullptr, &g_state.pipeline_cache) != VK_SUCCESS) {
        if (!init_cache.empty()) {
            pc_ci.initialDataSize = 0;
            pc_ci.pInitialData = nullptr;
            init_cache.clear();
            if (vkCreatePipelineCache(g_state.dev, &pc_ci, nullptr, &g_state.pipeline_cache) != VK_SUCCESS) {
                g_state.pipeline_cache = VK_NULL_HANDLE;
            }
        } else {
            g_state.pipeline_cache = VK_NULL_HANDLE;
        }
    } else if (!init_cache.empty()) {
        g_state.pipeline_cache_loaded_bytes = init_cache.size();
    }

    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = g_state.queue_family;
    if (vkCreateCommandPool(g_state.dev, &cp_ci, nullptr, &g_state.cmd_pool) != VK_SUCCESS) {
        g_state.ok = false;
        return false;
    }

    VkCommandBuffer cbs[3] = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = g_state.cmd_pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 3;
    if (vkAllocateCommandBuffers(g_state.dev, &cb_ai, cbs) != VK_SUCCESS) {
        g_state.ok = false;
        return false;
    }
    g_state.cmd_buf = cbs[0];
    g_state.spv_cmd_bufs[0] = cbs[1];
    g_state.spv_cmd_bufs[1] = cbs[2];

    VkFenceCreateInfo f_ci{};
    f_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(g_state.dev, &f_ci, nullptr, &g_state.fence) != VK_SUCCESS) {
        g_state.ok = false;
        return false;
    }
    if (vkCreateFence(g_state.dev, &f_ci, nullptr, &g_state.spv_fences[0]) != VK_SUCCESS ||
        vkCreateFence(g_state.dev, &f_ci, nullptr, &g_state.spv_fences[1]) != VK_SUCCESS) {
        g_state.ok = false;
        return false;
    }

    if (g_state.use_timeline_sem) {
        VkSemaphoreTypeCreateInfo st_ci{};
        st_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        st_ci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        st_ci.initialValue = 0;

        VkSemaphoreCreateInfo s_ci{};
        s_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        s_ci.pNext = &st_ci;
        if (vkCreateSemaphore(g_state.dev, &s_ci, nullptr, &g_state.spv_timeline) != VK_SUCCESS) {
            g_state.spv_timeline = VK_NULL_HANDLE;
            g_state.use_timeline_sem = false;
        }
    }

    bool ok1 = create_pipeline(
        g_state,
        vkn_spv_bincount_i32, sizeof(vkn_spv_bincount_i32),
        2, 4 * sizeof(uint32_t),
        g_state.p_bincount_i32
    );
    bool ok2 = create_pipeline(
        g_state,
        vkn_spv_bincount_wf32, sizeof(vkn_spv_bincount_wf32),
        3, 5 * sizeof(uint32_t),
        g_state.p_bincount_wf32
    );
    if (g_state.use_atomic_float32_add) {
        if (!create_pipeline(
                g_state,
                vkn_spv_bincount_wf32_atomic, sizeof(vkn_spv_bincount_wf32_atomic),
                3, 5 * sizeof(uint32_t),
                g_state.p_bincount_wf32_atomic
            )) {
            destroy_direct_pipeline(g_state.dev, g_state.p_bincount_wf32_atomic);
        }
    }
    bool ok3 = create_pipeline(
        g_state,
        vkn_spv_histogram2d_f32, sizeof(vkn_spv_histogram2d_f32),
        3, 12 * sizeof(uint32_t),
        g_state.p_hist2d_f32
    );
    bool ok4 = create_pipeline(
        g_state,
        vkn_spv_histogram1d_f32, sizeof(vkn_spv_histogram1d_f32),
        4, 14 * sizeof(uint32_t),
        g_state.p_hist1d_f32
    );

    g_state.ok = ok1 && ok2 && ok3 && ok4;
    return g_state.ok;
}

void push_compute_descriptors(
    VkCommandBuffer cmd_buf,
    VkPipelineLayout pipe_layout,
    const VkWriteDescriptorSet* writes,
    uint32_t num_bufs
) {
    if (num_bufs == 0) {
        return;
    }
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
    if (!disp) {
        return;
    }
#if defined(VK_VERSION_1_4) || defined(VK_KHR_maintenance6)
    if (g_state.use_push_desc2 && disp->cmdPushDescriptorSet2) {
        VkPushDescriptorSetInfo pds_info{};
        pds_info.sType = VKN_STYPE_PUSH_DESC_INFO;
        pds_info.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pds_info.layout = pipe_layout;
        pds_info.set = 0;
        pds_info.descriptorWriteCount = num_bufs;
        pds_info.pDescriptorWrites = writes;
        disp->cmdPushDescriptorSet2(cmd_buf, &pds_info);
        return;
    }
#endif
#if defined(VK_VERSION_1_4) || defined(VK_KHR_push_descriptor)
    if (disp->cmdPushDescriptorSet) {
        disp->cmdPushDescriptorSet(
            cmd_buf,
            VK_PIPELINE_BIND_POINT_COMPUTE,
            pipe_layout,
            0,
            num_bufs,
            writes
        );
    }
#endif
}

VkBuffer get_vk_buffer(const VknBuffer* buf) {
    ggml_backend_buffer_t gbuf = vkn_internal_get_buffer(buf);
    if (!gbuf) return VK_NULL_HANDLE;
    return static_cast<VkBuffer>(ggml_backend_vk_get_raw_buffer(gbuf));
}

void record_memory_barrier(
    VkCommandBuffer      cmd,
    uint64_t             src_stage2,
    uint64_t             src_access2,
    uint64_t             dst_stage2,
    uint64_t             dst_access2,
    VkPipelineStageFlags src_stage1,
    VkAccessFlags        src_access1,
    VkPipelineStageFlags dst_stage1,
    VkAccessFlags        dst_access1
) {
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
    if (g_state.use_sync2 && disp && disp->cmdPipelineBarrier2) {
        VkMemoryBarrier2 mb2{};
        mb2.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb2.srcStageMask  = static_cast<VkPipelineStageFlags2>(src_stage2);
        mb2.srcAccessMask = static_cast<VkAccessFlags2>(src_access2);
        mb2.dstStageMask  = static_cast<VkPipelineStageFlags2>(dst_stage2);
        mb2.dstAccessMask = static_cast<VkAccessFlags2>(dst_access2);

        VkDependencyInfo dep{};
        dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers    = &mb2;
        disp->cmdPipelineBarrier2(cmd, &dep);
        return;
    }
#else
    (void)src_stage2;
    (void)src_access2;
    (void)dst_stage2;
    (void)dst_access2;
#endif
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_access1;
    mb.dstAccessMask = dst_access1;
    vkCmdPipelineBarrier(
        cmd,
        src_stage1,
        dst_stage1,
        0,
        1, &mb,
        0, nullptr,
        0, nullptr
    );
}

static uint64_t query_spv_timeline_locked() {
    if (!g_state.use_timeline_sem || g_state.spv_timeline == VK_NULL_HANDLE) {
        return g_state.spv_completed_value;
    }
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
    if (!disp || !disp->getSemaphoreCounterValue) {
        return g_state.spv_completed_value;
    }
    uint64_t val = g_state.spv_completed_value;
    if (disp->getSemaphoreCounterValue(g_state.dev, g_state.spv_timeline, &val) == VK_SUCCESS) {
        if (val > g_state.spv_completed_value) {
            g_state.spv_completed_value = val;
        }
    }
    return g_state.spv_completed_value;
}

static int wait_spv_timeline_locked(uint64_t target) {
    if (target == 0 || target <= g_state.spv_completed_value) {
        return 0;
    }
    if (!g_state.use_timeline_sem || g_state.spv_timeline == VK_NULL_HANDLE) {
        return 0;
    }
    uint64_t cur = query_spv_timeline_locked();
    if (cur >= target) {
        return 0;
    }
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
    if (!disp || !disp->waitSemaphores) {
        return -1;
    }
    VkSemaphoreWaitInfo wi{};
    wi.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    wi.semaphoreCount = 1;
    wi.pSemaphores    = &g_state.spv_timeline;
    wi.pValues        = &target;
    VkResult rc = disp->waitSemaphores(g_state.dev, &wi, UINT64_MAX);
    if (rc != VK_SUCCESS) {
        return -1;
    }
    if (target > g_state.spv_completed_value) {
        g_state.spv_completed_value = target;
    }
    return 0;
}

static void reset_slot_pool_locked(int slot) {
    if (g_state.batch_pools[slot] != VK_NULL_HANDLE && g_state.batch_pool_sets_used[slot] > 0) {
        vkResetDescriptorPool(g_state.dev, g_state.batch_pools[slot], 0);
    }
    g_state.batch_pool_sets_used[slot] = 0;
    g_state.batch_pool_descs_used[slot] = 0;
    g_state.slot_timeline[slot] = 0;
}

static int submit_spv_slot_locked(uint64_t* out_ticket) {
    if (g_state.batch_pending <= 0) {
        if (out_ticket) *out_ticket = g_state.spv_timeline_value;
        return 0;
    }
    const int slot = g_state.cur_slot;
    if (vkEndCommandBuffer(g_state.spv_cmd_bufs[slot]) != VK_SUCCESS) {
        g_state.batch_pending = 0;
        reset_slot_pool_locked(slot);
        return -1;
    }

    VkSemaphore wait_sem = VK_NULL_HANDLE;
    uint64_t wait_val = 0;
    uint64_t wait_stage = 0;
    if (vkn_internal_transfer_consume_upload_wait(&wait_sem, &wait_val)) {
#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
        wait_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
#endif
    }

    uint64_t ticket = ++g_state.spv_timeline_value;
    if (g_state.use_timeline_sem && g_state.spv_timeline != VK_NULL_HANDLE) {
#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
        uint64_t sig_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
#else
        uint64_t sig_stage = 0;
#endif
        if (vkn_ctx_submit_compute_sync2(
                g_state.spv_cmd_bufs[slot],
                wait_sem, wait_val, wait_stage,
                g_state.spv_timeline, ticket, sig_stage,
                VK_NULL_HANDLE,
                g_state.use_sync2
            ) != 0) {
            g_state.batch_pending = 0;
            return -1;
        }
        if (g_state.use_sync2) g_state.sync2_submits++;
        else g_state.legacy_submits++;

        g_state.slot_timeline[slot] = ticket;
        g_state.cur_slot ^= 1;
        g_state.batch_pending = 0;
        if (out_ticket) *out_ticket = ticket;
        return 0;
    }

    if (vkn_ctx_submit_compute_sync2(
            g_state.spv_cmd_bufs[slot],
            wait_sem, wait_val, wait_stage,
            VK_NULL_HANDLE, 0, 0,
            g_state.spv_fences[slot],
            g_state.use_sync2
        ) != 0) {
        g_state.batch_pending = 0;
        return -1;
    }
    if (g_state.use_sync2) g_state.sync2_submits++;
    else g_state.legacy_submits++;

    VkResult wrc = vkWaitForFences(g_state.dev, 1, &g_state.spv_fences[slot], VK_TRUE, UINT64_MAX);
    VkResult rrc = vkResetFences(g_state.dev, 1, &g_state.spv_fences[slot]);
    reset_slot_pool_locked(slot);
    g_state.spv_completed_value = ticket;
    g_state.batch_pending = 0;
    if (out_ticket) *out_ticket = ticket;
    return (wrc == VK_SUCCESS && rrc == VK_SUCCESS) ? 0 : -1;
}

static int flush_spv_locked() {
    if (g_state.batch_pending > 0) {
        if (submit_spv_slot_locked(nullptr) != 0) {
            return -1;
        }
    }
    if (g_state.spv_timeline_value > g_state.spv_completed_value) {
        if (wait_spv_timeline_locked(g_state.spv_timeline_value) != 0) {
            return -1;
        }
    }
    reset_slot_pool_locked(0);
    reset_slot_pool_locked(1);
    return 0;
}

int dispatch_direct(
    ggml_backend_t backend,
    const DirectPipeline& pipe,
    const std::vector<VkBuffer>& buffers,
    VkBuffer out_buf,
    size_t out_off,
    size_t out_bytes,
    const void* pc_data,
    uint32_t pc_bytes,
    int64_t n
) {
    if (flush_spv_locked() != 0) return -1;
    vkn_internal_transfer_wait_all_unlocked();
    uint64_t ep = vkn_internal_ggml_epoch();
    if (ep != g_state.last_synced_ggml_epoch) {
        ggml_backend_synchronize(backend);
        g_state.last_synced_ggml_epoch = ep;
    } else {
        g_state.ggml_syncs_skipped++;
    }

    std::vector<VkDescriptorBufferInfo> dbis(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    if (!pipe.use_push_desc || n > 0) {
        for (uint32_t i = 0; i < buffers.size(); ++i) {
            dbis[i] = { buffers[i], 0, VK_WHOLE_SIZE };
            writes[i] = {};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = pipe.use_push_desc ? VK_NULL_HANDLE : pipe.desc_set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &dbis[i];
        }
        if (!pipe.use_push_desc && !writes.empty()) {
            vkUpdateDescriptorSets(g_state.dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }
    }

    VkCommandBuffer cmd = g_state.cmd_buf;
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return -1;

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -1;

    // Zero output buffer directly on GPU (zero host memset / upload), unless the
    // kernel is going to write every element anyway.
    if (pipe.zero_output) {
        vkCmdFillBuffer(cmd, out_buf, out_off, out_bytes, 0);
    }

#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
    record_memory_barrier(
        cmd,
        pipe.zero_output
            ? (VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT)
            : VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    );
#else
    record_memory_barrier(
        cmd,
        0, 0, 0, 0,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
    );
#endif

    if (n > 0) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        if (pipe.use_push_desc) {
            push_compute_descriptors(cmd, pipe.pipe_layout, writes.data(), static_cast<uint32_t>(writes.size()));
            g_state.push_descriptor_dispatches++;
        } else {
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe_layout, 0, 1, &pipe.desc_set, 0, nullptr);
            g_state.pool_descriptor_dispatches++;
        }
        vkCmdPushConstants(cmd, pipe.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc_data);

        uint32_t groups_x = static_cast<uint32_t>(std::min<int64_t>((n + 255) / 256, 32768));
        vkCmdDispatch(cmd, groups_x, 1, 1);
    }

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return -1;

    if (vkn_ctx_submit_compute_sync2(
            cmd,
            VK_NULL_HANDLE, 0, 0,
            VK_NULL_HANDLE, 0, 0,
            g_state.fence,
            g_state.use_sync2
        ) != 0) {
        return -1;
    }
    if (g_state.use_sync2) g_state.sync2_submits++;
    else g_state.legacy_submits++;
    VkResult wrc = vkWaitForFences(g_state.dev, 1, &g_state.fence, VK_TRUE, UINT64_MAX);
    VkResult rrc = vkResetFences(g_state.dev, 1, &g_state.fence);
    return (wrc == VK_SUCCESS && rrc == VK_SUCCESS) ? 0 : -1;
}

} // namespace

extern "C" {

int vkn_vk_direct_available(void) {
    ggml_backend_t backend = vkn_internal_get_backend();
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    return ensure_direct_locked(backend) ? 1 : 0;
}

void* vkn_vk_get_device(void) {
    if (!vkn_internal_get_backend()) return nullptr;
    return static_cast<void*>(vkn_ctx_device());
}

uint32_t vkn_vk_get_compute_queue_family(void) {
    if (!vkn_internal_get_backend()) return UINT32_MAX;
    return vkn_ctx_compute_queue_family();
}

void* vkn_vk_get_raw_buffer(const VknBuffer* buf) {
    ggml_backend_buffer_t gbuf = vkn_internal_get_buffer(buf);
    return gbuf ? ggml_backend_vk_get_raw_buffer(gbuf) : nullptr;
}

int vkn_vk_submit_compute(void* cmd_buf, void* fence) {
    if (!vkn_internal_get_backend()) return -1;
    return vkn_ctx_submit_compute(static_cast<VkCommandBuffer>(cmd_buf), static_cast<VkFence>(fence));
}

void vkn_vk_synchronize(void) {
    vkn_spv_flush();
    vkn_internal_transfer_wait_all_unlocked();
    ggml_backend_t backend = vkn_internal_get_backend();
    if (backend) {
        ggml_backend_synchronize(backend);
    }
}

uint64_t vkn_vk_device_generation(void) {
    return vkn_ctx_device_generation();
}

int vkn_vk_register_shutdown_hook(void (*fn)(void)) {
    return vkn_ctx_register_shutdown_hook(fn);
}

int vkn_vk_bincount_i32(
    const VknBuffer* x_i32, size_t x_off,
    int64_t n,
    VknBuffer* out_i32, size_t out_off,
    int64_t out_len
) {
    if (!x_i32 || !out_i32 || n < 0 || out_len <= 0 || (x_off % 4 != 0) || (out_off % 4 != 0)) {
        return -1;
    }
    ggml_backend_t backend = vkn_internal_get_backend();
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    if (!ensure_direct_locked(backend)) return -1;

    VkBuffer xb = get_vk_buffer(x_i32);
    VkBuffer ob = get_vk_buffer(out_i32);
    if (xb == VK_NULL_HANDLE || ob == VK_NULL_HANDLE) return -1;

    struct {
        uint32_t n;
        uint32_t out_len;
        uint32_t x_base;
        uint32_t out_base;
    } pc = {
        static_cast<uint32_t>(n),
        static_cast<uint32_t>(out_len),
        static_cast<uint32_t>(x_off / 4),
        static_cast<uint32_t>(out_off / 4),
    };

    return dispatch_direct(
        backend, g_state.p_bincount_i32,
        { xb, ob }, ob, out_off, static_cast<size_t>(out_len) * 4,
        &pc, sizeof(pc), n
    );
}

int vkn_vk_bincount_weighted_f32(
    const VknBuffer* x_i32, size_t x_off,
    const VknBuffer* w_f32, size_t w_off,
    int64_t n,
    VknBuffer* out_f32, size_t out_off,
    int64_t out_len
) {
    if (!x_i32 || !w_f32 || !out_f32 || n < 0 || out_len <= 0 ||
        (x_off % 4 != 0) || (w_off % 4 != 0) || (out_off % 4 != 0)) {
        return -1;
    }
    ggml_backend_t backend = vkn_internal_get_backend();
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    if (!ensure_direct_locked(backend)) return -1;

    VkBuffer xb = get_vk_buffer(x_i32);
    VkBuffer wb = get_vk_buffer(w_f32);
    VkBuffer ob = get_vk_buffer(out_f32);
    if (xb == VK_NULL_HANDLE || wb == VK_NULL_HANDLE || ob == VK_NULL_HANDLE) return -1;

    struct {
        uint32_t n;
        uint32_t out_len;
        uint32_t x_base;
        uint32_t w_base;
        uint32_t out_base;
    } pc = {
        static_cast<uint32_t>(n),
        static_cast<uint32_t>(out_len),
        static_cast<uint32_t>(x_off / 4),
        static_cast<uint32_t>(w_off / 4),
        static_cast<uint32_t>(out_off / 4),
    };

    DirectPipeline& wf32_pipe =
        (g_state.use_atomic_float32_add && g_state.p_bincount_wf32_atomic.pipeline != VK_NULL_HANDLE)
            ? g_state.p_bincount_wf32_atomic
            : g_state.p_bincount_wf32;

    return dispatch_direct(
        backend, wf32_pipe,
        { xb, wb, ob }, ob, out_off, static_cast<size_t>(out_len) * 4,
        &pc, sizeof(pc), n
    );
}

int vkn_vk_histogram2d_f32(
    const VknBuffer* x_f32, size_t x_off,
    const VknBuffer* y_f32, size_t y_off,
    int64_t n,
    float xmin, float xmax,
    float ymin, float ymax,
    int width, int height,
    int flip_y,
    VknBuffer* out_i32, size_t out_off
) {
    if (!x_f32 || !y_f32 || !out_i32 || n < 0 || width <= 0 || height <= 0 ||
        !(xmax > xmin) || !(ymax > ymin) ||
        (x_off % 4 != 0) || (y_off % 4 != 0) || (out_off % 4 != 0)) {
        return -1;
    }
    ggml_backend_t backend = vkn_internal_get_backend();
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    if (!ensure_direct_locked(backend)) return -1;

    VkBuffer xb = get_vk_buffer(x_f32);
    VkBuffer yb = get_vk_buffer(y_f32);
    VkBuffer ob = get_vk_buffer(out_i32);
    if (xb == VK_NULL_HANDLE || yb == VK_NULL_HANDLE || ob == VK_NULL_HANDLE) return -1;

    struct {
        uint32_t n;
        uint32_t width;
        uint32_t height;
        uint32_t flip_y;
        uint32_t x_base;
        uint32_t y_base;
        uint32_t out_base;
        float xmin;
        float inv_dx;
        float ymin;
        float ymax;
        float inv_dy;
    } pc = {
        static_cast<uint32_t>(n),
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(height),
        static_cast<uint32_t>(flip_y ? 1u : 0u),
        static_cast<uint32_t>(x_off / 4),
        static_cast<uint32_t>(y_off / 4),
        static_cast<uint32_t>(out_off / 4),
        xmin,
        1.0f / (xmax - xmin),
        ymin,
        ymax,
        1.0f / (ymax - ymin),
    };

    size_t out_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4;
    return dispatch_direct(
        backend, g_state.p_hist2d_f32,
        { xb, yb, ob }, ob, out_off, out_bytes,
        &pc, sizeof(pc), n
    );
}

int vkn_vk_histogram1d_f32(
    const VknBuffer* v_f32, size_t v_off,
    const VknBuffer* x_f32, size_t x_off,
    const VknBuffer* y_f32, size_t y_off,
    int64_t n,
    int bins,
    float vmin, float vmax,
    int has_bbox,
    float xmin, float xmax,
    float ymin, float ymax,
    VknBuffer* out_i32, size_t out_off
) {
    if (!v_f32 || !out_i32 || n < 0 || bins <= 0 || !(vmax > vmin) ||
        (v_off % 4 != 0) || (x_off % 4 != 0) || (y_off % 4 != 0) || (out_off % 4 != 0)) {
        return -1;
    }
    ggml_backend_t backend = vkn_internal_get_backend();
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    if (!ensure_direct_locked(backend)) return -1;

    VkBuffer vb = get_vk_buffer(v_f32);
    VkBuffer xb = (has_bbox && x_f32) ? get_vk_buffer(x_f32) : vb;
    VkBuffer yb = (has_bbox && y_f32) ? get_vk_buffer(y_f32) : vb;
    VkBuffer ob = get_vk_buffer(out_i32);
    if (vb == VK_NULL_HANDLE || xb == VK_NULL_HANDLE || yb == VK_NULL_HANDLE || ob == VK_NULL_HANDLE) {
        return -1;
    }

    struct {
        uint32_t n;
        uint32_t bins;
        uint32_t has_bbox;
        uint32_t v_base;
        uint32_t x_base;
        uint32_t y_base;
        uint32_t out_base;
        float    vmin;
        float    vmax;
        float    inv_dv;
        float    xmin;
        float    xmax;
        float    ymin;
        float    ymax;
    } pc = {
        static_cast<uint32_t>(n),
        static_cast<uint32_t>(bins),
        (has_bbox && x_f32 && y_f32) ? 1u : 0u,
        static_cast<uint32_t>(v_off / 4),
        static_cast<uint32_t>(x_off / 4),
        static_cast<uint32_t>(y_off / 4),
        static_cast<uint32_t>(out_off / 4),
        vmin,
        vmax,
        1.0f / (vmax - vmin),
        xmin, xmax, ymin, ymax,
    };

    return dispatch_direct(
        backend, g_state.p_hist1d_f32,
        { vb, xb, yb, ob }, ob, out_off, static_cast<size_t>(bins) * 4,
        &pc, sizeof(pc), n
    );
}

static uint64_t fnv1a_spv_key(
    const uint32_t*        spv_words,
    size_t                 spv_bytes,
    uint32_t               num_bufs,
    uint32_t               push_bytes,
    const VknSpecMapEntry* spec_entries,
    uint32_t               spec_entry_count,
    const void*            spec_data,
    size_t                 spec_data_bytes,
    uint32_t               apply_req_sg,
    bool                   apply_full_sg,
    int32_t                apply_robustness,
    const char*            entry_name,
    const uint32_t*        binding_numbers
) {
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&](const void* ptr, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    };
    auto mix_u64 = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };

    mix_bytes(spv_words, spv_bytes);
    mix_u64(static_cast<uint64_t>(num_bufs) * 0x9e3779b97f4a7c15ULL);
    mix_u64(static_cast<uint64_t>(push_bytes) * 0xbf58476d1ce4e5b9ULL);
    mix_bytes(entry_name, std::strlen(entry_name));
    for (uint32_t i = 0; i < num_bufs; ++i) {
        mix_u64(static_cast<uint64_t>(binding_numbers ? binding_numbers[i] : i) * 0x94d049bb133111ebULL);
    }
    mix_u64(static_cast<uint64_t>(apply_req_sg) * 0x94d049bb133111ebULL);
    mix_u64((apply_full_sg ? 1ULL : 0ULL) * 0xd6e8feb86659fd93ULL);
    mix_u64(static_cast<uint64_t>(apply_robustness) * 0x9e3779b97f4a7c15ULL);
    mix_u64(static_cast<uint64_t>(spec_entry_count) * 0xa0761d6478bd642fULL);
    for (uint32_t i = 0; i < spec_entry_count; ++i) {
        mix_u64(static_cast<uint64_t>(spec_entries[i].constant_id));
        mix_u64(static_cast<uint64_t>(spec_entries[i].offset));
        mix_u64(static_cast<uint64_t>(spec_entries[i].size));
    }
    if (spec_entry_count > 0 && spec_data && spec_data_bytes > 0) {
        mix_bytes(spec_data, spec_data_bytes);
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

static uint64_t fnv1a_lookup_key(
    const uint32_t* spv_words,
    size_t          spv_bytes,
    uint32_t        num_bufs,
    uint32_t        push_bytes
) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(spv_words);
    for (size_t i = 0; i < spv_bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    h ^= static_cast<uint64_t>(num_bufs) * 0x9e3779b97f4a7c15ULL;
    h *= 1099511628211ULL;
    h ^= static_cast<uint64_t>(push_bytes) * 0xbf58476d1ce4e5b9ULL;
    h *= 1099511628211ULL;
    return h;
}

static bool create_dyn_pipeline(
    DirectState&           st,
    const uint32_t*        spv_words,
    size_t                 spv_bytes,
    uint32_t               num_bufs,
    uint32_t               push_bytes,
    const VknSpecMapEntry* spec_entries,
    uint32_t               spec_entry_count,
    const void*            spec_data,
    size_t                 spec_data_bytes,
    uint32_t               apply_req_sg,
    bool                   apply_full_sg,
    int32_t                apply_robustness,
    const char*            entry_name,
    const uint32_t*        binding_numbers,
    DynPipeline&           out
) {
    out = DynPipeline{};
    out.num_bufs = num_bufs;
    out.push_bytes = push_bytes;
    out.use_push_desc = (num_bufs > 0) && (st.use_push_desc && num_bufs <= st.max_push_descriptors);
    out.applied_req_sg = apply_req_sg;
    out.applied_full_sg = apply_full_sg;
    out.applied_robustness = apply_robustness;
    out.lookup_hash = fnv1a_lookup_key(spv_words, spv_bytes, num_bufs, push_bytes);

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = spv_bytes;
    sm_ci.pCode = spv_words;

    const bool use_inline = st.use_inline_shader_module;
    if (!use_inline) {
        if (vkCreateShaderModule(st.dev, &sm_ci, nullptr, &out.shader_module) != VK_SUCCESS) {
            destroy_dyn_pipeline(st.dev, out);
            return false;
        }
    }

    if (num_bufs > 0) {
        std::vector<VkDescriptorSetLayoutBinding> bindings(num_bufs);
        for (uint32_t i = 0; i < num_bufs; ++i) {
            bindings[i] = {};
            bindings[i].binding = binding_numbers ? binding_numbers[i] : i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
#ifdef VKN_DSL_PUSH_DESC_BIT
        if (out.use_push_desc) {
            dsl_ci.flags = VKN_DSL_PUSH_DESC_BIT;
        }
#endif
        dsl_ci.bindingCount = num_bufs;
        dsl_ci.pBindings = bindings.data();
        if (vkCreateDescriptorSetLayout(st.dev, &dsl_ci, nullptr, &out.desc_layout) != VK_SUCCESS) {
            destroy_dyn_pipeline(st.dev, out);
            return false;
        }
    }

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0;
    pc_range.size = push_bytes;

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = (num_bufs > 0) ? 1u : 0u;
    pl_ci.pSetLayouts = (num_bufs > 0) ? &out.desc_layout : nullptr;
    pl_ci.pushConstantRangeCount = (push_bytes > 0) ? 1u : 0u;
    pl_ci.pPushConstantRanges = (push_bytes > 0) ? &pc_range : nullptr;
    if (vkCreatePipelineLayout(st.dev, &pl_ci, nullptr, &out.pipe_layout) != VK_SUCCESS) {
        destroy_dyn_pipeline(st.dev, out);
        return false;
    }

    std::vector<VkSpecializationMapEntry> vk_spec_entries;
    VkSpecializationInfo spec_info{};
    if (spec_entry_count > 0) {
        vk_spec_entries.resize(spec_entry_count);
        for (uint32_t i = 0; i < spec_entry_count; ++i) {
            vk_spec_entries[i].constantID = spec_entries[i].constant_id;
            vk_spec_entries[i].offset     = spec_entries[i].offset;
            vk_spec_entries[i].size       = spec_entries[i].size;
        }
        spec_info.mapEntryCount = spec_entry_count;
        spec_info.pMapEntries   = vk_spec_entries.data();
        spec_info.dataSize      = spec_data_bytes;
        spec_info.pData         = spec_data;
    }

#if defined(VKN_STYPE_REQ_SG_SIZE)
    VknReqSubgroupSizeInfo sg_ci{};
    if (apply_req_sg > 0) {
        sg_ci.sType                = VKN_STYPE_REQ_SG_SIZE;
        sg_ci.requiredSubgroupSize = apply_req_sg;
    }
#endif

    void* stage_pnext = nullptr;
    auto push_stage_pnext = [&](auto* node) {
        node->pNext = stage_pnext;
        stage_pnext = static_cast<void*>(node);
    };
    if (use_inline) {
        push_stage_pnext(&sm_ci);
    }
#if defined(VKN_STYPE_REQ_SG_SIZE)
    if (apply_req_sg > 0) {
        push_stage_pnext(&sg_ci);
    }
#endif

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.pNext = stage_pnext;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = use_inline ? VK_NULL_HANDLE : out.shader_module;
    cp_ci.stage.pName = entry_name;
    cp_ci.stage.pSpecializationInfo = (spec_entry_count > 0) ? &spec_info : nullptr;
#if defined(VKN_STYPE_REQ_SG_SIZE)
    if (apply_full_sg) {
        cp_ci.stage.flags |= VKN_STAGE_FULL_SUBGROUPS;
    }
#endif
    cp_ci.layout = out.pipe_layout;
#if defined(VKN_STYPE_PIPELINE_ROBUSTNESS)
    VknPipelineRobustnessCI pr_ci{};
    if (st.use_pipeline_robustness && apply_robustness != VKN_ROBUSTNESS_DEFAULT) {
        pr_ci.sType = VKN_STYPE_PIPELINE_ROBUSTNESS;
        if (apply_robustness == VKN_ROBUSTNESS_OFF) {
            pr_ci.storageBuffers = VKN_PR_BUF_DISABLED;
            pr_ci.uniformBuffers = VKN_PR_BUF_DISABLED;
        } else {
            pr_ci.storageBuffers = st.has_robust_buffer_access ? VKN_PR_BUF_ROBUST : VKN_PR_BUF_DEFAULT;
            pr_ci.uniformBuffers = st.has_robust_buffer_access ? VKN_PR_BUF_ROBUST : VKN_PR_BUF_DEFAULT;
        }
        pr_ci.vertexInputs = VKN_PR_BUF_DEFAULT;
        pr_ci.images       = VKN_PR_IMG_DEFAULT;
        cp_ci.pNext        = &pr_ci;
    }
#endif
    if (vkCreateComputePipelines(st.dev, st.pipeline_cache, 1, &cp_ci, nullptr, &out.pipeline) != VK_SUCCESS) {
        destroy_dyn_pipeline(st.dev, out);
        return false;
    }

    st.pipeline_cache_dirty = true;
    if (use_inline) {
        st.inline_pipelines_created++;
    } else {
        st.module_pipelines_created++;
    }
    if (spec_entry_count > 0) {
        st.specialized_pipelines_created++;
    }
    if (apply_req_sg > 0 || apply_full_sg) {
        st.subgroup_size_controlled_pipelines++;
    }
    if (st.use_pipeline_robustness && apply_robustness == VKN_ROBUSTNESS_OFF) {
        st.robust_disabled_pipelines_created++;
    } else if (st.use_pipeline_robustness && apply_robustness == VKN_ROBUSTNESS_BOUNDS) {
        st.robust_bounds_pipelines_created++;
    }
    return true;
}

static void drain_deferred_frees(std::vector<VknBuffer*>& to_free) {
    for (VknBuffer* b : to_free) {
        vkn_internal_free_buffer_now(b);
    }
    to_free.clear();
}

int vkn_internal_defer_free_if_batching(VknBuffer* buf) {
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    if (g_state.batch_pending > 0 ||
        g_state.spv_timeline_value > query_spv_timeline_locked()) {
        g_state.deferred_frees.push_back(buf);
        return 1;
    }
    return 0;
}

int vkn_spv_begin_batch(void) {
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    g_state.batch_mode = true;
    return 0;
}

int vkn_spv_end_batch(void) {
    std::vector<VknBuffer*> to_free;
    int rc = 0;
    {
        std::lock_guard<std::mutex> lock(g_direct_mutex);
        rc = flush_spv_locked();
        to_free.swap(g_state.deferred_frees);
    }
    drain_deferred_frees(to_free);
    return rc;
}

int vkn_spv_flush(void) {
    std::vector<VknBuffer*> to_free;
    int rc = 0;
    {
        std::lock_guard<std::mutex> lock(g_direct_mutex);
        rc = flush_spv_locked();
        to_free.swap(g_state.deferred_frees);
    }
    drain_deferred_frees(to_free);
    return rc;
}

int vkn_spv_submit_async(uint64_t* out_ticket) {
    ggml_backend_t backend = vkn_internal_get_backend();
    std::vector<VknBuffer*> to_free;
    int rc = 0;
    {
        std::lock_guard<std::mutex> lock(g_direct_mutex);
        if (!ensure_direct_locked(backend)) return -1;
        rc = submit_spv_slot_locked(out_ticket);
        if (rc == 0 &&
            g_state.batch_pending == 0 &&
            query_spv_timeline_locked() >= g_state.spv_timeline_value) {
            to_free.swap(g_state.deferred_frees);
        }
    }
    drain_deferred_frees(to_free);
    return rc;
}

int vkn_spv_wait_timeline(uint64_t ticket) {
    std::vector<VknBuffer*> to_free;
    int rc = 0;
    {
        std::lock_guard<std::mutex> lock(g_direct_mutex);
        if (!g_state.initialized) return 0;
        rc = wait_spv_timeline_locked(ticket);
        if (rc == 0 &&
            g_state.batch_pending == 0 &&
            g_state.spv_completed_value >= g_state.spv_timeline_value) {
            reset_slot_pool_locked(0);
            reset_slot_pool_locked(1);
            to_free.swap(g_state.deferred_frees);
        }
    }
    drain_deferred_frees(to_free);
    return rc;
}

uint64_t vkn_spv_completed_timeline(void) {
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    if (!g_state.initialized) return 0;
    return query_spv_timeline_locked();
}

int vkn_internal_flush_spv_gmutex_held(void) {
    std::vector<VknBuffer*> to_free;
    int rc = 0;
    {
        std::lock_guard<std::mutex> lock(g_direct_mutex);
        rc = flush_spv_locked();
        to_free.swap(g_state.deferred_frees);
    }
    for (VknBuffer* b : to_free) {
        vkn_internal_free_buffer_unlocked(b);
    }
    return rc;
}

int vkn_spv_pending(void) {
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    return g_state.batch_pending;
}

int vkn_spv_runtime_info(VknSpvRuntimeInfo* out) {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    ggml_backend_t backend = vkn_internal_get_backend();
    int32_t dedicated_q = 0;
    int32_t hic_active = 0;
    uint64_t async_submits = 0;
    uint64_t hic_ops = 0;
    vkn_internal_transfer_runtime_stats(&dedicated_q, &hic_active, &async_submits, &hic_ops);

    std::lock_guard<std::mutex> lock(g_direct_mutex);
    if (!ensure_direct_locked(backend)) return -1;

    out->push_descriptor_active      = g_state.use_push_desc ? 1 : 0;
    out->push_descriptor2_active     = g_state.use_push_desc2 ? 1 : 0;
    out->max_push_descriptors        = g_state.max_push_descriptors;
    out->inline_shader_module_active = g_state.use_inline_shader_module ? 1 : 0;
    out->pipeline_cache_active       = (g_state.pipeline_cache != VK_NULL_HANDLE) ? 1 : 0;
    out->pipeline_cache_loaded_bytes = g_state.pipeline_cache_loaded_bytes;
    out->push_descriptor_dispatches  = g_state.push_descriptor_dispatches;
    out->pool_descriptor_dispatches  = g_state.pool_descriptor_dispatches;
    out->inline_pipelines_created    = g_state.inline_pipelines_created;
    out->module_pipelines_created    = g_state.module_pipelines_created;
    if (!g_state.pipeline_cache_path.empty()) {
        std::strncpy(out->pipeline_cache_path, g_state.pipeline_cache_path.c_str(), sizeof(out->pipeline_cache_path) - 1);
        out->pipeline_cache_path[sizeof(out->pipeline_cache_path) - 1] = '\0';
    }
    out->sync2_active                      = g_state.use_sync2 ? 1 : 0;
    out->timeline_semaphore_active         = g_state.use_timeline_sem ? 1 : 0;
    out->subgroup_size_control_active      = g_state.use_subgroup_size_control ? 1 : 0;
    out->compute_full_subgroups_active     = g_state.use_compute_full_subgroups ? 1 : 0;
    out->dedicated_transfer_queue_active   = dedicated_q;
    out->host_image_copy_active            = hic_active;
    out->min_subgroup_size                 = g_state.min_subgroup_size;
    out->max_subgroup_size                 = g_state.max_subgroup_size;
    out->sync2_submits                     = g_state.sync2_submits;
    out->legacy_submits                    = g_state.legacy_submits;
    out->indirect_dispatches               = g_state.indirect_dispatches;
    out->specialized_pipelines_created     = g_state.specialized_pipelines_created;
    out->subgroup_size_controlled_pipelines = g_state.subgroup_size_controlled_pipelines;
    out->ggml_syncs_skipped                = g_state.ggml_syncs_skipped;
    out->async_transfer_submits            = async_submits;
    out->host_image_copy_ops               = hic_ops;
    out->subgroup_rotate_active            = g_state.use_subgroup_rotate ? 1 : 0;
    out->subgroup_rotate_clustered_active  = g_state.use_subgroup_rotate_clustered ? 1 : 0;
    out->float_controls2_active            = g_state.use_float_controls2 ? 1 : 0;
    out->expect_assume_active              = g_state.use_expect_assume ? 1 : 0;
    out->pipeline_robustness_active        = g_state.use_pipeline_robustness ? 1 : 0;
    out->global_priority_active            = g_state.use_global_priority ? 1 : 0;
    out->compute_queue_global_priority     = vkn_ctx_compute_queue_global_priority();
    out->supported_global_priorities_mask  = vkn_ctx_supported_global_priorities_mask();
    out->robust_bounds_pipelines_created     = g_state.robust_bounds_pipelines_created;
    out->robust_disabled_pipelines_created   = g_state.robust_disabled_pipelines_created;
    out->fp64_active                         = g_state.use_fp64 ? 1 : 0;
    out->int64_active                        = g_state.use_int64 ? 1 : 0;
    out->fp16_active                         = g_state.use_fp16 ? 1 : 0;
    out->int8_active                         = g_state.use_int8 ? 1 : 0;
    out->storage_8bit_active                 = g_state.use_storage_8bit ? 1 : 0;
    out->int64_atomics_active                = g_state.use_int64_atomics ? 1 : 0;
    out->shared_int64_atomics_active         = g_state.use_shared_int64_atomics ? 1 : 0;
    out->atomic_float32_add_active           = g_state.use_atomic_float32_add ? 1 : 0;
    out->atomic_shared_float32_add_active    = g_state.use_atomic_shared_f32_add ? 1 : 0;
    out->atomic_float64_add_active           = g_state.use_atomic_float64_add ? 1 : 0;
    out->atomic_float16_add_active           = g_state.use_atomic_float16_add ? 1 : 0;
    out->atomic_float32_minmax_active        = g_state.use_atomic_float32_minmax ? 1 : 0;
    out->atomic_shared_float32_minmax_active = g_state.use_atomic_shared_f32_minmax ? 1 : 0;
    out->atomic_float64_minmax_active        = g_state.use_atomic_float64_minmax ? 1 : 0;
    out->shader_subgroup_clock_active        = g_state.use_shader_subgroup_clock ? 1 : 0;
    out->shader_device_clock_active          = g_state.use_shader_device_clock ? 1 : 0;
    out->maximal_reconvergence_active        = g_state.use_maximal_reconvergence ? 1 : 0;
    out->quad_control_active                 = g_state.use_quad_control ? 1 : 0;
    out->compute_derivatives_quads_active    = g_state.use_compute_derivs_quads ? 1 : 0;
    out->compute_derivatives_linear_active   = g_state.use_compute_derivs_linear ? 1 : 0;
    out->bincount_wf32_uses_atomic_float     =
        (g_state.use_atomic_float32_add && g_state.p_bincount_wf32_atomic.pipeline != VK_NULL_HANDLE) ? 1 : 0;
    return 0;
}

int vkn_spv_save_pipeline_cache(void) {
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    return save_pipeline_cache_locked();
}

uint64_t vkn_buf_device_address(const VknBuffer* buf, size_t offset) {
    if (!buf) return 0;
    size_t buf_sz = vkn_buf_size(buf);
    if (offset > buf_sz || (buf_sz > 0 && offset >= buf_sz)) return 0;
    if (!vkn_internal_get_backend()) return 0;
    const VknMemoryProfile* mp = vkn_ctx_memory_profile();
    const VknDeviceDispatch* disp = vkn_ctx_device_dispatch();
    VkDevice dev = vkn_ctx_device();
    if (!mp || !mp->buffer_device_address || dev == VK_NULL_HANDLE ||
        !disp || !disp->getBufferDeviceAddress) {
        return 0;
    }
    VkBuffer vkb = get_vk_buffer(buf);
    if (vkb == VK_NULL_HANDLE) return 0;
    VkBufferDeviceAddressInfo bdai{};
    bdai.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdai.buffer = vkb;
    VkDeviceAddress base = disp->getBufferDeviceAddress(dev, &bdai);
    if (base == 0) return 0;
    return static_cast<uint64_t>(base) + static_cast<uint64_t>(offset);
}

// Opt-in phase timing for the dispatch path (VKOPS_SPV_PROFILE=1). Aggregated
// and printed every 200 dispatches so a loop of them reads like a breakdown.
static const bool g_spv_profile = std::getenv("VKOPS_SPV_PROFILE") != nullptr;
static uint64_t g_spv_setup_ns = 0, g_spv_record_ns = 0, g_spv_flush_ns = 0;
static uint64_t g_spv_calls = 0;

static inline uint64_t spv_now_ns() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

static void spv_profile_account(uint64_t setup_ns, uint64_t record_ns, uint64_t flush_ns) {
    if (!g_spv_profile) return;
    g_spv_setup_ns += setup_ns;
    g_spv_record_ns += record_ns;
    g_spv_flush_ns += flush_ns;
    if (++g_spv_calls % 200 == 0) {
        std::fprintf(stderr,
            "[spv] %llu dispatches: setup %.1f us, record %.1f us, flush %.1f us, total %.1f us\n",
            (unsigned long long)g_spv_calls,
            (double)g_spv_setup_ns / 200.0 / 1000.0,
            (double)g_spv_record_ns / 200.0 / 1000.0,
            (double)g_spv_flush_ns / 200.0 / 1000.0,
            (double)(g_spv_setup_ns + g_spv_record_ns + g_spv_flush_ns) / 200.0 / 1000.0);
        g_spv_setup_ns = g_spv_record_ns = g_spv_flush_ns = 0;
    }
}

static int dispatch_spv_impl(
    const uint32_t*           spv_words,
    size_t                    spv_bytes,
    const VknBuffer* const*   bufs,
    const size_t*             offsets,
    uint32_t                  num_bufs,
    const void*               push_data,
    uint32_t                  push_bytes,
    bool                      is_indirect,
    uint32_t                  gx,
    uint32_t                  gy,
    uint32_t                  gz,
    const VknBuffer*          indirect_buf,
    size_t                    indirect_offset,
    const VknDispatchOptions* opts
) {
    if (!spv_words || spv_bytes == 0 || (spv_bytes % 4) != 0) {
        return -1;
    }
    if (num_bufs > 0 && !bufs) {
        return -1;
    }
    if (!is_indirect && (gx == 0 || gy == 0 || gz == 0)) {
        return -1;
    }
    if (is_indirect) {
        if (!indirect_buf || (indirect_offset % 4) != 0) {
            return -1;
        }
        size_t ib_sz = vkn_buf_size(indirect_buf);
        if (indirect_offset > ib_sz || 12 > (ib_sz - indirect_offset)) {
            return -1;
        }
    }

    const VknSpecMapEntry* spec_entries = opts ? opts->spec_entries : nullptr;
    const uint32_t spec_entry_count = opts ? opts->spec_entry_count : 0;
    const void* spec_data = opts ? opts->spec_data : nullptr;
    const size_t spec_data_bytes = (spec_entry_count > 0 && opts) ? opts->spec_data_bytes : 0;
    if (spec_entry_count > 0) {
        if (!spec_entries || !spec_data) {
            return -1;
        }
        for (uint32_t i = 0; i < spec_entry_count; ++i) {
            if (spec_entries[i].size == 0 ||
                spec_entries[i].offset > spec_data_bytes ||
                spec_entries[i].size > (spec_data_bytes - spec_entries[i].offset)) {
                return -1;
            }
        }
    }

    const uint32_t req_sg = opts ? opts->required_subgroup_size : 0;
    if (req_sg != 0 && (req_sg & (req_sg - 1)) != 0) {
        return -1;
    }
    const int32_t req_robust = opts ? opts->robustness_mode : VKN_ROBUSTNESS_DEFAULT;
    if (req_robust < VKN_ROBUSTNESS_DEFAULT || req_robust > VKN_ROBUSTNESS_BOUNDS) {
        return -1;
    }

    const char* entry_name = (opts && opts->entry_point && opts->entry_point[0]) ? opts->entry_point : "main";
    const uint32_t* binding_numbers = opts ? opts->binding_numbers : nullptr;
    if (binding_numbers) {
        if (opts->binding_count != num_bufs) {
            return -1;
        }
        for (uint32_t i = 0; i < num_bufs; ++i) {
            for (uint32_t j = i + 1; j < num_bufs; ++j) {
                if (binding_numbers[i] == binding_numbers[j]) {
                    return -1;
                }
            }
        }
    }

    const uint64_t prof_t0 = g_spv_profile ? spv_now_ns() : 0;

    ggml_backend_t backend = vkn_internal_get_backend();
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    if (!ensure_direct_locked(backend)) return -1;

    uint32_t apply_req_sg = 0;
    if (g_state.use_subgroup_size_control &&
        req_sg > 0 &&
        req_sg >= g_state.min_subgroup_size &&
        req_sg <= g_state.max_subgroup_size) {
        apply_req_sg = req_sg;
    }
    const bool apply_full_sg = (opts && opts->require_full_subgroups != 0 && g_state.use_compute_full_subgroups);
    int32_t apply_robustness = VKN_ROBUSTNESS_DEFAULT;
    if (g_state.use_pipeline_robustness) {
        apply_robustness = (req_robust != VKN_ROBUSTNESS_DEFAULT) ? req_robust : g_state.default_robustness_mode;
    }

    uint64_t key = fnv1a_spv_key(
        spv_words, spv_bytes, num_bufs, push_bytes,
        spec_entries, spec_entry_count, spec_data, spec_data_bytes,
        apply_req_sg, apply_full_sg, apply_robustness,
        entry_name, binding_numbers
    );
    auto it = g_state.dyn_cache.find(key);
    if (it == g_state.dyn_cache.end()) {
        DynPipeline dp{};
        if (!create_dyn_pipeline(
                g_state, spv_words, spv_bytes, num_bufs, push_bytes,
                spec_entries, spec_entry_count, spec_data, spec_data_bytes,
                apply_req_sg, apply_full_sg, apply_robustness,
                entry_name, binding_numbers, dp
            )) {
            return -2;
        }
        it = g_state.dyn_cache.emplace(key, dp).first;
    }
    const DynPipeline& pipe = it->second;
    const uint64_t prof_t1 = g_spv_profile ? spv_now_ns() : 0;

    // Auto-flush: push descriptors and zero-descriptor pipelines remove the 256-set descriptor-pool ceiling
    if (num_bufs == 0 || pipe.use_push_desc) {
        if (g_state.batch_pending >= 4096) {
            if (flush_spv_locked() != 0) return -3;
        }
    } else {
        const int slot = g_state.cur_slot;
        if (g_state.batch_pool_sets_used[slot] >= 256 ||
            (g_state.batch_pool_descs_used[slot] + num_bufs) > 4096) {
            if (flush_spv_locked() != 0) return -3;
        }
    }

    const int slot = g_state.cur_slot;
    VkCommandBuffer cmd = g_state.spv_cmd_bufs[slot];

    // Begin command buffer if this is the first dispatch in a batch
    if (g_state.batch_pending == 0) {
        if (g_state.slot_timeline[slot] > g_state.spv_completed_value) {
            if (wait_spv_timeline_locked(g_state.slot_timeline[slot]) != 0) return -4;
        }
        reset_slot_pool_locked(slot);

        uint64_t ggml_ep = vkn_internal_ggml_epoch();
        if (ggml_ep != g_state.last_synced_ggml_epoch) {
            ggml_backend_synchronize(backend);
            g_state.last_synced_ggml_epoch = ggml_ep;
        } else {
            g_state.ggml_syncs_skipped++;
        }

        if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return -4;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -4;
    }

    if (g_state.batch_pending > 0 || is_indirect) {
#if defined(VK_VERSION_1_3) || defined(VK_KHR_synchronization2)
        uint64_t src_stage2 = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        uint64_t src_access2 = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        uint64_t dst_stage2 = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                              (is_indirect ? VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT : 0ULL);
        uint64_t dst_access2 = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                               (is_indirect ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT : 0ULL);
        record_memory_barrier(
            cmd,
            src_stage2, src_access2,
            dst_stage2, dst_access2,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (is_indirect ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0),
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | (is_indirect ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0)
        );
#else
        record_memory_barrier(
            cmd,
            0, 0, 0, 0,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (is_indirect ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0),
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | (is_indirect ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0)
        );
#endif
    }

    VkDescriptorBufferInfo stack_infos[16];
    VkWriteDescriptorSet stack_writes[16];
    std::vector<VkDescriptorBufferInfo> heap_infos;
    std::vector<VkWriteDescriptorSet> heap_writes;
    VkDescriptorBufferInfo* infos = stack_infos;
    VkWriteDescriptorSet* writes = stack_writes;
    if (num_bufs > 16) {
        heap_infos.resize(num_bufs);
        heap_writes.resize(num_bufs);
        infos = heap_infos.data();
        writes = heap_writes.data();
    }
    for (uint32_t i = 0; i < num_bufs; ++i) {
        VkBuffer vkb = get_vk_buffer(bufs[i]);
        if (vkb == VK_NULL_HANDLE) return -6;
        infos[i] = { vkb, offsets ? offsets[i] : 0, VK_WHOLE_SIZE };
        writes[i] = {};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = VK_NULL_HANDLE;
        writes[i].dstBinding = binding_numbers ? binding_numbers[i] : i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }

    VkBuffer indirect_vk = VK_NULL_HANDLE;
    if (is_indirect) {
        indirect_vk = get_vk_buffer(indirect_buf);
        if (indirect_vk == VK_NULL_HANDLE) return -6;
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    if (num_bufs > 0) {
        if (pipe.use_push_desc) {
            push_compute_descriptors(cmd, pipe.pipe_layout, writes, num_bufs);
            g_state.push_descriptor_dispatches++;
        } else {
            if (!ensure_batch_pool_locked(slot)) {
                return -5;
            }
            VkDescriptorSet dset = VK_NULL_HANDLE;
            VkDescriptorSetAllocateInfo dsa_ci{};
            dsa_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            dsa_ci.descriptorPool = g_state.batch_pools[slot];
            dsa_ci.descriptorSetCount = 1;
            dsa_ci.pSetLayouts = &pipe.desc_layout;
            if (vkAllocateDescriptorSets(g_state.dev, &dsa_ci, &dset) != VK_SUCCESS) {
                return -5;
            }
            for (uint32_t i = 0; i < num_bufs; ++i) {
                writes[i].dstSet = dset;
            }
            vkUpdateDescriptorSets(g_state.dev, num_bufs, writes, 0, nullptr);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe_layout, 0, 1, &dset, 0, nullptr);
            g_state.batch_pool_sets_used[slot]++;
            g_state.batch_pool_descs_used[slot] += num_bufs;
            g_state.pool_descriptor_dispatches++;
        }
    }
    if (push_data && push_bytes > 0) {
        vkCmdPushConstants(cmd, pipe.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }

    if (is_indirect) {
        vkCmdDispatchIndirect(cmd, indirect_vk, static_cast<VkDeviceSize>(indirect_offset));
        g_state.indirect_dispatches++;
    } else {
        vkCmdDispatch(cmd, gx, gy, gz);
    }
    g_state.batch_pending++;
    const uint64_t prof_t2 = g_spv_profile ? spv_now_ns() : 0;

    if (!g_state.batch_mode) {
        int rc = flush_spv_locked();
        if (g_spv_profile) {
            const uint64_t t3 = spv_now_ns();
            spv_profile_account(prof_t1 - prof_t0, prof_t2 - prof_t1, t3 - prof_t2);
        }
        return rc;
    }
    if (g_spv_profile) {
        spv_profile_account(prof_t1 - prof_t0, prof_t2 - prof_t1, 0);
    }
    return 0;
}

int vkn_dispatch_spv(
    const uint32_t* spv_words,
    size_t spv_bytes,
    const VknBuffer* const* bufs,
    const size_t* offsets,
    uint32_t num_bufs,
    const void* push_data,
    uint32_t push_bytes,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz
) {
    return dispatch_spv_impl(
        spv_words, spv_bytes, bufs, offsets, num_bufs,
        push_data, push_bytes,
        false, gx, gy, gz,
        nullptr, 0,
        nullptr
    );
}

int vkn_dispatch_spv_ex(
    const uint32_t* spv_words,
    size_t spv_bytes,
    const VknBuffer* const* bufs,
    const size_t* offsets,
    uint32_t num_bufs,
    const void* push_data,
    uint32_t push_bytes,
    uint32_t gx,
    uint32_t gy,
    uint32_t gz,
    const VknDispatchOptions* opts
) {
    return dispatch_spv_impl(
        spv_words, spv_bytes, bufs, offsets, num_bufs,
        push_data, push_bytes,
        false, gx, gy, gz,
        nullptr, 0,
        opts
    );
}

int vkn_dispatch_spv_indirect(
    const uint32_t* spv_words,
    size_t spv_bytes,
    const VknBuffer* const* bufs,
    const size_t* offsets,
    uint32_t num_bufs,
    const void* push_data,
    uint32_t push_bytes,
    const VknBuffer* indirect_buf,
    size_t indirect_offset,
    const VknDispatchOptions* opts
) {
    return dispatch_spv_impl(
        spv_words, spv_bytes, bufs, offsets, num_bufs,
        push_data, push_bytes,
        true, 0, 0, 0,
        indirect_buf, indirect_offset,
        opts
    );
}

/* ------------------------------------------------------------------------- */
/* Pipeline introspection (VK_KHR_pipeline_executable_properties)             */
/* ------------------------------------------------------------------------- */

static void json_append_escaped(std::string& out, const char* text) {
    out += '"';
    for (const char* p = text ? text : ""; *p; ++p) {
        switch (*p) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += *p;     break;
        }
    }
    out += '"';
}

int vkn_pipeline_stats(
    const uint32_t* spv_words,
    size_t          spv_bytes,
    uint32_t        num_bufs,
    uint32_t        push_bytes,
    char*           out,
    size_t          out_cap,
    size_t*         out_len
) {
    if (out_len) *out_len = 0;
    ggml_backend_t backend = vkn_internal_get_backend();
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    if (!ensure_direct_locked(backend)) return -1;

    const uint64_t lookup = fnv1a_lookup_key(spv_words, spv_bytes, num_bufs, push_bytes);
    const DynPipeline* found = nullptr;
    for (const auto& entry : g_state.dyn_cache) {
        if (entry.second.lookup_hash == lookup) {
            found = &entry.second;
            break;
        }
    }
    if (!found || found->pipeline == VK_NULL_HANDLE) return -1;

    auto pfn_props = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(g_state.dev, "vkGetPipelineExecutablePropertiesKHR"));
    auto pfn_stats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(g_state.dev, "vkGetPipelineExecutableStatisticsKHR"));
    if (!pfn_props || !pfn_stats) return -2;

    VkPipelineInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
    info.pipeline = found->pipeline;

    uint32_t exec_count = 0;
    if (pfn_props(g_state.dev, &info, &exec_count, nullptr) != VK_SUCCESS || exec_count == 0) {
        return -2;
    }
    std::vector<VkPipelineExecutablePropertiesKHR> props(exec_count);
    for (auto& p : props) p.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    if (pfn_props(g_state.dev, &info, &exec_count, props.data()) != VK_SUCCESS) return -2;

    std::string json = "{\"executables\":[";
    for (uint32_t e = 0; e < exec_count; ++e) {
        if (e) json += ',';
        json += "{\"name\":";
        json_append_escaped(json, props[e].name);
        json += ",\"description\":";
        json_append_escaped(json, props[e].description);
        json += ",\"subgroup_size\":" + std::to_string(props[e].subgroupSize);
        json += ",\"statistics\":[";

        VkPipelineExecutableInfoKHR einfo{};
        einfo.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
        einfo.pipeline = found->pipeline;
        einfo.executableIndex = e;

        uint32_t stat_count = 0;
        pfn_stats(g_state.dev, &einfo, &stat_count, nullptr);
        std::vector<VkPipelineExecutableStatisticKHR> stats(stat_count);
        for (auto& st : stats) st.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        if (stat_count && pfn_stats(g_state.dev, &einfo, &stat_count, stats.data()) != VK_SUCCESS) {
            stat_count = 0;
        }

        char num[64];
        for (uint32_t i = 0; i < stat_count; ++i) {
            if (i) json += ',';
            json += "{\"name\":";
            json_append_escaped(json, stats[i].name);
            json += ",\"description\":";
            json_append_escaped(json, stats[i].description);
            json += ",\"value\":";
            switch (stats[i].format) {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                    json += stats[i].value.b32 ? "true" : "false";
                    break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                    std::snprintf(num, sizeof(num), "%lld", (long long)stats[i].value.i64);
                    json += num;
                    break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                    std::snprintf(num, sizeof(num), "%llu", (unsigned long long)stats[i].value.u64);
                    json += num;
                    break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
                    std::snprintf(num, sizeof(num), "%.6g", (double)stats[i].value.f64);
                    json += num;
                    break;
                default:
                    json += "null";
                    break;
            }
            json += '}';
        }
        json += "]}";
    }
    json += "]}";

    if (out_len) *out_len = json.size();
    if (!out || out_cap < json.size() + 1) return -3;
    std::memcpy(out, json.data(), json.size());
    out[json.size()] = '\0';
    return 0;
}

} // extern "C"

void vkn_direct_shutdown() {
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    VkDevice dev = g_state.dev;
    if (dev != VK_NULL_HANDLE) {
        if (g_state.use_timeline_sem &&
            g_state.spv_timeline != VK_NULL_HANDLE &&
            g_state.spv_timeline_value > g_state.spv_completed_value) {
            wait_spv_timeline_locked(g_state.spv_timeline_value);
        }
        save_pipeline_cache_locked();

        destroy_direct_pipeline(dev, g_state.p_bincount_i32);
        destroy_direct_pipeline(dev, g_state.p_bincount_wf32);
        destroy_direct_pipeline(dev, g_state.p_bincount_wf32_atomic);
        destroy_direct_pipeline(dev, g_state.p_hist2d_f32);
        destroy_direct_pipeline(dev, g_state.p_hist1d_f32);

        for (auto& kv : g_state.dyn_cache) {
            destroy_dyn_pipeline(dev, kv.second);
        }
        g_state.dyn_cache.clear();

        if (g_state.pipeline_cache != VK_NULL_HANDLE) {
            vkDestroyPipelineCache(dev, g_state.pipeline_cache, nullptr);
            g_state.pipeline_cache = VK_NULL_HANDLE;
        }
        for (int s = 0; s < 2; ++s) {
            if (g_state.batch_pools[s] != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(dev, g_state.batch_pools[s], nullptr);
                g_state.batch_pools[s] = VK_NULL_HANDLE;
            }
            if (g_state.spv_fences[s] != VK_NULL_HANDLE) {
                vkDestroyFence(dev, g_state.spv_fences[s], nullptr);
                g_state.spv_fences[s] = VK_NULL_HANDLE;
            }
        }
        if (g_state.desc_pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(dev, g_state.desc_pool, nullptr);
            g_state.desc_pool = VK_NULL_HANDLE;
        }
        if (g_state.spv_timeline != VK_NULL_HANDLE) {
            vkDestroySemaphore(dev, g_state.spv_timeline, nullptr);
            g_state.spv_timeline = VK_NULL_HANDLE;
        }
        if (g_state.fence != VK_NULL_HANDLE) {
            vkDestroyFence(dev, g_state.fence, nullptr);
            g_state.fence = VK_NULL_HANDLE;
        }
        if (g_state.cmd_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(dev, g_state.cmd_pool, nullptr);
            g_state.cmd_pool = VK_NULL_HANDLE;
        }
    } else {
        g_state.dyn_cache.clear();
    }
    g_state.cmd_buf = VK_NULL_HANDLE;
    g_state.spv_cmd_bufs[0] = VK_NULL_HANDLE;
    g_state.spv_cmd_bufs[1] = VK_NULL_HANDLE;
    g_state.cached_backend = nullptr;
    g_state.dev = VK_NULL_HANDLE;
    g_state.queue_family = UINT32_MAX;
    g_state.use_push_desc = false;
    g_state.use_push_desc2 = false;
    g_state.max_push_descriptors = 0;
    g_state.use_inline_shader_module = false;
    g_state.use_sync2 = false;
    g_state.use_timeline_sem = false;
    g_state.use_subgroup_size_control = false;
    g_state.use_compute_full_subgroups = false;
    g_state.min_subgroup_size = 0;
    g_state.max_subgroup_size = 0;
    g_state.pipeline_cache_path.clear();
    g_state.pipeline_cache_loaded_bytes = 0;
    g_state.pipeline_cache_dirty = false;
    g_state.spv_timeline_value = 0;
    g_state.spv_completed_value = 0;
    g_state.slot_timeline[0] = 0;
    g_state.slot_timeline[1] = 0;
    g_state.cur_slot = 0;
    g_state.last_synced_ggml_epoch = UINT64_MAX;
    g_state.batch_pending = 0;
    g_state.batch_pool_sets_used[0] = 0;
    g_state.batch_pool_sets_used[1] = 0;
    g_state.batch_pool_descs_used[0] = 0;
    g_state.batch_pool_descs_used[1] = 0;
    g_state.push_descriptor_dispatches = 0;
    g_state.pool_descriptor_dispatches = 0;
    g_state.inline_pipelines_created = 0;
    g_state.module_pipelines_created = 0;
    g_state.sync2_submits = 0;
    g_state.legacy_submits = 0;
    g_state.indirect_dispatches = 0;
    g_state.specialized_pipelines_created = 0;
    g_state.subgroup_size_controlled_pipelines = 0;
    g_state.ggml_syncs_skipped = 0;
    g_state.use_subgroup_rotate = false;
    g_state.use_subgroup_rotate_clustered = false;
    g_state.use_float_controls2 = false;
    g_state.use_expect_assume = false;
    g_state.use_pipeline_robustness = false;
    g_state.has_robust_buffer_access = false;
    g_state.use_global_priority = false;
    g_state.default_robustness_mode = VKN_ROBUSTNESS_DEFAULT;
    g_state.robust_bounds_pipelines_created = 0;
    g_state.robust_disabled_pipelines_created = 0;
    g_state.use_fp64 = false;
    g_state.use_int64 = false;
    g_state.use_fp16 = false;
    g_state.use_int8 = false;
    g_state.use_storage_8bit = false;
    g_state.use_int64_atomics = false;
    g_state.use_shared_int64_atomics = false;
    g_state.use_atomic_float32_add = false;
    g_state.use_atomic_shared_f32_add = false;
    g_state.use_atomic_float64_add = false;
    g_state.use_atomic_float16_add = false;
    g_state.use_atomic_float32_minmax = false;
    g_state.use_atomic_shared_f32_minmax = false;
    g_state.use_atomic_float64_minmax = false;
    g_state.use_shader_subgroup_clock = false;
    g_state.use_shader_device_clock = false;
    g_state.use_maximal_reconvergence = false;
    g_state.use_quad_control = false;
    g_state.use_compute_derivs_quads = false;
    g_state.use_compute_derivs_linear = false;
    g_state.deferred_frees.clear();
    g_state.ok = false;
    g_state.initialized = false;
}

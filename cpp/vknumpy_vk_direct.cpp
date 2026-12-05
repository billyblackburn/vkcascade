#include "vknumpy_context.h"
#include "vknumpy_ggml.h"
#include "vknumpy_vma.h"

#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <vulkan/vulkan.h>

#include "vkn_spv_bincount_i32.h"
#include "vkn_spv_bincount_wf32.h"
#include "vkn_spv_histogram2d_f32.h"
#include "vkn_spv_histogram1d_f32.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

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
};

struct DynPipeline {
    VkShaderModule        shader_module = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout   = VK_NULL_HANDLE;
    VkPipelineLayout      pipe_layout   = VK_NULL_HANDLE;
    VkPipeline            pipeline      = VK_NULL_HANDLE;
    uint32_t              num_bufs      = 0;
    uint32_t              push_bytes    = 0;
};

struct DirectState {
    bool             initialized    = false;
    bool             ok             = false;
    ggml_backend_t   cached_backend = nullptr;
    VkDevice         dev            = VK_NULL_HANDLE;
    uint32_t         queue_family   = UINT32_MAX;
    VkCommandPool    cmd_pool       = VK_NULL_HANDLE;
    VkCommandBuffer  cmd_buf        = VK_NULL_HANDLE;
    VkCommandBuffer  spv_cmd_buf    = VK_NULL_HANDLE;
    VkFence          fence          = VK_NULL_HANDLE;
    VkFence          spv_fence      = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool      = VK_NULL_HANDLE;
    VkDescriptorPool batch_pool     = VK_NULL_HANDLE;

    bool             batch_mode     = true;
    int              batch_pending  = 0;
    std::vector<VknBuffer*> deferred_frees;

    DirectPipeline p_bincount_i32;
    DirectPipeline p_bincount_wf32;
    DirectPipeline p_hist2d_f32;
    DirectPipeline p_hist1d_f32;

    std::unordered_map<uint64_t, DynPipeline> dyn_cache;
};

std::mutex g_direct_mutex;
DirectState g_state;

bool create_pipeline(
    DirectState& st,
    const uint32_t* spv_words,
    size_t spv_bytes,
    uint32_t num_buffers,
    uint32_t push_constant_bytes,
    DirectPipeline& out
) {
    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = spv_bytes;
    sm_ci.pCode = spv_words;
    if (vkCreateShaderModule(st.dev, &sm_ci, nullptr, &out.shader_module) != VK_SUCCESS) {
        return false;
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
    dsl_ci.bindingCount = num_buffers;
    dsl_ci.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(st.dev, &dsl_ci, nullptr, &out.desc_layout) != VK_SUCCESS) {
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
        return false;
    }

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = out.shader_module;
    cp_ci.stage.pName = "main";
    cp_ci.layout = out.pipe_layout;
    if (vkCreateComputePipelines(st.dev, VK_NULL_HANDLE, 1, &cp_ci, nullptr, &out.pipeline) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorSetAllocateInfo dsa_ci{};
    dsa_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsa_ci.descriptorPool = st.desc_pool;
    dsa_ci.descriptorSetCount = 1;
    dsa_ci.pSetLayouts = &out.desc_layout;
    if (vkAllocateDescriptorSets(st.dev, &dsa_ci, &out.desc_set) != VK_SUCCESS) {
        return false;
    }
    return true;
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
    if (g_state.dev == VK_NULL_HANDLE || g_state.queue_family == UINT32_MAX) {
        g_state.ok = false;
        return false;
    }

    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = g_state.queue_family;
    if (vkCreateCommandPool(g_state.dev, &cp_ci, nullptr, &g_state.cmd_pool) != VK_SUCCESS) {
        return false;
    }

    VkCommandBuffer cbs[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkCommandBufferAllocateInfo cb_ai{};
    cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_ai.commandPool = g_state.cmd_pool;
    cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_ai.commandBufferCount = 2;
    if (vkAllocateCommandBuffers(g_state.dev, &cb_ai, cbs) != VK_SUCCESS) {
        return false;
    }
    g_state.cmd_buf = cbs[0];
    g_state.spv_cmd_buf = cbs[1];

    VkFenceCreateInfo f_ci{};
    f_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(g_state.dev, &f_ci, nullptr, &g_state.fence) != VK_SUCCESS) {
        return false;
    }
    if (vkCreateFence(g_state.dev, &f_ci, nullptr, &g_state.spv_fence) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 64;

    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = 16;
    dp_ci.poolSizeCount = 1;
    dp_ci.pPoolSizes = &pool_size;
    if (vkCreateDescriptorPool(g_state.dev, &dp_ci, nullptr, &g_state.desc_pool) != VK_SUCCESS) {
        return false;
    }

    VkDescriptorPoolSize bpool_size{};
    bpool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bpool_size.descriptorCount = 4096;

    VkDescriptorPoolCreateInfo bdp_ci{};
    bdp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    bdp_ci.maxSets = 512;
    bdp_ci.poolSizeCount = 1;
    bdp_ci.pPoolSizes = &bpool_size;
    if (vkCreateDescriptorPool(g_state.dev, &bdp_ci, nullptr, &g_state.batch_pool) != VK_SUCCESS) {
        return false;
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

VkBuffer get_vk_buffer(const VknBuffer* buf) {
    ggml_backend_buffer_t gbuf = vkn_internal_get_buffer(buf);
    if (!gbuf) return VK_NULL_HANDLE;
    return static_cast<VkBuffer>(ggml_backend_vk_get_raw_buffer(gbuf));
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
    ggml_backend_synchronize(backend);

    std::vector<VkDescriptorBufferInfo> dbis(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (uint32_t i = 0; i < buffers.size(); ++i) {
        dbis[i] = { buffers[i], 0, VK_WHOLE_SIZE };
        writes[i] = {};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = pipe.desc_set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
    }
    vkUpdateDescriptorSets(g_state.dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);

    VkCommandBuffer cmd = g_state.cmd_buf;
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return -1;

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) return -1;

    // Zero output buffer directly on GPU (zero host memset / upload)
    vkCmdFillBuffer(cmd, out_buf, out_off, out_bytes, 0);

    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        1, &barrier,
        0, nullptr,
        0, nullptr
    );

    if (n > 0) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe_layout, 0, 1, &pipe.desc_set, 0, nullptr);
        vkCmdPushConstants(cmd, pipe.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes, pc_data);

        uint32_t groups_x = static_cast<uint32_t>(std::min<int64_t>((n + 255) / 256, 32768));
        vkCmdDispatch(cmd, groups_x, 1, 1);
    }

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return -1;

    if (vkn_ctx_submit_compute(cmd, g_state.fence) != 0) {
        return -1;
    }
    VkResult wrc = vkWaitForFences(g_state.dev, 1, &g_state.fence, VK_TRUE, UINT64_MAX);
    VkResult rrc = vkResetFences(g_state.dev, 1, &g_state.fence);
    return (wrc == VK_SUCCESS && rrc == VK_SUCCESS) ? 0 : -1;
}

} // namespace

extern "C" {

int vkn_vk_direct_available(void) {
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    ggml_backend_t backend = vkn_internal_get_backend();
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
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    ggml_backend_t backend = vkn_internal_get_backend();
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
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    ggml_backend_t backend = vkn_internal_get_backend();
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

    return dispatch_direct(
        backend, g_state.p_bincount_wf32,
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
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    ggml_backend_t backend = vkn_internal_get_backend();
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
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    ggml_backend_t backend = vkn_internal_get_backend();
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

static uint64_t fnv1a_spv_key(const uint32_t* spv_words, size_t spv_bytes, uint32_t num_bufs, uint32_t push_bytes) {
    uint64_t h = 14695981039346656037ULL;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(spv_words);
    for (size_t i = 0; i < spv_bytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    h ^= static_cast<uint64_t>(num_bufs) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(push_bytes) * 0xbf58476d1ce4e5b9ULL;
    return h;
}

static bool create_dyn_pipeline(
    DirectState& st,
    const uint32_t* spv_words,
    size_t spv_bytes,
    uint32_t num_bufs,
    uint32_t push_bytes,
    DynPipeline& out
) {
    out.num_bufs = num_bufs;
    out.push_bytes = push_bytes;

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = spv_bytes;
    sm_ci.pCode = spv_words;
    if (vkCreateShaderModule(st.dev, &sm_ci, nullptr, &out.shader_module) != VK_SUCCESS) return false;

    std::vector<VkDescriptorSetLayoutBinding> bindings(num_bufs);
    for (uint32_t i = 0; i < num_bufs; ++i) {
        bindings[i] = {};
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = num_bufs;
    dsl_ci.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(st.dev, &dsl_ci, nullptr, &out.desc_layout) != VK_SUCCESS) return false;

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0;
    pc_range.size = push_bytes;

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &out.desc_layout;
    pl_ci.pushConstantRangeCount = (push_bytes > 0) ? 1 : 0;
    pl_ci.pPushConstantRanges = (push_bytes > 0) ? &pc_range : nullptr;
    if (vkCreatePipelineLayout(st.dev, &pl_ci, nullptr, &out.pipe_layout) != VK_SUCCESS) return false;

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = out.shader_module;
    cp_ci.stage.pName = "main";
    cp_ci.layout = out.pipe_layout;
    if (vkCreateComputePipelines(st.dev, VK_NULL_HANDLE, 1, &cp_ci, nullptr, &out.pipeline) != VK_SUCCESS) return false;

    return true;
}

static int flush_spv_locked() {
    if (g_state.batch_pending <= 0) {
        return 0;
    }
    if (vkEndCommandBuffer(g_state.spv_cmd_buf) != VK_SUCCESS) {
        g_state.batch_pending = 0;
        return -1;
    }
    if (vkn_ctx_submit_compute(g_state.spv_cmd_buf, g_state.spv_fence) != 0) {
        g_state.batch_pending = 0;
        return -1;
    }
    VkResult wrc = vkWaitForFences(g_state.dev, 1, &g_state.spv_fence, VK_TRUE, UINT64_MAX);
    VkResult rrc = vkResetFences(g_state.dev, 1, &g_state.spv_fence);
    vkResetDescriptorPool(g_state.dev, g_state.batch_pool, 0);
    g_state.batch_pending = 0;
    return (wrc == VK_SUCCESS && rrc == VK_SUCCESS) ? 0 : -1;
}

static void drain_deferred_frees(std::vector<VknBuffer*>& to_free) {
    for (VknBuffer* b : to_free) {
        vkn_internal_free_buffer_now(b);
    }
    to_free.clear();
}

int vkn_internal_defer_free_if_batching(VknBuffer* buf) {
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    if (g_state.batch_pending > 0) {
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
    if (!spv_words || spv_bytes == 0 || (spv_bytes % 4) != 0 || gx == 0 || gy == 0 || gz == 0) {
        return -1;
    }
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    ggml_backend_t backend = g_state.cached_backend ? g_state.cached_backend : vkn_internal_get_backend();
    if (!ensure_direct_locked(backend)) return -1;

    uint64_t key = fnv1a_spv_key(spv_words, spv_bytes, num_bufs, push_bytes);
    auto it = g_state.dyn_cache.find(key);
    if (it == g_state.dyn_cache.end()) {
        DynPipeline dp{};
        if (!create_dyn_pipeline(g_state, spv_words, spv_bytes, num_bufs, push_bytes, dp)) {
            return -2;
        }
        it = g_state.dyn_cache.emplace(key, dp).first;
    }
    const DynPipeline& pipe = it->second;

    // Auto-flush if approaching batch descriptor pool capacity
    if (g_state.batch_pending >= 256) {
        if (flush_spv_locked() != 0) return -3;
    }

    // Begin command buffer if this is the first dispatch in a batch (or non-batched)
    if (g_state.batch_pending == 0) {
        ggml_backend_synchronize(backend);
        if (vkResetCommandBuffer(g_state.spv_cmd_buf, 0) != VK_SUCCESS) return -4;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(g_state.spv_cmd_buf, &bi) != VK_SUCCESS) return -4;
    } else {
        // Lightweight compute-to-compute memory barrier between chained dispatches
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(
            g_state.spv_cmd_buf,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 1, &mb, 0, nullptr, 0, nullptr
        );
    }

    VkDescriptorSet dset = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsa_ci{};
    dsa_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsa_ci.descriptorPool = g_state.batch_pool;
    dsa_ci.descriptorSetCount = 1;
    dsa_ci.pSetLayouts = &pipe.desc_layout;
    if (vkAllocateDescriptorSets(g_state.dev, &dsa_ci, &dset) != VK_SUCCESS) {
        return -5;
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
        writes[i].dstSet = dset;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    if (num_bufs > 0) {
        vkUpdateDescriptorSets(g_state.dev, num_bufs, writes, 0, nullptr);
    }

    vkCmdBindPipeline(g_state.spv_cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
    vkCmdBindDescriptorSets(g_state.spv_cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipe_layout, 0, 1, &dset, 0, nullptr);
    if (push_data && push_bytes > 0) {
        vkCmdPushConstants(g_state.spv_cmd_buf, pipe.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch(g_state.spv_cmd_buf, gx, gy, gz);
    g_state.batch_pending++;

    if (!g_state.batch_mode) {
        return flush_spv_locked();
    }
    return 0;
}

} // extern "C"

void vkn_direct_shutdown() {
    std::lock_guard<std::mutex> lock(g_direct_mutex);
    VkDevice dev = g_state.dev;
    if (dev != VK_NULL_HANDLE) {
        destroy_direct_pipeline(dev, g_state.p_bincount_i32);
        destroy_direct_pipeline(dev, g_state.p_bincount_wf32);
        destroy_direct_pipeline(dev, g_state.p_hist2d_f32);
        destroy_direct_pipeline(dev, g_state.p_hist1d_f32);

        for (auto& kv : g_state.dyn_cache) {
            destroy_dyn_pipeline(dev, kv.second);
        }
        g_state.dyn_cache.clear();

        if (g_state.batch_pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(dev, g_state.batch_pool, nullptr);
            g_state.batch_pool = VK_NULL_HANDLE;
        }
        if (g_state.desc_pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(dev, g_state.desc_pool, nullptr);
            g_state.desc_pool = VK_NULL_HANDLE;
        }
        if (g_state.spv_fence != VK_NULL_HANDLE) {
            vkDestroyFence(dev, g_state.spv_fence, nullptr);
            g_state.spv_fence = VK_NULL_HANDLE;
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
    g_state.spv_cmd_buf = VK_NULL_HANDLE;
    g_state.cached_backend = nullptr;
    g_state.dev = VK_NULL_HANDLE;
    g_state.queue_family = UINT32_MAX;
    g_state.batch_pending = 0;
    g_state.deferred_frees.clear();
    g_state.ok = false;
    g_state.initialized = false;
}

#!/usr/bin/env python3
"""Idempotently patch ggml-vulkan for Path B external VkInstance/VkDevice ownership
plus zero-copy VkBuffer/VMA interop hooks.

Run automatically by `scripts/sync_llama_cpp.sh` (via `pixi run setup` / `pixi run update-deps`).
"""

from __future__ import annotations

from pathlib import Path
import sys

GGML_VK_DIR = Path(__file__).resolve().parent.parent / "third_party/llama.cpp/ggml/src/ggml-vulkan"
TARGET_TYPES = GGML_VK_DIR / "ggml-vulkan-types.h"
TARGET_CPP = GGML_VK_DIR / "ggml-vulkan.cpp"

PATCH_MARKER = "VKN_PATH_B_PATCH_V1"


def _replace_once(text: str, old: str, new: str, label: str, path: Path) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"Patch anchor mismatch for '{label}' in {path} (expected 1 occurrence, found {count}). "
            f"Upstream llama.cpp may have refactored ggml-vulkan."
        )
    return text.replace(old, new, 1)


def patch_types_header(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    if PATCH_MARKER in text:
        return False

    text = _replace_once(
        text,
        "    ~vk_device_struct();\n",
        "    bool external_device = false;\n    ~vk_device_struct();\n",
        "vk_device_struct destructor",
        path,
    )
    text = _replace_once(
        text,
        "struct vk_instance_t {\n    vk::Instance instance;\n",
        f"// {PATCH_MARKER}\nstruct vk_instance_t {{\n    vk::Instance instance;\n    bool external_instance = false;\n",
        "vk_instance_t struct",
        path,
    )
    path.write_text(text, encoding="utf-8")
    return True


EXTERNAL_DESCS_SNIPPET = f"""vk_instance_t vk_instance;

// {PATCH_MARKER}
struct ggml_vk_external_instance_desc {{
    uint32_t       struct_size;
    uint32_t       api_version;
    void         * instance;
    const size_t * physical_device_indices;
    size_t         physical_device_count;
    int            debug_utils_enabled;
    void         * pfn_set_debug_name;
    void         * pfn_queue_begin_label;
    void         * pfn_queue_end_label;
    void         * pfn_cmd_begin_label;
    void         * pfn_cmd_end_label;
    void         * pfn_cmd_insert_label;
}};

struct ggml_vk_external_device_desc {{
    uint32_t            struct_size;
    size_t              device_idx;
    uint32_t            effective_api_version;
    void              * physical_device;
    void              * device;
    uint32_t            compute_queue_family;
    uint32_t            compute_queue_index;
    void              * compute_queue;
    uint32_t            transfer_queue_family;
    uint32_t            transfer_queue_index;
    void              * transfer_queue;
    int                 single_queue;
    int                 async_use_transfer_queue;
    int                 internally_synchronized_queues;
    void              * external_compute_submit_mutex;
    void              * external_transfer_submit_mutex;
    const char * const* enabled_extensions;
    size_t              enabled_extension_count;
    const void        * enabled_features2_pnext;
}};

static const ggml_vk_external_device_desc * g_vkn_ext_dev_pending = nullptr;

static bool ggml_vk_ext_dev_has_ext(const ggml_vk_external_device_desc * d, const char * name) {{
    if (!d || !d->enabled_extensions || !name) {{
        return false;
    }}
    for (size_t i = 0; i < d->enabled_extension_count; ++i) {{
        if (d->enabled_extensions[i] && strcmp(d->enabled_extensions[i], name) == 0) {{
            return true;
        }}
    }}
    return false;
}}
"""

EXT_PROPS_OLD = (
    "        const std::vector<vk::ExtensionProperties> ext_props = "
    "device->physical_device.enumerateDeviceExtensionProperties();\n"
)

EXT_PROPS_NEW = """        std::vector<vk::ExtensionProperties> ext_props = device->physical_device.enumerateDeviceExtensionProperties();
        if (g_vkn_ext_dev_pending) {
            ext_props.erase(
                std::remove_if(ext_props.begin(), ext_props.end(), [](const vk::ExtensionProperties & ep) {
                    const char * n = ep.extensionName;
                    if (strcmp(n, "VK_AMD_shader_core_properties2") == 0 ||
                        strcmp(n, "VK_NV_shader_sm_builtins") == 0) {
                        return false;
                    }
                    return !ggml_vk_ext_dev_has_ext(g_vkn_ext_dev_pending, n);
                }),
                ext_props.end()
            );
        }
"""

QUEUE_SELECT_OLD = """        const uint32_t compute_queue_family_index = ggml_vk_find_queue_family_index(queue_family_props, vk::QueueFlagBits::eCompute, graphics_flag, -1, 1);
        const uint32_t transfer_queue_family_index = ggml_vk_find_queue_family_index(queue_family_props, vk::QueueFlagBits::eTransfer, vk::QueueFlagBits::eCompute | graphics_flag, compute_queue_family_index, 1);

        const float priorities[] = { 1.0f, 1.0f };
        device->single_queue = compute_queue_family_index == transfer_queue_family_index && queue_family_props[compute_queue_family_index].queueCount == 1;
"""

QUEUE_SELECT_NEW = """        uint32_t compute_queue_family_index = ggml_vk_find_queue_family_index(queue_family_props, vk::QueueFlagBits::eCompute, graphics_flag, -1, 1);
        uint32_t transfer_queue_family_index = ggml_vk_find_queue_family_index(queue_family_props, vk::QueueFlagBits::eTransfer, vk::QueueFlagBits::eCompute | graphics_flag, compute_queue_family_index, 1);

        const float priorities[] = { 1.0f, 1.0f };
        device->single_queue = compute_queue_family_index == transfer_queue_family_index && queue_family_props[compute_queue_family_index].queueCount == 1;
        if (g_vkn_ext_dev_pending) {
            compute_queue_family_index = g_vkn_ext_dev_pending->compute_queue_family;
            transfer_queue_family_index = g_vkn_ext_dev_pending->transfer_queue_family;
            device->single_queue = (g_vkn_ext_dev_pending->single_queue != 0);
        }
"""

INTERNALLY_SYNC_OLD = (
    "        device->has_internally_synchronized_queues = "
    "internally_synchronized_queues_features.internallySynchronizedQueues;\n"
)

INTERNALLY_SYNC_NEW = """        device->has_internally_synchronized_queues = internally_synchronized_queues_features.internallySynchronizedQueues;
        if (g_vkn_ext_dev_pending) {
            device->has_internally_synchronized_queues = (g_vkn_ext_dev_pending->internally_synchronized_queues != 0);
        }
"""

CREATE_DEV_OLD = "        device->device = device->physical_device.createDevice(device_create_info);\n"

CREATE_DEV_NEW = """        if (g_vkn_ext_dev_pending) {
            device->device = vk::Device(static_cast<VkDevice>(g_vkn_ext_dev_pending->device));
            device->external_device = true;
        } else {
            device->device = device->physical_device.createDevice(device_create_info);
        }
"""

COMPUTE_Q_OLD = (
    "        device->compute_queue = ggml_vk_create_queue(device, compute_queue_family_index, 0, "
    "{ vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer }, false);\n"
)

COMPUTE_Q_NEW = """        device->compute_queue = ggml_vk_create_queue(device, compute_queue_family_index, 0, { vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer }, false);
        if (g_vkn_ext_dev_pending && g_vkn_ext_dev_pending->external_compute_submit_mutex &&
            device->compute_queue && device->compute_queue->handle) {
            device->compute_queue->handle->device_submit_mutex =
                static_cast<std::mutex *>(g_vkn_ext_dev_pending->external_compute_submit_mutex);
        }
"""

TRANSFER_Q_OLD = (
    "            device->transfer_queue = ggml_vk_create_queue(device, transfer_queue_family_index, "
    "transfer_queue_index, { vk::PipelineStageFlagBits::eTransfer }, true);\n"
)

TRANSFER_Q_NEW = """            device->transfer_queue = ggml_vk_create_queue(device, transfer_queue_family_index, transfer_queue_index, { vk::PipelineStageFlagBits::eTransfer }, true);
            if (g_vkn_ext_dev_pending && g_vkn_ext_dev_pending->external_transfer_submit_mutex &&
                device->transfer_queue && device->transfer_queue->handle) {
                device->transfer_queue->handle->device_submit_mutex =
                    static_cast<std::mutex *>(g_vkn_ext_dev_pending->external_transfer_submit_mutex);
            }
"""

DESTRUCTOR_OLD = "    device.destroy();\n}\n"

DESTRUCTOR_NEW = """    if (!external_device) {
        device.destroy();
    }
}
"""

EXTERN_C_SNIPPET = """
extern "C" {

GGML_BACKEND_API void * ggml_backend_vk_get_raw_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer || !buffer->context) {
        return nullptr;
    }
    auto * bctx = static_cast<ggml_backend_vk_buffer_context *>(buffer->context);
    if (!bctx->dev_buffer) {
        return nullptr;
    }
    return static_cast<void *>(static_cast<VkBuffer>(bctx->dev_buffer->buffer));
}

GGML_BACKEND_API ggml_backend_buffer_t ggml_backend_vk_wrap_vma_buffer(
    ggml_backend_t backend,
    void * vk_buffer_raw,
    size_t size,
    uint32_t memory_property_flags,
    void * mapped_ptr,
    void (*destroy_cb)(void *),
    void * user_data
) {
    if (!backend || !ggml_backend_is_vk(backend) || !backend->context || !vk_buffer_raw || size == 0) {
        return nullptr;
    }
    auto * ctx = static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->device) {
        return nullptr;
    }
    vk_device dev = ctx->device;

    auto * raw_buf = new vk_buffer_struct();
    raw_buf->buffer = vk::Buffer(static_cast<VkBuffer>(vk_buffer_raw));
    raw_buf->device_memory = VK_NULL_HANDLE;
    raw_buf->memory_property_flags = vk::MemoryPropertyFlags(static_cast<VkMemoryPropertyFlags>(memory_property_flags));
    raw_buf->ptr = mapped_ptr;
    raw_buf->size = size;
    raw_buf->device = dev;
    if (dev->buffer_device_address) {
        const vk::BufferDeviceAddressInfo addressInfo(raw_buf->buffer);
        raw_buf->bda_addr = dev->device.getBufferAddress(addressInfo);
    }

    vk_buffer dev_buffer(raw_buf, [destroy_cb, user_data](vk_buffer_struct * p) {
        if (!p) {
            return;
        }
        if (p->device) {
            p->device->buffer_destroy_count.fetch_add(1, std::memory_order_release);
        }
        p->size = 0;
        p->buffer = VK_NULL_HANDLE;
        p->device_memory = VK_NULL_HANDLE;
        if (destroy_cb) {
            destroy_cb(user_data);
        }
        delete p;
    });

    if (dev->memory_logger) {
        dev->memory_logger->log_allocation(dev_buffer, size);
    }

    auto * bufctx = new ggml_backend_vk_buffer_context(dev, std::move(dev_buffer), dev->name);
    ggml_backend_buffer_t ret = ggml_backend_buffer_init(&dev->buffer_type, ggml_backend_vk_buffer_interface, bufctx, size);
    if (!ret) {
        delete bufctx;
        return nullptr;
    }
    return ret;
}

GGML_BACKEND_API int ggml_backend_vk_set_external_instance(const ggml_vk_external_instance_desc * desc) {
    if (!desc || desc->struct_size < sizeof(ggml_vk_external_instance_desc) ||
        !desc->instance || !desc->physical_device_indices || desc->physical_device_count == 0) {
        return -1;
    }
    if (vk_instance_initialized) {
        if (vk_instance.external_instance &&
            static_cast<VkInstance>(vk_instance.instance) == static_cast<VkInstance>(desc->instance)) {
            return 0;
        }
        return -2;
    }

    ggml_vk_default_dispatcher_instance.init(vkGetInstanceProcAddr);

    vk_instance.instance = vk::Instance(static_cast<VkInstance>(desc->instance));
    vk_instance.external_instance = true;
    vk_instance.debug_utils_support = (desc->debug_utils_enabled != 0);
    if (vk_instance.debug_utils_support) {
        vk_instance.pfn_vkSetDebugUtilsObjectNameEXT =
            desc->pfn_set_debug_name
                ? reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(desc->pfn_set_debug_name)
                : reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(vkGetInstanceProcAddr(vk_instance.instance, "vkSetDebugUtilsObjectNameEXT"));
        vk_instance.pfn_vkQueueBeginDebugUtilsLabelEXT =
            desc->pfn_queue_begin_label
                ? reinterpret_cast<PFN_vkQueueBeginDebugUtilsLabelEXT>(desc->pfn_queue_begin_label)
                : reinterpret_cast<PFN_vkQueueBeginDebugUtilsLabelEXT>(vkGetInstanceProcAddr(vk_instance.instance, "vkQueueBeginDebugUtilsLabelEXT"));
        vk_instance.pfn_vkQueueEndDebugUtilsLabelEXT =
            desc->pfn_queue_end_label
                ? reinterpret_cast<PFN_vkQueueEndDebugUtilsLabelEXT>(desc->pfn_queue_end_label)
                : reinterpret_cast<PFN_vkQueueEndDebugUtilsLabelEXT>(vkGetInstanceProcAddr(vk_instance.instance, "vkQueueEndDebugUtilsLabelEXT"));
        vk_instance.pfn_vkCmdBeginDebugUtilsLabelEXT =
            desc->pfn_cmd_begin_label
                ? reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(desc->pfn_cmd_begin_label)
                : reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(vkGetInstanceProcAddr(vk_instance.instance, "vkCmdBeginDebugUtilsLabelEXT"));
        vk_instance.pfn_vkCmdEndDebugUtilsLabelEXT =
            desc->pfn_cmd_end_label
                ? reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(desc->pfn_cmd_end_label)
                : reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(vkGetInstanceProcAddr(vk_instance.instance, "vkCmdEndDebugUtilsLabelEXT"));
        vk_instance.pfn_vkCmdInsertDebugUtilsLabelEXT =
            desc->pfn_cmd_insert_label
                ? reinterpret_cast<PFN_vkCmdInsertDebugUtilsLabelEXT>(desc->pfn_cmd_insert_label)
                : reinterpret_cast<PFN_vkCmdInsertDebugUtilsLabelEXT>(vkGetInstanceProcAddr(vk_instance.instance, "vkCmdInsertDebugUtilsLabelEXT"));
    } else {
        vk_instance.pfn_vkSetDebugUtilsObjectNameEXT = nullptr;
        vk_instance.pfn_vkQueueBeginDebugUtilsLabelEXT = nullptr;
        vk_instance.pfn_vkQueueEndDebugUtilsLabelEXT = nullptr;
        vk_instance.pfn_vkCmdBeginDebugUtilsLabelEXT = nullptr;
        vk_instance.pfn_vkCmdEndDebugUtilsLabelEXT = nullptr;
        vk_instance.pfn_vkCmdInsertDebugUtilsLabelEXT = nullptr;
    }

    vk_perf_logger_enabled = getenv("GGML_VK_PERF_LOGGER") != nullptr;
    vk_perf_logger_concurrent = getenv("GGML_VK_PERF_LOGGER_CONCURRENT") != nullptr;
    vk_enable_sync_logger = getenv("GGML_VK_SYNC_LOGGER") != nullptr;
    vk_memory_logger_enabled = getenv("GGML_VK_MEMORY_LOGGER") != nullptr;
    vk_instance.allreduce_disabled = getenv("GGML_VK_DISABLE_ALLREDUCE") != nullptr;
    const char * GGML_VK_PIPELINE_STATS = getenv("GGML_VK_PIPELINE_STATS");
    if (GGML_VK_PIPELINE_STATS != nullptr) {
        vk_pipeline_stats_filter = GGML_VK_PIPELINE_STATS;
    }
    const char * GGML_VK_PERF_LOGGER_FREQUENCY = getenv("GGML_VK_PERF_LOGGER_FREQUENCY");
    if (GGML_VK_PERF_LOGGER_FREQUENCY != nullptr) {
        vk_perf_logger_frequency = std::stoul(GGML_VK_PERF_LOGGER_FREQUENCY);
    }

    // Instance-level dispatcher init (keeps multi-GPU safe)
    VULKAN_HPP_DEFAULT_DISPATCHER.init(vk_instance.instance);

    vk_instance.device_indices.assign(
        desc->physical_device_indices,
        desc->physical_device_indices + desc->physical_device_count
    );
    vk_instance.device_supports_membudget.clear();
    vk_instance.device_host_buffer_import.clear();
    vk_instance.host_import_alignment = 0;
    vk_instance.host_import_failed = 0;
    vk_instance.multi_device = false;

    std::vector<vk::PhysicalDevice> devices = vk_instance.instance.enumeratePhysicalDevices();
    size_t host_buffer_import_count = 0;
    for (size_t i = 0; i < vk_instance.device_indices.size(); ++i) {
        if (vk_instance.device_indices[i] >= devices.size()) {
            vk_instance.device_indices.clear();
            vk_instance.device_supports_membudget.clear();
            vk_instance.device_host_buffer_import.clear();
            vk_instance.instance = VK_NULL_HANDLE;
            vk_instance.external_instance = false;
            return -3;
        }
        vk::PhysicalDevice vkdev = devices[vk_instance.device_indices[i]];
        std::vector<vk::ExtensionProperties> extensionprops = vkdev.enumerateDeviceExtensionProperties();

        bool membudget_supported = false;
        bool external_memory_host_supported = false;
        for (const auto & ext : extensionprops) {
            if (strcmp(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME, ext.extensionName) == 0) {
                membudget_supported = true;
            } else if (strcmp("VK_EXT_external_memory_host", ext.extensionName) == 0) {
                external_memory_host_supported = true;
            }
        }
        vk_instance.device_supports_membudget.push_back(membudget_supported);

        bool host_buffer_import = false;
        if (external_memory_host_supported) {
            vk::PhysicalDeviceProperties2 props2;
            vk::PhysicalDeviceDriverProperties driver_props;
            vk::PhysicalDeviceExternalMemoryHostPropertiesEXT ext_props;
            props2.pNext = &driver_props;
            driver_props.pNext = &ext_props;
            vkdev.getProperties2(&props2);
            host_buffer_import = ggml_vk_external_memory_host_usable(driver_props.driverID) &&
                                 ggml_vk_host_buffer_import_usable(props2.properties.vendorID);
            if (host_buffer_import) {
                vk_instance.host_import_alignment = std::max<size_t>(vk_instance.host_import_alignment, ext_props.minImportedHostPointerAlignment);
                host_buffer_import_count++;
            }
        }
        vk_instance.device_host_buffer_import.push_back(host_buffer_import);
    }
    vk_instance.multi_device = host_buffer_import_count > 1 && !vk_instance.device_host_buffer_import.empty() && vk_instance.device_host_buffer_import[0];

    vk_instance_initialized = true;
    return 0;
}

GGML_BACKEND_API ggml_backend_t ggml_backend_vk_init_external_device(const ggml_vk_external_device_desc * desc) {
    if (!desc || desc->struct_size < sizeof(ggml_vk_external_device_desc) ||
        !desc->device || !vk_instance_initialized || desc->device_idx >= vk_instance.device_indices.size()) {
        return nullptr;
    }

    struct PendingGuard {
        ~PendingGuard() { g_vkn_ext_dev_pending = nullptr; }
    } guard;
    g_vkn_ext_dev_pending = desc;

    try {
        return ggml_backend_vk_init(desc->device_idx);
    } catch (const std::exception &) {
        return nullptr;
    } catch (...) {
        return nullptr;
    }
}

GGML_BACKEND_API void ggml_backend_vk_release_device(size_t dev_idx) {
    if (dev_idx >= GGML_VK_MAX_DEVICES) {
        return;
    }
    vk_device dev = std::move(vk_instance.devices[dev_idx]);
    if (!dev) {
        return;
    }
    // Break all 3 shared_ptr<vk_device_struct> self-reference cycles so ~vk_device_struct()
    // runs deterministically now and destroys ggml pipelines/pools/fences/dsl before vkDestroyDevice.
    if (dev->buffer_type.context) {
        auto * bc = static_cast<ggml_backend_vk_buffer_type_context *>(dev->buffer_type.context);
        dev->buffer_type.context = nullptr;
        delete bc;
    }
    ggml_vk_destroy_buffer(dev->sync_staging);
    ggml_vk_destroy_buffer(dev->iq_grid_buf);
    dev.reset();
}

GGML_BACKEND_API void ggml_backend_vk_reset_external_instance(void) {
    for (size_t i = 0; i < GGML_VK_MAX_DEVICES; ++i) {
        ggml_backend_vk_release_device(i);
    }
    vk_instance.device_indices.clear();
    vk_instance.device_supports_membudget.clear();
    vk_instance.device_host_buffer_import.clear();
    {
        std::unique_lock<std::shared_mutex> guard(vk_instance.host_allocations_mutex);
        vk_instance.host_allocations.clear();
    }
    vk_instance.host_import_alignment = 0;
    vk_instance.host_import_failed = 0;
    vk_instance.multi_device = false;
    vk_instance.debug_utils_support = false;
    vk_instance.pfn_vkSetDebugUtilsObjectNameEXT = nullptr;
    vk_instance.pfn_vkQueueBeginDebugUtilsLabelEXT = nullptr;
    vk_instance.pfn_vkQueueEndDebugUtilsLabelEXT = nullptr;
    vk_instance.pfn_vkCmdBeginDebugUtilsLabelEXT = nullptr;
    vk_instance.pfn_vkCmdEndDebugUtilsLabelEXT = nullptr;
    vk_instance.pfn_vkCmdInsertDebugUtilsLabelEXT = nullptr;
    vk_instance.instance = VK_NULL_HANDLE;
    vk_instance.external_instance = false;
    vk_instance_initialized = false;
}

} // extern "C"
"""


IQ_GRID_RELEASE = "    ggml_vk_destroy_buffer(dev->iq_grid_buf);\n"


def patch_cpp(path: Path, has_iq_grid_buf: bool) -> bool:
    text = path.read_text(encoding="utf-8")
    if PATCH_MARKER in text:
        return False

    # Older llama.cpp revisions predate vk_device_struct::iq_grid_buf; only release it when present.
    extern_c = EXTERN_C_SNIPPET if has_iq_grid_buf else EXTERN_C_SNIPPET.replace(IQ_GRID_RELEASE, "")

    text = _replace_once(text, "vk_instance_t vk_instance;\n", EXTERNAL_DESCS_SNIPPET, "vk_instance declaration", path)
    text = _replace_once(text, EXT_PROPS_OLD, EXT_PROPS_NEW, "enumerateDeviceExtensionProperties in ggml_vk_get_device", path)
    text = _replace_once(text, QUEUE_SELECT_OLD, QUEUE_SELECT_NEW, "queue selection in ggml_vk_get_device", path)
    text = _replace_once(text, INTERNALLY_SYNC_OLD, INTERNALLY_SYNC_NEW, "internally_synchronized_queues check", path)
    text = _replace_once(text, CREATE_DEV_OLD, CREATE_DEV_NEW, "physical_device.createDevice", path)
    text = _replace_once(text, COMPUTE_Q_OLD, COMPUTE_Q_NEW, "compute_queue creation", path)
    text = _replace_once(text, TRANSFER_Q_OLD, TRANSFER_Q_NEW, "transfer_queue creation", path)
    text = _replace_once(text, DESTRUCTOR_OLD, DESTRUCTOR_NEW, "vk_device_struct destructor", path)
    text = text.rstrip() + "\n" + extern_c

    path.write_text(text, encoding="utf-8")
    return True


def main() -> int:
    if not TARGET_TYPES.is_file() or not TARGET_CPP.is_file():
        print(f"Error: {GGML_VK_DIR} files not found. Run `pixi run setup` first.", file=sys.stderr)
        return 1

    has_iq_grid_buf = "iq_grid_buf" in TARGET_TYPES.read_text(encoding="utf-8")
    changed_types = patch_types_header(TARGET_TYPES)
    changed_cpp = patch_cpp(TARGET_CPP, has_iq_grid_buf)

    if not changed_types and not changed_cpp:
        print(f"ggml-vulkan already patched ({PATCH_MARKER} present).")
        return 0

    print(f"Patched {TARGET_TYPES} and {TARGET_CPP} with Path B external Vulkan ownership ABI.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

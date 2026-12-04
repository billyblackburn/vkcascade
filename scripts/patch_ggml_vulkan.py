#!/usr/bin/env python3
"""Idempotently append the 4 zero-copy Vulkan interop C accessors to ggml-vulkan.cpp.

Run automatically by `pixi run setup` and `pixi run update-deps` so fresh clones
and upstream `llama.cpp` updates always expose `VkDevice`, compute queue family,
raw `VkBuffer`, and queue submission to `vknumpy` / `vkshader`.
"""

from __future__ import annotations

from pathlib import Path
import sys

TARGET = Path(__file__).resolve().parent.parent / "third_party/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp"
MARKER = "ggml_backend_vk_get_raw_device"
MARKER_V2 = "ggml_backend_vk_wrap_vma_buffer"

SNIPPET = """
extern "C" {

GGML_BACKEND_API void * ggml_backend_vk_get_raw_device(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_vk(backend) || !backend->context) {
        return nullptr;
    }
    auto * ctx = static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->device) {
        return nullptr;
    }
    return static_cast<void *>(static_cast<VkDevice>(ctx->device->device));
}

GGML_BACKEND_API uint32_t ggml_backend_vk_get_compute_queue_family(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_vk(backend) || !backend->context) {
        return UINT32_MAX;
    }
    auto * ctx = static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->device || !ctx->device->compute_queue) {
        return UINT32_MAX;
    }
    return ctx->device->compute_queue->queue_family_index;
}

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

GGML_BACKEND_API int ggml_backend_vk_submit_compute_cmd(ggml_backend_t backend, void * cmd_buf, void * fence) {
    if (!backend || !ggml_backend_is_vk(backend) || !backend->context || !cmd_buf || !fence) {
        return -1;
    }
    auto * ctx = static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->device || !ctx->device->compute_queue || !ctx->device->compute_queue->handle) {
        return -1;
    }
    vk::CommandBuffer cb(static_cast<VkCommandBuffer>(cmd_buf));
    vk::Fence fn(static_cast<VkFence>(fence));
    vk::SubmitInfo si(0, nullptr, nullptr, 1, &cb, 0, nullptr);
    ctx->device->compute_queue->handle->submit(si, fn);
    return 0;
}

} // extern "C"
"""

SNIPPET_V2 = """
extern "C" {

GGML_BACKEND_API void * ggml_backend_vk_get_raw_instance(void) {
    ggml_vk_instance_init();
    return static_cast<void *>(static_cast<VkInstance>(vk_instance.instance));
}

GGML_BACKEND_API void * ggml_backend_vk_get_raw_physical_device(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_vk(backend) || !backend->context) {
        return nullptr;
    }
    auto * ctx = static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->device) {
        return nullptr;
    }
    return static_cast<void *>(static_cast<VkPhysicalDevice>(ctx->device->physical_device));
}

GGML_BACKEND_API int ggml_backend_vk_get_device_alloc_flags(
    ggml_backend_t backend,
    int * out_uma,
    int * out_rebar,
    int * out_bda,
    int * out_prefer_host,
    int * out_disable_hvv,
    int * out_allow_sysmem,
    uint64_t * out_max_buffer_size,
    int * out_coopmat_enabled,
    int * out_int_dot_enabled
) {
    if (!backend || !ggml_backend_is_vk(backend) || !backend->context) {
        return -1;
    }
    auto * ctx = static_cast<ggml_backend_vk_context *>(backend->context);
    if (!ctx->device) {
        return -1;
    }
    const vk_device & dev = ctx->device;
    if (out_uma)             *out_uma             = dev->uma ? 1 : 0;
    if (out_rebar)           *out_rebar           = dev->rebar ? 1 : 0;
    if (out_bda)             *out_bda             = dev->buffer_device_address ? 1 : 0;
    if (out_prefer_host)     *out_prefer_host     = dev->prefer_host_memory ? 1 : 0;
    if (out_disable_hvv)     *out_disable_hvv     = dev->disable_host_visible_vidmem ? 1 : 0;
    if (out_allow_sysmem)    *out_allow_sysmem    = dev->allow_sysmem_fallback ? 1 : 0;
    if (out_max_buffer_size) *out_max_buffer_size = dev->max_buffer_size;
    if (out_coopmat_enabled) *out_coopmat_enabled = (dev->coopmat_support || dev->coopmat2) ? 1 : 0;
    if (out_int_dot_enabled) *out_int_dot_enabled = dev->integer_dot_product ? 1 : 0;
    return 0;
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

} // extern "C"
"""


def main() -> int:
    if not TARGET.is_file():
        print(f"Error: {TARGET} not found. Run `pixi run setup` first.", file=sys.stderr)
        return 1

    text = TARGET.read_text(encoding="utf-8")
    changed = False
    if MARKER not in text:
        text = text.rstrip() + "\n" + SNIPPET
        changed = True
    if MARKER_V2 not in text:
        text = text.rstrip() + "\n" + SNIPPET_V2
        changed = True

    if not changed:
        print(f"ggml-vulkan.cpp already patched ({MARKER} and {MARKER_V2} present).")
        return 0

    TARGET.write_text(text, encoding="utf-8")
    print(f"Patched {TARGET} with vkdata zero-copy Vulkan + VMA interop accessors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#include "vknumpy_context.h"
#include "vknumpy_ggml.h"
#include "vknumpy_vma.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-vulkan.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#if defined(_WIN32)
#include <malloc.h>
#else
#include <cstdlib>
#endif
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

extern "C" void ggml_backend_vk_release_device(size_t dev_idx);
ggml_backend_t vkn_internal_get_backend();

struct VknBuffer {
    ggml_backend_buffer_t buf;
    size_t size;
    /* Host pointer when the allocation is CPU-addressable (UMA / ReBAR / imported),
     * NULL when the memory lives only on the device. */
    void* host = nullptr;
};

struct VknGraph {
    ggml_context*              ctx      = nullptr;
    ggml_gallocr_t             galloc   = nullptr;
    ggml_cgraph*               gf       = nullptr;
    std::vector<ggml_tensor*>  nodes;
    bool                       compiled = false;
};

namespace {

std::mutex g_mutex;
std::atomic<uint64_t> g_ggml_submit_epoch{0};
ggml_backend_t g_backend = nullptr;
ggml_backend_buffer_type_t g_buft = nullptr;
ggml_gallocr_t g_galloc = nullptr;
bool g_is_vulkan = false;
bool g_init_failed = false;
int g_selected_device = 0;
std::string g_device_name = "uninitialized";
std::string g_last_error;
std::unordered_set<VknBuffer*> g_live_buffers;
std::unordered_set<VknGraph*> g_live_graphs;

const char* const k_no_gpu_error =
    "No Vulkan GPU available on this machine. "
    "vkcascade is built for Vulkan 1.3+ GPUs (AMD, Intel, NVIDIA, Apple MoltenVK) "
    "and is not meant to run on CPU.";

void set_error(const std::string& msg) {
    g_last_error = msg;
}

ggml_type to_ggml_type(int dtype) {
    switch (dtype) {
        case VKN_DTYPE_F32: return GGML_TYPE_F32;
        case VKN_DTYPE_F16: return GGML_TYPE_F16;
        case VKN_DTYPE_I32: return GGML_TYPE_I32;
        default:            return GGML_TYPE_F32;
    }
}

void bind_tensor(ggml_tensor* t, const VknBuffer* buf, size_t offset) {
    t->buffer = buf->buf;
    t->data   = static_cast<char*>(ggml_backend_buffer_get_base(buf->buf)) + offset;
    ggml_backend_buffer_init_tensor(buf->buf, t);
}

void np_shape_to_ggml_ne(const int64_t* shape, int ndim, int64_t ne[4]) {
    ne[0] = 1;
    ne[1] = 1;
    ne[2] = 1;
    ne[3] = 1;
    for (int i = 0; i < ndim; ++i) {
        ne[ndim - 1 - i] = shape[i];
    }
}

ggml_context* make_graph_ctx() {
    size_t mem_size = ggml_tensor_overhead() * 64 + ggml_graph_overhead();
    ggml_init_params params = {
        /* .mem_size   = */ mem_size,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    return ggml_init(params);
}

extern "C" int vkn_internal_flush_spv_gmutex_held(void);

int run_graph(ggml_context* ctx, ggml_tensor* output_node) {
    vkn_internal_flush_spv_gmutex_held();
    vkn_internal_transfer_wait_all_unlocked();
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, output_node);

    if (!ggml_gallocr_alloc_graph(g_galloc, gf)) {
        set_error("ggml_gallocr_alloc_graph failed");
        return -1;
    }

    ggml_status status = ggml_backend_graph_compute(g_backend, gf);
    g_ggml_submit_epoch.fetch_add(1, std::memory_order_release);
    if (status != GGML_STATUS_SUCCESS) {
        set_error("ggml_backend_graph_compute failed");
        return -2;
    }
    return 0;
}

int ensure_init_locked() {
    if (g_backend != nullptr) {
        return 0;
    }
    if (g_init_failed) {
        return -1;
    }

    std::string err;
    if (vkn_ctx_ensure_instance(err) != 0) {
        g_init_failed = true;
        set_error(err.empty() ? std::string(k_no_gpu_error) : err);
        return -1;
    }

    ggml_backend_t backend = nullptr;
    if (vkn_ctx_init_device(static_cast<uint32_t>(g_selected_device), &backend, err) != 0 || !backend) {
        g_init_failed = true;
        set_error(err.empty() ? std::string(k_no_gpu_error) : err);
        return -1;
    }

    g_backend = backend;
    g_is_vulkan = true;
    const char* dname = vkn_ctx_device_name(static_cast<uint32_t>(g_selected_device));
    g_device_name = (dname && dname[0]) ? std::string(dname) : ("Vulkan GPU " + std::to_string(g_selected_device));

    g_buft = ggml_backend_get_default_buffer_type(g_backend);
    g_galloc = ggml_gallocr_new(g_buft);
    if (g_galloc == nullptr) {
        set_error("Failed to create ggml_gallocr");
        return -1;
    }
    vkn_vma_init(g_backend);
    return 0;
}

void teardown_device_locked(bool destroy_instance) {
    // 1. Flush & idle all GPU work
    vkn_internal_flush_spv_gmutex_held();
    vkn_internal_transfer_wait_all_unlocked();
    if (g_backend) {
        ggml_backend_synchronize(g_backend);
    }
    vkn_ctx_device_wait_idle();

    // 2. Tear down downstream libraries (vkshader, vkspatial) in reverse hook registration order
    vkn_ctx_run_shutdown_hooks();

    // 3. Tear down vknumpy direct/SPIR-V pipelines, pools, & transfer runtime before freeing buffers/VMA
    vkn_direct_shutdown();
    vkn_transfer_shutdown();

    // 4. Free live VknGraphs, VknBuffers, & g_galloc BEFORE vkn_vma_shutdown
    for (VknGraph* g : g_live_graphs) {
        if (g) {
            if (g->galloc) {
                ggml_gallocr_free(g->galloc);
                g->galloc = nullptr;
            }
            if (g->ctx) {
                ggml_free(g->ctx);
                g->ctx = nullptr;
            }
            g->gf = nullptr;
            g->nodes.clear();
            g->compiled = false;
        }
    }
    g_live_graphs.clear();

    for (VknBuffer* b : g_live_buffers) {
        if (b && b->buf) {
            ggml_backend_buffer_free(b->buf);
            b->buf = nullptr;
        }
    }
    g_live_buffers.clear();

    if (g_galloc) {
        ggml_gallocr_free(g_galloc);
        g_galloc = nullptr;
    }

    // 5. Destroy VMA allocator (all VMA allocations are now freed)
    vkn_vma_shutdown();

    // 6. Release ggml-vulkan backend & vk_device_struct (breaks all shared_ptr cycles before vkDestroyDevice)
    if (g_backend) {
        ggml_backend_free(g_backend);
        g_backend = nullptr;
    }
    if (vkn_ctx_device() != VK_NULL_HANDLE) {
        ggml_backend_vk_release_device(static_cast<size_t>(vkn_ctx_active_device_index()));
    }
    g_buft = nullptr;

    // 7. Reset cached capability probe
    vkn_caps_reset();

    // 8. Destroy VkDevice owned by VknContext
    vkn_ctx_destroy_device();

    // 9. Optionally reset ggml external instance & destroy VkInstance
    if (destroy_instance) {
        vkn_ctx_destroy_instance();
    }

    g_is_vulkan = false;
    g_init_failed = false;
    g_device_name = "uninitialized";
}

} // namespace

extern "C" {

int vkn_init(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return ensure_init_locked();
}

void vkn_shutdown(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    teardown_device_locked(true);
}

int vkn_is_vulkan(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    ensure_init_locked();
    return g_is_vulkan ? 1 : 0;
}

const char* vkn_device_name(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    ensure_init_locked();
    return g_device_name.c_str();
}

size_t vkn_device_free_memory(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    ensure_init_locked();
    if (!g_is_vulkan) return 0;
    size_t free_mem = 0, total_mem = 0;
    vkn_ctx_query_device_memory(static_cast<uint32_t>(g_selected_device), &free_mem, &total_mem);
    return free_mem;
}

size_t vkn_device_total_memory(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    ensure_init_locked();
    if (!g_is_vulkan) return 0;
    size_t free_mem = 0, total_mem = 0;
    vkn_ctx_query_device_memory(static_cast<uint32_t>(g_selected_device), &free_mem, &total_mem);
    return total_mem;
}

const char* vkn_last_error(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_last_error.c_str();
}

int vkn_device_count(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::string err;
    int cnt = vkn_ctx_device_count(err);
    if (cnt <= 0 && !err.empty()) {
        set_error(err);
    }
    return cnt;
}

int vkn_list_device_info(VknDeviceSummary* out_list, int max_count) {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::string err;
    int rc = vkn_ctx_list_devices(out_list, max_count, g_selected_device, g_backend != nullptr, err);
    if (rc < 0 && !err.empty()) {
        set_error(err);
    }
    return rc;
}

int vkn_get_device(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_selected_device;
}

int vkn_set_device(int device_idx) {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::string err;
    int cnt = vkn_ctx_device_count(err);
    if (cnt <= 0) {
        if (!err.empty()) set_error(err);
        return -1;
    }
    if (device_idx < 0 || device_idx >= cnt) {
        set_error("Vulkan device index " + std::to_string(device_idx) +
                  " out of range (0.." + std::to_string(cnt - 1) + ")");
        return -1;
    }
    if (g_backend == nullptr) {
        g_selected_device = device_idx;
        g_init_failed = false;
        return 0;
    }
    if (device_idx == g_selected_device) {
        return 0;
    }
    vkn_internal_flush_spv_gmutex_held();
    vkn_internal_transfer_wait_all_unlocked();
    if (!g_live_buffers.empty() || !g_live_graphs.empty()) {
        set_error(
            "Cannot switch Vulkan device while " + std::to_string(g_live_buffers.size()) +
            " live buffer(s) and " + std::to_string(g_live_graphs.size()) +
            " graph(s) remain allocated on device " + std::to_string(g_selected_device) +
            ". Delete GPU arrays/graphs and call vknumpy.empty_cache() first."
        );
        return -2;
    }
    teardown_device_locked(false);
    g_selected_device = device_idx;
    g_init_failed = false;
    return ensure_init_locked();
}

VknBuffer* vkn_buf_alloc(size_t nbytes) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return nullptr;

    // ggml-vulkan requires non-zero allocation size; align minimum to 64 bytes
    size_t alloc_size = nbytes > 0 ? nbytes : 64;
    ggml_backend_buffer_t buf = nullptr;
    void* host_ptr = nullptr;
    std::string vma_err;
    if (vkn_vma_is_active()) {
        buf = vkn_vma_alloc_buffer(alloc_size, vma_err, &host_ptr);
    } else {
        buf = ggml_backend_buft_alloc_buffer(g_buft, alloc_size);
    }
    if (!buf) {
        set_error(vma_err.empty() ? "ggml_backend_buft_alloc_buffer failed" : vma_err);
        return nullptr;
    }
    auto* handle = new VknBuffer{buf, nbytes, host_ptr};
    g_live_buffers.insert(handle);
    return handle;
}

/* Host-visible allocations (UMA iGPUs, ReBAR, imported host memory) can be read and
 * written by the CPU without a copy. Everything else returns NULL. */
void* vkn_buf_host_ptr(const VknBuffer* buf, size_t offset) {
    if (!buf || !buf->host || offset > buf->size) return nullptr;
    return static_cast<char*>(buf->host) + offset;
}

int vkn_buf_is_host_visible(const VknBuffer* buf) {
    return (buf && buf->host) ? 1 : 0;
}

/* Minimum alignment the driver accepts for VK_EXT_external_memory_host imports.
 * Probed once by asking ggml to import page-aligned scratch memory; 0 means the
 * device cannot import host memory at all. */
size_t vkn_buf_host_import_alignment(void) {
    static std::atomic<size_t> cached{SIZE_MAX};
    static std::atomic<int> cached_device{-1};
    size_t known = cached.load(std::memory_order_acquire);
    if (known != SIZE_MAX && cached_device.load(std::memory_order_acquire) == g_selected_device) {
        return known;
    }

    size_t result = 0;
    ggml_backend_t backend = vkn_internal_get_backend();
    if (backend && ggml_backend_is_vk(backend)) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        const size_t probe_bytes = 64 * 1024;
        void* probe = nullptr;
#if defined(_WIN32)
        probe = _aligned_malloc(probe_bytes, probe_bytes);
#else
        if (posix_memalign(&probe, probe_bytes, probe_bytes) != 0) probe = nullptr;
#endif
        if (probe) {
            /* Smallest accepted alignment wins: the driver rejects anything below
             * minImportedHostPointerAlignment, and ggml rejects non-multiples. */
            for (size_t candidate : {size_t(64), size_t(256), size_t(1024), size_t(4096), size_t(65536)}) {
                ggml_backend_buffer_t b = ggml_backend_dev_buffer_from_host_ptr(dev, probe, candidate, candidate);
                if (b) {
                    ggml_backend_buffer_free(b);
                    result = candidate;
                    break;
                }
            }
#if defined(_WIN32)
            _aligned_free(probe);
#else
            free(probe);
#endif
        }
    }
    /* Only remember a positive answer: a probe made before the backend exists
     * should be retried rather than cached as "unsupported". */
    if (result != 0) {
        cached.store(result, std::memory_order_release);
        cached_device.store(g_selected_device, std::memory_order_release);
    }
    return result;
}

/* Wrap caller-owned host memory as a GPU buffer (no copy). The caller keeps
 * ownership of the memory and must keep it alive for the buffer's lifetime. */
VknBuffer* vkn_buf_from_host(void* ptr, size_t nbytes) {
    if (!ptr || nbytes == 0) return nullptr;
    ggml_backend_t backend = vkn_internal_get_backend();
    if (!backend || !ggml_backend_is_vk(backend)) return nullptr;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, ptr, nbytes, nbytes);
    if (!buf) return nullptr;

    std::lock_guard<std::mutex> lock(g_mutex);
    auto* handle = new VknBuffer{buf, nbytes, ptr};
    g_live_buffers.insert(handle);
    return handle;
}

int vkn_internal_defer_free_if_batching(VknBuffer* buf);

void vkn_internal_free_buffer_unlocked(VknBuffer* buf) {
    if (!buf) return;
    g_live_buffers.erase(buf);
    if (buf->buf) {
        ggml_backend_buffer_free(buf->buf);
        buf->buf = nullptr;
    }
    delete buf;
}

void vkn_internal_free_buffer_now(VknBuffer* buf) {
    if (!buf) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    vkn_internal_free_buffer_unlocked(buf);
}

void vkn_buf_free(VknBuffer* buf) {
    if (!buf) return;
    if (vkn_internal_defer_free_if_batching(buf)) {
        return;
    }
    vkn_internal_free_buffer_now(buf);
}

size_t vkn_buf_size(const VknBuffer* buf) {
    return buf ? buf->size : 0;
}

int vkn_buf_upload(VknBuffer* buf, size_t offset, const void* src, size_t nbytes) {
    if (!buf || (!src && nbytes > 0)) return -1;
    if (nbytes == 0) return 0;
    vkn_spv_flush();
    vkn_internal_transfer_wait_all_unlocked();
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<int64_t>(nbytes));
    bind_tensor(t, buf, offset);
    ggml_backend_tensor_set(t, src, 0, nbytes);
    g_ggml_submit_epoch.fetch_add(1, std::memory_order_release);
    ggml_free(ctx);
    return 0;
}

int vkn_buf_download(const VknBuffer* buf, size_t offset, void* dst, size_t nbytes) {
    if (!buf || (!dst && nbytes > 0)) return -1;
    if (nbytes == 0) return 0;
    vkn_spv_flush();
    vkn_internal_transfer_wait_all_unlocked();
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<int64_t>(nbytes));
    bind_tensor(t, buf, offset);
    ggml_backend_tensor_get(t, dst, 0, nbytes);
    g_ggml_submit_epoch.fetch_add(1, std::memory_order_release);
    ggml_free(ctx);
    return 0;
}

int vkn_buf_copy(const VknBuffer* src, size_t src_off, VknBuffer* dst, size_t dst_off, size_t nbytes) {
    if (!src || !dst) return -1;
    if (nbytes == 0) return 0;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    // Fast GPU-to-GPU copy when size is a multiple of 4 bytes using ggml_cpy
    if (nbytes % 4 == 0) {
        ggml_context* ctx = make_graph_ctx();
        int64_t n_f32 = static_cast<int64_t>(nbytes / 4);
        ggml_tensor* s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_f32);
        ggml_tensor* d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_f32);
        bind_tensor(s, src, src_off);
        bind_tensor(d, dst, dst_off);
        ggml_tensor* res = ggml_cpy(ctx, s, d);
        int rc = run_graph(ctx, res);
        ggml_free(ctx);
        return rc;
    }

    // General byte-level fallback via ggml_backend_tensor_copy
    vkn_internal_flush_spv_gmutex_held();
    vkn_internal_transfer_wait_all_unlocked();
    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* s = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<int64_t>(nbytes));
    ggml_tensor* d = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<int64_t>(nbytes));
    bind_tensor(s, src, src_off);
    bind_tensor(d, dst, dst_off);
    ggml_backend_tensor_copy(s, d);
    g_ggml_submit_epoch.fetch_add(1, std::memory_order_release);
    ggml_free(ctx);
    return 0;
}

int vkn_matmul(
    const VknBuffer* a, size_t a_off, const int64_t* a_shape, int a_ndim,
    const VknBuffer* b, size_t b_off, const int64_t* b_shape, int b_ndim,
    int b_transposed,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !b || !out || a_ndim < 2 || a_ndim > 4 || b_ndim < 2 || b_ndim > 4) {
        set_error("vkn_matmul: invalid arguments or ndim (must be 2..4)");
        return -1;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    int64_t a_ne[4], b_ne[4];
    np_shape_to_ggml_ne(a_shape, a_ndim, a_ne);
    np_shape_to_ggml_ne(b_shape, b_ndim, b_ne);

    // a_shape is (..., M, K) -> a_ne = [K, M, a_b2, a_b3]
    // If b_transposed == 0: b_shape is (..., K, N) -> b_ne = [N, K, b_b2, b_b3]
    // If b_transposed == 1: b_shape is (..., N, K) -> b_ne = [K, N, b_b2, b_b3]
    int64_t K = a_ne[0];
    int64_t M = a_ne[1];
    int64_t N = b_transposed ? b_ne[1] : b_ne[0];
    int64_t b_K = b_transposed ? b_ne[0] : b_ne[1];

    if (K != b_K) {
        set_error("vkn_matmul: inner dimension mismatch");
        return -1;
    }

    int64_t out_b2 = (a_ne[2] > b_ne[2]) ? a_ne[2] : b_ne[2];
    int64_t out_b3 = (a_ne[3] > b_ne[3]) ? a_ne[3] : b_ne[3];

    if ((a_ne[2] != out_b2 && a_ne[2] != 1) || (b_ne[2] != out_b2 && b_ne[2] != 1) ||
        (a_ne[3] != out_b3 && a_ne[3] != 1) || (b_ne[3] != out_b3 && b_ne[3] != 1)) {
        set_error("vkn_matmul: incompatible batch dimensions");
        return -1;
    }

    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_4d(ctx, gtype, a_ne[0], a_ne[1], a_ne[2], a_ne[3]);
    ggml_tensor* tb = ggml_new_tensor_4d(ctx, gtype, b_ne[0], b_ne[1], b_ne[2], b_ne[3]);
    bind_tensor(ta, a, a_off);
    bind_tensor(tb, b, b_off);

    // ggml_mul_mat(ctx, src0=tb_T, src1=ta) requires:
    //   src0: [K, N, b_b2, b_b3]
    //   src1: [K, M, out_b2, out_b3]  (src1->ne[2] % src0->ne[2] == 0)
    //   result: [N, M, out_b2, out_b3] (F32)
    ggml_tensor* src0 = tb;
    if (!b_transposed) {
        src0 = ggml_cont(ctx, ggml_transpose(ctx, tb));
    }

    ggml_tensor* src1 = ta;
    if (a_ne[2] != out_b2 || a_ne[3] != out_b3) {
        ggml_tensor* tmpl = ggml_new_tensor_4d(ctx, gtype, K, M, out_b2, out_b3);
        src1 = ggml_repeat(ctx, ta, tmpl);
    }

    // ggml_mul_mat expects src1 to be F32 when src0 is F16 (or both F32)
    if (src1->type != GGML_TYPE_F32) {
        ggml_tensor* src1_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3]);
        src1 = ggml_cpy(ctx, src1, src1_f32);
    }

    ggml_tensor* mm = ggml_mul_mat(ctx, src0, src1);
    if (gtype == GGML_TYPE_F32) {
        ggml_prec_set_acc(mm, GGML_PREC_F32);
        ggml_prec_set_src(mm, GGML_PREC_F32, 0);
        ggml_prec_set_src(mm, GGML_PREC_F32, 1);
    }
    ggml_tensor* final_node = mm;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(mm, out, out_off);
    } else {
        ggml_tensor* out_t = ggml_new_tensor_4d(ctx, gtype, N, M, out_b2, out_b3);
        bind_tensor(out_t, out, out_off);
        final_node = ggml_cpy(ctx, mm, out_t);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_dot_1d(
    const VknBuffer* a, size_t a_off,
    const VknBuffer* b, size_t b_off,
    int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    int64_t shape[2] = {1, n};
    // a is (1, n), b is (1, n) treated as b_transposed=1 -> (1, 1)
    return vkn_matmul(a, a_off, shape, 2, b, b_off, shape, 2, 1, out, out_off, dtype);
}

int vkn_outer(
    const VknBuffer* a, size_t a_off, int64_t m,
    const VknBuffer* b, size_t b_off, int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    int64_t a_shape[2] = {m, 1};
    int64_t b_shape[2] = {n, 1};
    // a is (m, 1), b is (n, 1) with b_transposed=1 -> a @ b.T = (m, n)
    return vkn_matmul(a, a_off, a_shape, 2, b, b_off, b_shape, 2, 1, out, out_off, dtype);
}

int vkn_binary_op(
    int op,
    const VknBuffer* a, size_t a_off, const int64_t* a_shape,
    const VknBuffer* b, size_t b_off, const int64_t* b_shape,
    VknBuffer* out, size_t out_off, const int64_t* out_shape,
    int ndim,
    int dtype
) {
    if (!a || !b || !out || ndim < 1 || ndim > 4) {
        set_error("vkn_binary_op: invalid arguments or ndim (must be 1..4)");
        return -1;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    int64_t a_ne[4], b_ne[4], o_ne[4];
    np_shape_to_ggml_ne(a_shape, ndim, a_ne);
    np_shape_to_ggml_ne(b_shape, ndim, b_ne);
    np_shape_to_ggml_ne(out_shape, ndim, o_ne);

    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_4d(ctx, gtype, a_ne[0], a_ne[1], a_ne[2], a_ne[3]);
    ggml_tensor* tb = ggml_new_tensor_4d(ctx, gtype, b_ne[0], b_ne[1], b_ne[2], b_ne[3]);
    bind_tensor(ta, a, a_off);
    bind_tensor(tb, b, b_off);

    // Promote F16 -> F32 for full Vulkan op coverage, then cast back
    ggml_tensor* sa = ta;
    ggml_tensor* sb = tb;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a_ne[0], a_ne[1], a_ne[2], a_ne[3]);
        ggml_tensor* sb_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, b_ne[0], b_ne[1], b_ne[2], b_ne[3]);
        sa = ggml_cpy(ctx, ta, sa_f32);
        sb = ggml_cpy(ctx, tb, sb_f32);
    }

    // ggml binary ops require src0 to match output shape
    bool a_needs_repeat = (a_ne[0] != o_ne[0] || a_ne[1] != o_ne[1] || a_ne[2] != o_ne[2] || a_ne[3] != o_ne[3]);
    if (a_needs_repeat) {
        ggml_tensor* tmpl = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, o_ne[0], o_ne[1], o_ne[2], o_ne[3]);
        sa = ggml_repeat(ctx, sa, tmpl);
    }

    ggml_tensor* res = nullptr;
    switch (op) {
        case VKN_BIN_ADD: res = ggml_add(ctx, sa, sb); break;
        case VKN_BIN_SUB: res = ggml_sub(ctx, sa, sb); break;
        case VKN_BIN_MUL: res = ggml_mul(ctx, sa, sb); break;
        case VKN_BIN_DIV: res = ggml_div(ctx, sa, sb); break;
        case VKN_BIN_MAX: {
            ggml_tensor* sum  = ggml_add(ctx, sa, sb);
            ggml_tensor* adif = ggml_abs(ctx, ggml_sub(ctx, sa, sb));
            res = ggml_scale(ctx, ggml_add(ctx, sum, adif), 0.5f);
            break;
        }
        case VKN_BIN_MIN: {
            ggml_tensor* sum  = ggml_add(ctx, sa, sb);
            ggml_tensor* adif = ggml_abs(ctx, ggml_sub(ctx, sa, sb));
            res = ggml_scale(ctx, ggml_sub(ctx, sum, adif), 0.5f);
            break;
        }
        case VKN_BIN_GT: {
            ggml_tensor* diff = ggml_sub(ctx, sa, sb);
            res = ggml_step(ctx, diff);
            break;
        }
        case VKN_BIN_LT: {
            ggml_tensor* ndiff = ggml_neg(ctx, ggml_sub(ctx, sa, sb));
            res = ggml_step(ctx, ndiff);
            break;
        }
        case VKN_BIN_GE: {
            ggml_tensor* ndiff = ggml_neg(ctx, ggml_sub(ctx, sa, sb));
            res = ggml_scale_bias(ctx, ggml_step(ctx, ndiff), -1.0f, 1.0f);
            break;
        }
        case VKN_BIN_LE: {
            ggml_tensor* diff = ggml_sub(ctx, sa, sb);
            res = ggml_scale_bias(ctx, ggml_step(ctx, diff), -1.0f, 1.0f);
            break;
        }
        case VKN_BIN_EQ: {
            ggml_tensor* adif = ggml_abs(ctx, ggml_sub(ctx, sa, sb));
            res = ggml_scale_bias(ctx, ggml_step(ctx, adif), -1.0f, 1.0f);
            break;
        }
        case VKN_BIN_NE: {
            ggml_tensor* adif = ggml_abs(ctx, ggml_sub(ctx, sa, sb));
            res = ggml_step(ctx, adif);
            break;
        }
        default:
            ggml_free(ctx);
            set_error("vkn_binary_op: unknown op");
            return -1;
    }

    ggml_tensor* final_node = res;
    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* out_t = ggml_new_tensor_4d(ctx, gtype, o_ne[0], o_ne[1], o_ne[2], o_ne[3]);
        bind_tensor(out_t, out, out_off);
        final_node = ggml_cpy(ctx, res, out_t);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_unary_op(
    int op,
    const VknBuffer* a, size_t a_off,
    int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || n <= 0) {
        set_error("vkn_unary_op: invalid arguments");
        return -1;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_1d(ctx, gtype, n);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = nullptr;
    switch (op) {
        case VKN_UNARY_NEG:     res = ggml_neg(ctx, sa); break;
        case VKN_UNARY_ABS:     res = ggml_abs(ctx, sa); break;
        case VKN_UNARY_SQR:     res = ggml_sqr(ctx, sa); break;
        case VKN_UNARY_SQRT:    res = ggml_sqrt(ctx, sa); break;
        case VKN_UNARY_EXP:     res = ggml_exp(ctx, sa); break;
        case VKN_UNARY_LOG:     res = ggml_log(ctx, sa); break;
        case VKN_UNARY_SIN:     res = ggml_sin(ctx, sa); break;
        case VKN_UNARY_COS:     res = ggml_cos(ctx, sa); break;
        case VKN_UNARY_TANH:    res = ggml_tanh(ctx, sa); break;
        case VKN_UNARY_RELU:    res = ggml_relu(ctx, sa); break;
        case VKN_UNARY_SIGMOID: res = ggml_sigmoid(ctx, sa); break;
        case VKN_UNARY_SILU:    res = ggml_silu(ctx, sa); break;
        case VKN_UNARY_GELU:    res = ggml_gelu(ctx, sa); break;
        case VKN_UNARY_FLOOR:   res = ggml_floor(ctx, sa); break;
        case VKN_UNARY_CEIL:    res = ggml_ceil(ctx, sa); break;
        case VKN_UNARY_ROUND:   res = ggml_round(ctx, sa); break;
        case VKN_UNARY_TRUNC:   res = ggml_trunc(ctx, sa); break;
        case VKN_UNARY_SGN:     res = ggml_sgn(ctx, sa); break;
        case VKN_UNARY_EXPM1:   res = ggml_expm1(ctx, sa); break;
        case VKN_UNARY_STEP:    res = ggml_step(ctx, sa); break;
        default:
            ggml_free(ctx);
            set_error("vkn_unary_op: unknown op");
            return -1;
    }

    ggml_tensor* final_node = res;
    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* out_t = ggml_new_tensor_1d(ctx, gtype, n);
        bind_tensor(out_t, out, out_off);
        final_node = ggml_cpy(ctx, res, out_t);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_scale_bias(
    const VknBuffer* a, size_t a_off,
    int64_t n,
    float scale,
    float bias,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || n <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_1d(ctx, gtype, n);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_scale_bias(ctx, sa, scale, bias);
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* out_t = ggml_new_tensor_1d(ctx, gtype, n);
        bind_tensor(out_t, out, out_off);
        final_node = ggml_cpy(ctx, res, out_t);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_clamp(
    const VknBuffer* a, size_t a_off,
    int64_t n,
    float min_val,
    float max_val,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || n <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_1d(ctx, gtype, n);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_clamp(ctx, sa, min_val, max_val);
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* out_t = ggml_new_tensor_1d(ctx, gtype, n);
        bind_tensor(out_t, out, out_off);
        final_node = ggml_cpy(ctx, res, out_t);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_sum_all(
    const VknBuffer* a, size_t a_off,
    int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || n <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_1d(ctx, gtype, n);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_sum(ctx, sa);
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* out_t = ggml_new_tensor_1d(ctx, gtype, 1);
        bind_tensor(out_t, out, out_off);
        final_node = ggml_cpy(ctx, res, out_t);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_sum_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || rows <= 0 || cols <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    // NumPy (rows, cols) -> ggml [cols, rows]
    ggml_tensor* ta = ggml_new_tensor_2d(ctx, gtype, cols, rows);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_sum_rows(ctx, sa); // [1, rows]
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* out_t = ggml_new_tensor_2d(ctx, gtype, 1, rows);
        bind_tensor(out_t, out, out_off);
        final_node = ggml_cpy(ctx, res, out_t);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_mean_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || rows <= 0 || cols <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_2d(ctx, gtype, cols, rows);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_mean(ctx, sa); // [1, rows]
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* out_t = ggml_new_tensor_2d(ctx, gtype, 1, rows);
        bind_tensor(out_t, out, out_off);
        final_node = ggml_cpy(ctx, res, out_t);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_argmax_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    VknBuffer* out_i32, size_t out_off,
    int dtype
) {
    if (!a || !out_i32 || rows <= 0 || cols <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_2d(ctx, gtype, cols, rows);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_argmax(ctx, sa); // [rows] I32
    bind_tensor(res, out_i32, out_off);

    int rc = run_graph(ctx, res);
    ggml_free(ctx);
    return rc;
}

int vkn_transpose_cont(
    const VknBuffer* a, size_t a_off,
    const int64_t* shape, const int* perm, int ndim,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || ndim < 2 || ndim > 4) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    int64_t ne[4];
    np_shape_to_ggml_ne(shape, ndim, ne);

    int axis[4] = {0, 1, 2, 3};
    for (int np_dst = 0; np_dst < ndim; ++np_dst) {
        int np_src = perm[np_dst];
        int ggml_src = ndim - 1 - np_src;
        int ggml_dst = ndim - 1 - np_dst;
        axis[ggml_src] = ggml_dst;
    }

    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* ta = ggml_new_tensor_4d(ctx, gtype, ne[0], ne[1], ne[2], ne[3]);
    bind_tensor(ta, a, a_off);

    ggml_tensor* permuted = ggml_permute(ctx, ta, axis[0], axis[1], axis[2], axis[3]);
    ggml_tensor* res = ggml_cont(ctx, permuted);
    bind_tensor(res, out, out_off);

    int rc = run_graph(ctx, res);
    ggml_free(ctx);
    return rc;
}

int vkn_cast(
    const VknBuffer* a, size_t a_off, int src_dtype,
    int64_t n,
    VknBuffer* out, size_t out_off, int dst_dtype
) {
    if (!a || !out || n <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* ta = ggml_new_tensor_1d(ctx, to_ggml_type(src_dtype), n);
    ggml_tensor* tb = ggml_new_tensor_1d(ctx, to_ggml_type(dst_dtype), n);
    bind_tensor(ta, a, a_off);
    bind_tensor(tb, out, out_off);

    ggml_tensor* res = ggml_cpy(ctx, ta, tb);
    int rc = run_graph(ctx, res);
    ggml_free(ctx);
    return rc;
}

/* ======================================================================
 * Phase 1: Native ggml-vulkan creation, manipulation, sorting, gather & solve_tri
 * ====================================================================== */

int vkn_fill(
    VknBuffer* out, size_t out_off,
    int64_t n,
    float value,
    int dtype
) {
    if (!out || n <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* final_node = nullptr;
    if (gtype == GGML_TYPE_F32) {
        ggml_tensor* dst = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        bind_tensor(dst, out, out_off);
        final_node = ggml_fill_inplace(ctx, dst, value);
    } else {
        ggml_tensor* tmp = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_tensor* filled = ggml_fill_inplace(ctx, tmp, value);
        ggml_tensor* dst = ggml_new_tensor_1d(ctx, gtype, n);
        bind_tensor(dst, out, out_off);
        final_node = ggml_cpy(ctx, filled, dst);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_arange(
    float start, float stop, float step,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!out || step == 0.0f) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* res = ggml_arange(ctx, start, stop, step);
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* dst = ggml_new_tensor_1d(ctx, gtype, res->ne[0]);
        bind_tensor(dst, out, out_off);
        final_node = ggml_cpy(ctx, res, dst);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_diag(
    const VknBuffer* a, size_t a_off,
    int64_t n,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || n <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_1d(ctx, gtype, n);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_diag(ctx, sa);
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* dst = ggml_new_tensor_2d(ctx, gtype, n, n);
        bind_tensor(dst, out, out_off);
        final_node = ggml_cpy(ctx, res, dst);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_tri(
    const VknBuffer* a, size_t a_off,
    const int64_t* shape, int ndim,
    int tri_type,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || ndim < 2 || ndim > 4) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    int64_t ne[4];
    np_shape_to_ggml_ne(shape, ndim, ne);

    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* ta = ggml_new_tensor_4d(ctx, gtype, ne[0], ne[1], ne[2], ne[3]);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_tri(ctx, sa, static_cast<ggml_tri_type>(tri_type));
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* dst = ggml_new_tensor_4d(ctx, gtype, ne[0], ne[1], ne[2], ne[3]);
        bind_tensor(dst, out, out_off);
        final_node = ggml_cpy(ctx, res, dst);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_concat(
    const VknBuffer* a, size_t a_off, const int64_t* a_shape,
    const VknBuffer* b, size_t b_off, const int64_t* b_shape,
    int ndim, int axis,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !b || !out || ndim < 1 || ndim > 4 || axis < 0 || axis >= ndim) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    int64_t a_ne[4], b_ne[4];
    np_shape_to_ggml_ne(a_shape, ndim, a_ne);
    np_shape_to_ggml_ne(b_shape, ndim, b_ne);
    int ggml_dim = ndim - 1 - axis;

    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* ta = ggml_new_tensor_4d(ctx, gtype, a_ne[0], a_ne[1], a_ne[2], a_ne[3]);
    ggml_tensor* tb = ggml_new_tensor_4d(ctx, gtype, b_ne[0], b_ne[1], b_ne[2], b_ne[3]);
    bind_tensor(ta, a, a_off);
    bind_tensor(tb, b, b_off);

    ggml_tensor* res = ggml_concat(ctx, ta, tb, ggml_dim);
    bind_tensor(res, out, out_off);

    int rc = run_graph(ctx, res);
    ggml_free(ctx);
    return rc;
}

int vkn_pad(
    const VknBuffer* a, size_t a_off,
    const int64_t* shape, int ndim,
    const int* pad_before, const int* pad_after,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || ndim < 1 || ndim > 4) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    int64_t ne[4];
    np_shape_to_ggml_ne(shape, ndim, ne);

    int lp[4] = {0, 0, 0, 0};
    int rp[4] = {0, 0, 0, 0};
    for (int i = 0; i < ndim; ++i) {
        lp[ndim - 1 - i] = pad_before[i];
        rp[ndim - 1 - i] = pad_after[i];
    }

    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* ta = ggml_new_tensor_4d(ctx, gtype, ne[0], ne[1], ne[2], ne[3]);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_pad_ext(ctx, sa, lp[0], rp[0], lp[1], rp[1], lp[2], rp[2], lp[3], rp[3]);
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* dst = ggml_new_tensor_4d(ctx, gtype, res->ne[0], res->ne[1], res->ne[2], res->ne[3]);
        bind_tensor(dst, out, out_off);
        final_node = ggml_cpy(ctx, res, dst);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_roll(
    const VknBuffer* a, size_t a_off,
    const int64_t* shape, int ndim,
    const int* shifts,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || ndim < 1 || ndim > 4) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    int64_t ne[4];
    np_shape_to_ggml_ne(shape, ndim, ne);

    int sh[4] = {0, 0, 0, 0};
    for (int i = 0; i < ndim; ++i) {
        sh[ndim - 1 - i] = shifts[i];
    }

    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* ta = ggml_new_tensor_4d(ctx, gtype, ne[0], ne[1], ne[2], ne[3]);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_roll(ctx, sa, sh[0], sh[1], sh[2], sh[3]);
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* dst = ggml_new_tensor_4d(ctx, gtype, ne[0], ne[1], ne[2], ne[3]);
        bind_tensor(dst, out, out_off);
        final_node = ggml_cpy(ctx, res, dst);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_repeat(
    const VknBuffer* a, size_t a_off, const int64_t* a_shape,
    VknBuffer* out, size_t out_off, const int64_t* out_shape,
    int ndim,
    int dtype
) {
    if (!a || !out || ndim < 1 || ndim > 4) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    int64_t a_ne[4], o_ne[4];
    np_shape_to_ggml_ne(a_shape, ndim, a_ne);
    np_shape_to_ggml_ne(out_shape, ndim, o_ne);

    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* ta = ggml_new_tensor_4d(ctx, gtype, a_ne[0], a_ne[1], a_ne[2], a_ne[3]);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a_ne[0], a_ne[1], a_ne[2], a_ne[3]);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* tmpl = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, o_ne[0], o_ne[1], o_ne[2], o_ne[3]);
    ggml_tensor* res = ggml_repeat(ctx, sa, tmpl);
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* dst = ggml_new_tensor_4d(ctx, gtype, o_ne[0], o_ne[1], o_ne[2], o_ne[3]);
        bind_tensor(dst, out, out_off);
        final_node = ggml_cpy(ctx, res, dst);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_cumsum_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !out || rows <= 0 || cols <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_2d(ctx, gtype, cols, rows);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_cumsum(ctx, sa);
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* dst = ggml_new_tensor_2d(ctx, gtype, cols, rows);
        bind_tensor(dst, out, out_off);
        final_node = ggml_cpy(ctx, res, dst);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_argsort_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    int descending,
    VknBuffer* out_i32, size_t out_off,
    int dtype
) {
    if (!a || !out_i32 || rows <= 0 || cols <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_2d(ctx, gtype, cols, rows);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_sort_order order = descending ? GGML_SORT_ORDER_DESC : GGML_SORT_ORDER_ASC;
    ggml_tensor* res = ggml_argsort(ctx, sa, order);
    bind_tensor(res, out_i32, out_off);

    int rc = run_graph(ctx, res);
    ggml_free(ctx);
    return rc;
}

int vkn_top_k_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    int k,
    VknBuffer* out_i32, size_t out_off,
    int dtype
) {
    if (!a || !out_i32 || rows <= 0 || cols <= 0 || k <= 0 || k > cols) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_2d(ctx, gtype, cols, rows);
    bind_tensor(ta, a, a_off);

    ggml_tensor* sa = ta;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        sa = ggml_cpy(ctx, ta, sa_f32);
    }

    ggml_tensor* res = ggml_top_k(ctx, sa, k);
    bind_tensor(res, out_i32, out_off);

    int rc = run_graph(ctx, res);
    ggml_free(ctx);
    return rc;
}

int vkn_get_rows(
    const VknBuffer* a, size_t a_off,
    int64_t rows, int64_t cols,
    const VknBuffer* idx_i32, size_t idx_off,
    int64_t n_idx,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !idx_i32 || !out || rows <= 0 || cols <= 0 || n_idx <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* ta = ggml_new_tensor_2d(ctx, gtype, cols, rows);
    ggml_tensor* tidx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_idx);
    bind_tensor(ta, a, a_off);
    bind_tensor(tidx, idx_i32, idx_off);

    ggml_tensor* res = ggml_get_rows(ctx, ta, tidx); // F32 for F32/F16, I32 for I32
    ggml_tensor* final_node = res;

    if (res->type == gtype) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* dst = ggml_new_tensor_2d(ctx, gtype, cols, n_idx);
        bind_tensor(dst, out, out_off);
        final_node = ggml_cpy(ctx, res, dst);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_solve_tri(
    const VknBuffer* a, size_t a_off, const int64_t* a_shape,
    const VknBuffer* b, size_t b_off, const int64_t* b_shape,
    int ndim,
    int left, int lower, int unit_diag,
    VknBuffer* out, size_t out_off,
    int dtype
) {
    if (!a || !b || !out || ndim < 2 || ndim > 4) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    int64_t a_ne[4], b_ne[4];
    np_shape_to_ggml_ne(a_shape, ndim, a_ne);
    np_shape_to_ggml_ne(b_shape, ndim, b_ne);

    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* ta = ggml_new_tensor_4d(ctx, gtype, a_ne[0], a_ne[1], a_ne[2], a_ne[3]);
    ggml_tensor* tb = ggml_new_tensor_4d(ctx, gtype, b_ne[0], b_ne[1], b_ne[2], b_ne[3]);
    bind_tensor(ta, a, a_off);
    bind_tensor(tb, b, b_off);

    ggml_tensor* sa = ta;
    ggml_tensor* sb = tb;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sa_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a_ne[0], a_ne[1], a_ne[2], a_ne[3]);
        ggml_tensor* sb_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, b_ne[0], b_ne[1], b_ne[2], b_ne[3]);
        sa = ggml_cpy(ctx, ta, sa_f32);
        sb = ggml_cpy(ctx, tb, sb_f32);
    }

    ggml_tensor* res = ggml_solve_tri(ctx, sa, sb, left != 0, lower != 0, unit_diag != 0);
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* dst = ggml_new_tensor_4d(ctx, gtype, b_ne[0], b_ne[1], b_ne[2], b_ne[3]);
        bind_tensor(dst, out, out_off);
        final_node = ggml_cpy(ctx, res, dst);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_where(
    const VknBuffer* cond, size_t cond_off, const int64_t* cond_shape,
    const VknBuffer* x,    size_t x_off,    const int64_t* x_shape,
    const VknBuffer* y,    size_t y_off,    const int64_t* y_shape,
    VknBuffer* out,        size_t out_off,  const int64_t* out_shape,
    int ndim,
    int dtype
) {
    if (!cond || !x || !y || !out || ndim < 1 || ndim > 4) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    int64_t c_ne[4], x_ne[4], y_ne[4], o_ne[4];
    np_shape_to_ggml_ne(cond_shape, ndim, c_ne);
    np_shape_to_ggml_ne(x_shape, ndim, x_ne);
    np_shape_to_ggml_ne(y_shape, ndim, y_ne);
    np_shape_to_ggml_ne(out_shape, ndim, o_ne);

    ggml_context* ctx = make_graph_ctx();
    ggml_tensor* tc = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c_ne[0], c_ne[1], c_ne[2], c_ne[3]);
    ggml_tensor* tx = ggml_new_tensor_4d(ctx, gtype, x_ne[0], x_ne[1], x_ne[2], x_ne[3]);
    ggml_tensor* ty = ggml_new_tensor_4d(ctx, gtype, y_ne[0], y_ne[1], y_ne[2], y_ne[3]);
    bind_tensor(tc, cond, cond_off);
    bind_tensor(tx, x, x_off);
    bind_tensor(ty, y, y_off);

    ggml_tensor* sx = tx;
    ggml_tensor* sy = ty;
    if (gtype != GGML_TYPE_F32) {
        ggml_tensor* sx_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, x_ne[0], x_ne[1], x_ne[2], x_ne[3]);
        ggml_tensor* sy_f32 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, y_ne[0], y_ne[1], y_ne[2], y_ne[3]);
        sx = ggml_cpy(ctx, tx, sx_f32);
        sy = ggml_cpy(ctx, ty, sy_f32);
    }

    auto maybe_repeat = [&](ggml_tensor* t, const int64_t ne[4]) -> ggml_tensor* {
        if (ne[0] != o_ne[0] || ne[1] != o_ne[1] || ne[2] != o_ne[2] || ne[3] != o_ne[3]) {
            ggml_tensor* tmpl = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, o_ne[0], o_ne[1], o_ne[2], o_ne[3]);
            return ggml_repeat(ctx, t, tmpl);
        }
        return t;
    };

    // Normalize cond to {0.0, 1.0} mask
    ggml_tensor* mask = ggml_step(ctx, ggml_abs(ctx, tc));
    mask = maybe_repeat(mask, c_ne);
    ggml_tensor* inv_mask = ggml_scale_bias(ctx, mask, -1.0f, 1.0f);

    ggml_tensor* px = ggml_mul(ctx, mask, sx);
    ggml_tensor* py = ggml_mul(ctx, inv_mask, sy);
    ggml_tensor* res = ggml_add(ctx, px, py);
    ggml_tensor* final_node = res;

    if (gtype == GGML_TYPE_F32) {
        bind_tensor(res, out, out_off);
    } else {
        ggml_tensor* dst = ggml_new_tensor_4d(ctx, gtype, o_ne[0], o_ne[1], o_ne[2], o_ne[3]);
        bind_tensor(dst, out, out_off);
        final_node = ggml_cpy(ctx, res, dst);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_set_rows(
    VknBuffer* dst, size_t dst_off,
    int64_t rows, int64_t cols,
    const VknBuffer* src, size_t src_off,
    const VknBuffer* idx_i32, size_t idx_off,
    int64_t n_idx,
    int dtype
) {
    if (!dst || !src || !idx_i32 || rows <= 0 || cols <= 0 || n_idx <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_type gtype = to_ggml_type(dtype);
    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* td = ggml_new_tensor_2d(ctx, gtype, cols, rows);
    ggml_tensor* ts = ggml_new_tensor_2d(ctx, gtype, cols, n_idx);
    ggml_tensor* ti = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_idx);
    bind_tensor(td, dst, dst_off);
    bind_tensor(ts, src, src_off);
    bind_tensor(ti, idx_i32, idx_off);

    ggml_tensor* final_node = nullptr;
    if (gtype == GGML_TYPE_F32) {
        final_node = ggml_set_rows(ctx, td, ts, ti);
    } else {
        ggml_tensor* td_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
        ggml_tensor* ts_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, n_idx);
        ggml_tensor* cd = ggml_cpy(ctx, td, td_f32);
        ggml_tensor* cs = ggml_cpy(ctx, ts, ts_f32);
        ggml_tensor* scattered = ggml_set_rows(ctx, cd, cs, ti);
        final_node = ggml_cpy(ctx, scattered, td);
    }

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

int vkn_scatter_nonzero(
    const VknBuffer* mask_f32, size_t mask_off,
    const VknBuffer* cumsum_f32, size_t cumsum_off,
    int64_t n, int64_t k,
    VknBuffer* out_idx_i32, size_t out_off
) {
    if (!mask_f32 || !cumsum_f32 || !out_idx_i32 || n <= 0 || k <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    ggml_context* ctx = make_graph_ctx();

    ggml_tensor* tm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor* tc = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    bind_tensor(tm, mask_f32, mask_off);
    bind_tensor(tc, cumsum_f32, cumsum_off);

    // mask in {0, 1}; dest_pos = mask * (cumsum - 1) + (1 - mask) * k
    ggml_tensor* mask01 = ggml_step(ctx, ggml_abs(ctx, tm));
    ggml_tensor* inv_mask = ggml_scale_bias(ctx, mask01, -1.0f, 1.0f);
    ggml_tensor* pos_true = ggml_mul(ctx, mask01, ggml_scale_bias(ctx, tc, 1.0f, -1.0f));
    ggml_tensor* pos_false = ggml_scale(ctx, inv_mask, static_cast<float>(k));
    ggml_tensor* dest_f32 = ggml_add(ctx, pos_true, pos_false);

    ggml_tensor* dest_i32 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
    ggml_tensor* idx_i32 = ggml_cpy(ctx, dest_f32, dest_i32);

    // Source row IDs 0..n-1 as [1, n]
    ggml_tensor* ar = ggml_arange(ctx, 0.0f, static_cast<float>(n), 1.0f);
    ggml_tensor* row_ids = ggml_reshape_2d(ctx, ar, 1, n);

    // Scratch destination [1, k + 1] (slot k is dummy sink for False elements)
    ggml_tensor* sink = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, k + 1);
    ggml_tensor* filled_sink = ggml_fill_inplace(ctx, sink, 0.0f);
    ggml_tensor* scattered = ggml_set_rows(ctx, filled_sink, row_ids, idx_i32);

    // View first k elements and cast F32 -> I32 directly into out_idx_i32
    ggml_tensor* first_k = ggml_view_1d(ctx, scattered, k, 0);
    ggml_tensor* out_t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, k);
    bind_tensor(out_t, out_idx_i32, out_off);
    ggml_tensor* final_node = ggml_cpy(ctx, first_k, out_t);

    int rc = run_graph(ctx, final_node);
    ggml_free(ctx);
    return rc;
}

/* ============================================================================
 * Multi-op persistent ggml_cgraph builder & replay engine (llama.cpp style)
 * ============================================================================ */

VknGraph* vkn_graph_new(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return nullptr;

    ggml_init_params params = {
        /* mem_size   */ 64 * 1024 * 1024,
        /* mem_buffer */ nullptr,
        /* no_alloc   */ true,
    };
    ggml_context* ctx = ggml_init(params);
    if (!ctx) return nullptr;
    ggml_gallocr_t ga = ggml_gallocr_new(g_buft);
    if (!ga) {
        ggml_free(ctx);
        return nullptr;
    }
    auto* g = new VknGraph();
    g->ctx = ctx;
    g->galloc = ga;
    g_live_graphs.insert(g);
    return g;
}

void vkn_graph_free(VknGraph* g) {
    if (!g) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    g_live_graphs.erase(g);
    if (g->galloc) ggml_gallocr_free(g->galloc);
    if (g->ctx) ggml_free(g->ctx);
    delete g;
}

int vkn_graph_input(VknGraph* g, const VknBuffer* buf, size_t off, const int64_t* shape, int ndim, int dtype) {
    if (!g || !g->ctx || !buf || !shape || ndim < 1 || ndim > 4) return -1;
    int64_t ne[4];
    np_shape_to_ggml_ne(shape, ndim, ne);
    ggml_tensor* t = ggml_new_tensor_4d(g->ctx, to_ggml_type(dtype), ne[0], ne[1], ne[2], ne[3]);
    bind_tensor(t, buf, off);
    int id = static_cast<int>(g->nodes.size());
    g->nodes.push_back(t);
    return id;
}

int vkn_graph_rebind(VknGraph* g, int node_id, const VknBuffer* buf, size_t off) {
    if (!g || !buf || node_id < 0 || node_id >= static_cast<int>(g->nodes.size())) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    bind_tensor(g->nodes[node_id], buf, off);
    return 0;
}

int vkn_graph_matmul(VknGraph* g, int a_id, int b_id, int b_transposed) {
    if (!g || a_id < 0 || b_id < 0 ||
        a_id >= static_cast<int>(g->nodes.size()) || b_id >= static_cast<int>(g->nodes.size())) return -1;
    ggml_tensor* ta = g->nodes[a_id];
    ggml_tensor* tb = g->nodes[b_id];
    ggml_tensor* src0 = b_transposed ? tb : ggml_cont(g->ctx, ggml_transpose(g->ctx, tb));
    ggml_tensor* mm = ggml_mul_mat(g->ctx, src0, ta);
    if (ta->type == GGML_TYPE_F32 && tb->type == GGML_TYPE_F32) {
        ggml_prec_set_acc(mm, GGML_PREC_F32);
        ggml_prec_set_src(mm, GGML_PREC_F32, 0);
        ggml_prec_set_src(mm, GGML_PREC_F32, 1);
    }
    int id = static_cast<int>(g->nodes.size());
    g->nodes.push_back(mm);
    return id;
}

int vkn_graph_binary(VknGraph* g, int op_code, int a_id, int b_id) {
    if (!g || a_id < 0 || b_id < 0 ||
        a_id >= static_cast<int>(g->nodes.size()) || b_id >= static_cast<int>(g->nodes.size())) return -1;
    ggml_tensor* a = g->nodes[a_id];
    ggml_tensor* b = g->nodes[b_id];
    ggml_tensor* res = nullptr;
    switch (op_code) {
        case VKN_BIN_ADD: res = ggml_add(g->ctx, a, b); break;
        case VKN_BIN_SUB: res = ggml_sub(g->ctx, a, b); break;
        case VKN_BIN_MUL: res = ggml_mul(g->ctx, a, b); break;
        case VKN_BIN_DIV: res = ggml_div(g->ctx, a, b); break;
        default: return -1;
    }
    int id = static_cast<int>(g->nodes.size());
    g->nodes.push_back(res);
    return id;
}

int vkn_graph_unary(VknGraph* g, int op_code, int a_id) {
    if (!g || a_id < 0 || a_id >= static_cast<int>(g->nodes.size())) return -1;
    ggml_tensor* a = g->nodes[a_id];
    ggml_tensor* res = nullptr;
    switch (op_code) {
        case VKN_UNARY_NEG:     res = ggml_neg(g->ctx, a); break;
        case VKN_UNARY_ABS:     res = ggml_abs(g->ctx, a); break;
        case VKN_UNARY_SQR:     res = ggml_sqr(g->ctx, a); break;
        case VKN_UNARY_SQRT:    res = ggml_sqrt(g->ctx, a); break;
        case VKN_UNARY_EXP:     res = ggml_exp(g->ctx, a); break;
        case VKN_UNARY_LOG:     res = ggml_log(g->ctx, a); break;
        case VKN_UNARY_SIN:     res = ggml_sin(g->ctx, a); break;
        case VKN_UNARY_COS:     res = ggml_cos(g->ctx, a); break;
        case VKN_UNARY_TANH:    res = ggml_tanh(g->ctx, a); break;
        case VKN_UNARY_RELU:    res = ggml_relu(g->ctx, a); break;
        case VKN_UNARY_SIGMOID: res = ggml_sigmoid(g->ctx, a); break;
        case VKN_UNARY_SILU:    res = ggml_silu(g->ctx, a); break;
        case VKN_UNARY_GELU:    res = ggml_gelu(g->ctx, a); break;
        default: return -1;
    }
    int id = static_cast<int>(g->nodes.size());
    g->nodes.push_back(res);
    return id;
}

int vkn_graph_scale_bias(VknGraph* g, int a_id, float scale, float bias) {
    if (!g || a_id < 0 || a_id >= static_cast<int>(g->nodes.size())) return -1;
    ggml_tensor* res = ggml_scale_bias(g->ctx, g->nodes[a_id], scale, bias);
    int id = static_cast<int>(g->nodes.size());
    g->nodes.push_back(res);
    return id;
}

int vkn_graph_rms_norm(VknGraph* g, int a_id, float eps) {
    if (!g || a_id < 0 || a_id >= static_cast<int>(g->nodes.size())) return -1;
    ggml_tensor* res = ggml_rms_norm(g->ctx, g->nodes[a_id], eps);
    int id = static_cast<int>(g->nodes.size());
    g->nodes.push_back(res);
    return id;
}

int vkn_graph_layer_norm(VknGraph* g, int a_id, float eps) {
    if (!g || a_id < 0 || a_id >= static_cast<int>(g->nodes.size())) return -1;
    ggml_tensor* res = ggml_norm(g->ctx, g->nodes[a_id], eps);
    int id = static_cast<int>(g->nodes.size());
    g->nodes.push_back(res);
    return id;
}

int vkn_graph_softmax(VknGraph* g, int a_id) {
    if (!g || a_id < 0 || a_id >= static_cast<int>(g->nodes.size())) return -1;
    ggml_tensor* res = ggml_soft_max(g->ctx, g->nodes[a_id]);
    int id = static_cast<int>(g->nodes.size());
    g->nodes.push_back(res);
    return id;
}

int vkn_graph_bind_output(VknGraph* g, int node_id, VknBuffer* out, size_t out_off) {
    if (!g || !out || node_id < 0 || node_id >= static_cast<int>(g->nodes.size())) return -1;
    bind_tensor(g->nodes[node_id], out, out_off);
    return 0;
}

int vkn_graph_compile(VknGraph* g, const int* out_ids, int n_outs) {
    if (!g || !out_ids || n_outs <= 0) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return -1;

    g->gf = ggml_new_graph_custom(g->ctx, 4096, false);
    for (int i = 0; i < n_outs; ++i) {
        int id = out_ids[i];
        if (id < 0 || id >= static_cast<int>(g->nodes.size())) return -1;
        ggml_build_forward_expand(g->gf, g->nodes[id]);
    }
    if (!ggml_gallocr_alloc_graph(g->galloc, g->gf)) {
        set_error("vkn_graph_compile: ggml_gallocr_alloc_graph failed");
        return -2;
    }
    g->compiled = true;
    return 0;
}

int vkn_graph_execute(VknGraph* g) {
    if (!g || !g->compiled || !g->gf) return -1;
    std::lock_guard<std::mutex> lock(g_mutex);
    vkn_internal_flush_spv_gmutex_held();
    vkn_internal_transfer_wait_all_unlocked();
    ggml_status status = ggml_backend_graph_compute(g_backend, g->gf);
    g_ggml_submit_epoch.fetch_add(1, std::memory_order_release);
    if (status != GGML_STATUS_SUCCESS) {
        set_error("vkn_graph_execute: ggml_backend_graph_compute failed");
        return -2;
    }
    return 0;
}

int vkn_graph_num_nodes(const VknGraph* g) {
    return (g && g->gf) ? ggml_graph_n_nodes(g->gf) : 0;
}

} // extern "C"

/* Internal C++ accessors for zero-copy ggml-vulkan direct shaders */
ggml_backend_t vkn_internal_get_backend() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (ensure_init_locked() != 0) return nullptr;
    return g_backend;
}

ggml_backend_buffer_t vkn_internal_get_buffer(const VknBuffer* buf) {
    return buf ? buf->buf : nullptr;
}

uint64_t vkn_internal_ggml_epoch() {
    return g_ggml_submit_epoch.load(std::memory_order_acquire);
}

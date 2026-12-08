# Path B Architecture Design: Direct `VkInstance` / `VkDevice` Ownership in `vknumbers`

> **Status:** Implemented (Architectural Prerequisite from [`VULKAN_TODO.md`](VULKAN_TODO.md)) — verified under Mesa Lavapipe (`1.4.318` / `1.3.275` validation layers) with zero VVL errors across repeated init/compute/teardown cycles.  
> **Scope:** Invert Vulkan device ownership so `vknumbers` owns `VkInstance`, `VkPhysicalDevice` selection, `VkDevice`, `VkQueue`, feature/extension negotiation, and lifecycle teardown — and injects those handles into `ggml-vulkan`, VMA, `vknumbers_vk_direct`, [`vkshader`](cpp/vkshader.cpp), and [`vkspatial`](cpp/vkspatial.cpp).

---

## 1. Motivation & Decision (Why Path B)

Today, [`vkcascade`](README.md) does **not** create its own Vulkan instance or logical device. Instead, [`cpp/vknumbers_ggml.cpp`](cpp/vknumbers_ggml.cpp) calls `ggml_backend_vk_init(0)` inside `llama.cpp`'s `ggml-vulkan` backend, and every other Vulkan subsystem in `vkcascade` borrows those handles back via `extern "C"` hooks injected by [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py).

That inverted ownership blocks the [`VULKAN_TODO.md`](VULKAN_TODO.md) roadmap:

1. **Vulkan 1.4.x Core & Compute Extensions Cannot Be Enabled:** Under Vulkan, device API version (`VkApplicationInfo::apiVersion`), instance extensions/layers, `VkDeviceCreateInfo::ppEnabledExtensionNames`, and `VkPhysicalDeviceFeatures2` chains are locked when `vkCreateInstance` / `vkCreateDevice` execute. Because `ggml-vulkan` creates the device for LLM inference rather than general scientific/ML compute, `vkcascade` cannot enable `VkPhysicalDeviceVulkan14Features`, `VK_KHR_push_descriptor`, `VK_KHR_maintenance5`/`6`, `VK_KHR_shader_subgroup_rotate`, `VK_KHR_shader_float_controls2`, `VK_EXT_shader_atomic_float`/`2`, `VK_EXT_cooperative_vector`, `VK_EXT_host_image_copy`, `VK_KHR_external_memory`, or upcoming 2026 extensions (`VK_EXT_descriptor_heap`, `VK_EXT_shader_object`, `VK_EXT_device_generated_commands`) without patching `llama.cpp`'s device creation code for every single extension.
2. **Hardcoded Single-GPU (`0`) Initialization:** [`cpp/vknumbers_ggml.cpp`](cpp/vknumbers_ggml.cpp) hardcodes `ggml_backend_vk_init(0)` and passes device index `0` to `ggml_backend_vk_get_device_description(0, ...)` and `ggml_backend_vk_get_device_memory(0, ...)`. This blocks [`ROADMAP.md`](ROADMAP.md) items `vknumbers.list_devices()` and `vknumbers.set_device(idx)`.
3. **Broken Lifecycle & Teardown Boundaries:** `ggml-vulkan` caches `vk_instance` and `vk_instance.devices[idx]` in process-wide globals that do not release the logical device on `ggml_backend_vk_free()`, while [`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp), [`cpp/vkshader.cpp`](cpp/vkshader.cpp), and [`cpp/vkspatial.cpp`](cpp/vkspatial.cpp) never tear down their Vulkan objects cleanly during `vkn_shutdown()`.
4. **High Upstream Merge Friction:** Path A (continually extending [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py) to mutate `ggml_vk_instance_init()` and `ggml_vk_get_device()`) couples `vkcascade`'s Vulkan 1.4 evolution directly into `ggml-vulkan.cpp`'s 18,900+ lines of fast-moving `llama.cpp` internals.

### Goals & Non-Goals

| Goals | Non-Goals |
|---|---|
| Give `vknumbers` (`VknContext` in `cpp/vknumbers_context.{h,cpp}`) sole ownership of `VkInstance`, `VkPhysicalDevice` enumeration, `VkDevice`, `VkQueue`, and teardown | Rewriting `ggml-vulkan` GEMM/BLAS/graph execution kernels — `ggml-vulkan` stays intact for `vkn_matmul`, `VknGraph`, etc. |
| Preserve `vkcascade`'s **zero-template `extern "C"` core** and zero-copy `VkBuffer` sharing across all 20 packages | Supporting CPU fallback (no-GPU systems still fail cleanly with `RuntimeError`) |
| Maintain **Vulkan 1.2 / 1.3 runtime fallback** (MoltenVK, older iGPUs, older drivers) alongside capability-gated **Vulkan 1.4.x** activation | Multi-device tensor sharding / P2P graphs across multiple GPUs in the same operation (this design delivers single-active-device selection via `set_device(idx)`) |
| Shrink the `ggml-vulkan` patch surface to a small, stable handle-injection contract that could even be upstreamed to `ggml-org/llama.cpp` | Eliminating `ggml_vk_context` or changing the Python public tensor API |

---

## 2. Current Architecture & Coupling Audit

### Current Inverted Ownership Flow

```mermaid
flowchart TD
    Py["Python packages (vknumbers, vktorch, vkshader, vkspatial)"] --> GgmlCpp["cpp/vknumbers_ggml.cpp: vkn_init()"]
    GgmlCpp -->|"ggml_backend_vk_init(0)"| GgmlVk["third_party/llama.cpp ggml-vulkan.cpp"]
    GgmlVk -->|"Owns & creates"| VkHandles["VkInstance, VkPhysicalDevice, VkDevice, VkQueue"]
    VkHandles -->|"Borrows via 6 patched getters"| Patch["scripts/patch_ggml_vulkan.py (8 hooks)"]
    Patch --> Vma["cpp/vknumbers_vma.cpp (VmaAllocator + wrap_vma_buffer)"]
    Patch --> Caps["cpp/vknumbers_caps.cpp (vkn_device_capabilities)"]
    Patch --> Direct["cpp/vknumbers_vk_direct.cpp (DirectState + vkn_dispatch_spv)"]
    Direct -->|"vkn_vk_get_device / submit / sync"| Downstream["cpp/vkshader.cpp & cpp/vkspatial.cpp"]
```

### Exact File-by-File Coupling Inventory

| File | Current Role & Coupling Points | Key Symbols / Lines |
|---|---|---|
| [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py) | Appends two `extern "C"` blocks (`MARKER`, `MARKER_V2`) with **8 hooks** into `third_party/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` | `ggml_backend_vk_get_raw_device`, `ggml_backend_vk_get_compute_queue_family`, `ggml_backend_vk_get_raw_buffer`, `ggml_backend_vk_submit_compute_cmd`, `ggml_backend_vk_get_raw_instance`, `ggml_backend_vk_get_raw_physical_device`, `ggml_backend_vk_get_device_alloc_flags`, `ggml_backend_vk_wrap_vma_buffer` (L15–L182) |
| [`cpp/vknumbers_ggml.cpp`](cpp/vknumbers_ggml.cpp) | Calls `ggml_backend_vk_get_device_count()` and `ggml_backend_vk_init(0)` in `ensure_init_locked()`; hardcodes device `0` for name/free/total memory; exposes internal `ggml` handles; tracks `g_live_buffers` but not live `VknGraph`s | `ensure_init_locked` (L99–L151), `vkn_shutdown` (L162–L189), `vkn_device_free_memory` / `vkn_device_total_memory` (L203–L219), `VknGraph` (L1569–L1605), `vkn_internal_get_backend` / `vkn_internal_get_buffer` (L1761–L1769) |
| [`cpp/vknumbers_ggml.h`](cpp/vknumbers_ggml.h) | Public C ABI for `libvknumbers`; lacks device enumeration, device selection, generation counter, or downstream shutdown-hook registration | `vkn_init` / `vkn_shutdown` (L65–L71), `VknDeviceCapabilities` (L98–L147), `vkn_vk_get_device` .. `vkn_vk_synchronize` (L510–L514) |
| [`cpp/vknumbers_vma.cpp`](cpp/vknumbers_vma.cpp) & [`cpp/vknumbers_vma.h`](cpp/vknumbers_vma.h) | `vkn_vma_init(ggml_backend_t)` borrows `VkInstance`, `VkPhysicalDevice`, `VkDevice`, and alloc flags via 4 patched `ggml` hooks; caps VMA at `VK_API_VERSION_1_3`; wraps VMA buffers with `ggml_backend_vk_wrap_vma_buffer` | `vkn_vma_init` (L109–L192), `vkn_vma_shutdown` (L194–L202), `vkn_vma_alloc_buffer` (L209–L357) |
| [`cpp/vknumbers_caps.cpp`](cpp/vknumbers_caps.cpp) | `vkn_device_capabilities()` calls `vkn_internal_get_backend()`, then borrows `VkInstance`, `VkPhysicalDevice`, and alloc/coopmat/dp4a flags from `ggml-vulkan`; queries `Vulkan11/12/13` props & features | `vkn_caps_reset` (L170–L174), `vkn_device_capabilities` (L339–L627) |
| [`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp) | `DirectState` caches `g_state.cached_backend`, borrows `VkDevice` + compute queue family, submits command buffers via `ggml_backend_vk_submit_compute_cmd`, syncs via `ggml_backend_synchronize(backend)`, and exports `vkn_vk_*` for downstream libraries | `DirectState` / `g_direct_mutex` (L51–L78), `ensure_direct_locked` (L150–L249), `vkn_vk_*` (L332–L364), `flush_spv_locked` / `vkn_dispatch_spv` (L635–L826) |
| [`cpp/vkshader.cpp`](cpp/vkshader.cpp) & [`cpp/vkshader.h`](cpp/vkshader.h) | Already `ggml`-agnostic (`vks_init(vk_device, qfam, submit_fn, sync_fn)`), but stores a singleton `State` with no teardown or reset API | `vks_init` (L148–L162), `if (g_st.ready) return 0;` (L155) |
| [`cpp/vkspatial.cpp`](cpp/vkspatial.cpp) & [`cpp/vkspatial.h`](cpp/vkspatial.h) | Already `ggml`-agnostic (`vksp_init(vk_device, qfam, submit_fn, sync_fn)`), also singleton `State` with no teardown or reset API | `vksp_init` (L179–L193), `if (g_st.ready) return 0;` (L186) |
| [`packages/vknumbers/_backend.py`](packages/vknumbers/_backend.py) & [`packages/vknumbers/device.py`](packages/vknumbers/device.py) | `_LibHandle` sets `GGML_VK_DISABLE_F16`/`COOPMAT`/`COOPMAT2` defaults before `vkn_init()`, binds ctypes, registers `atexit(self._shutdown)`; `device.py` exposes `device_info()` / `memory_info()` | `_LibHandle` (L272–L308), `device_info` (L276–L296) |
| [`packages/vkshader/_backend.py`](packages/vkshader/_backend.py) & [`packages/vkspatial/_backend.py`](packages/vkspatial/_backend.py) | Lazy one-time init using `_initialized` bool + module-level `_scratch_stats` / `_scratch_cdf` GPU arrays | `vkshader` `_ensure_init` (L133–L156), `vkspatial` `_ensure_init` (L97–L113) |
| [`CMakeLists.txt`](CMakeLists.txt) | Compiles `libvknumbers.so` statically against `ggml` + `ggml-vulkan` + `Vulkan::Vulkan`; compiles `libvkshader.so` and `libvkspatial.so` against `Vulkan::Vulkan` only | `VKNUMPY_SOURCES` / `VKNUMPY_LIBS` (L46–L76) |

### 4 Existing Lifecycle & Synchronization Hazards Found During Audit

1. **Zero Teardown in [`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp):** `vkn_shutdown()` never notifies `vknumbers_vk_direct.cpp`. `g_state.cmd_pool`, `fence`, `spv_fence`, `desc_pool`, `batch_pool`, `p_*`, and `dyn_cache` (`VkShaderModule`, `VkDescriptorSetLayout`, `VkPipelineLayout`, `VkPipeline`) are never destroyed, and `g_state.initialized` / `g_state.cached_backend` are never cleared. Destroying `VkDevice` under Path B without cleaning `g_state` first will trigger immediate Vulkan Validation Layer (VVL) `VUID-vkDestroyDevice-device-00378` leaks/crashes.
2. **No Shutdown or Device-Change Reset in [`vkshader`](cpp/vkshader.cpp) / [`vkspatial`](cpp/vkspatial.cpp):** Both libraries cache raw `VkDevice` handles and pipelines behind `if (g_st.ready) return 0;`, while [`packages/vkshader/_backend.py`](packages/vkshader/_backend.py) also caches `_scratch_stats` / `_scratch_cdf` `vnp.ndarray`s. Neither library can survive `vkn_shutdown()` + re-init or `set_device()`.
3. **Split Queue Mutexes (`g_mutex` vs. `g_direct_mutex`):** [`cpp/vknumbers_ggml.cpp`](cpp/vknumbers_ggml.cpp) guards calls with `g_mutex`, whereas [`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp) uses `g_direct_mutex` (and [`vkshader`](cpp/vkshader.cpp) / [`vkspatial`](cpp/vkspatial.cpp) have their own per-library mutexes). Because all four share one `VkQueue`, `vkQueueSubmit()` requires external synchronization per the Vulkan spec unless `VK_KHR_internally_synchronized_queues` is active (and upstream `ggml-vulkan` also takes `device->queue_submit_mutex` on NVIDIA drivers due to driver bugs).
4. **Global `vk_instance` Retention in `ggml-vulkan.cpp`:** In upstream `llama.cpp`, `ggml_backend_vk_free()` calls `ggml_vk_cleanup(ctx)` and deletes `ctx`/`backend`, **but leaves `vk_instance.devices[idx]` (`std::shared_ptr<vk_device_struct>`) alive in the global `vk_instance`** until process exit static destruction, when `~vk_device_struct()` unconditionally calls `device.destroy()`. Meanwhile, `vk_instance.instance` is never destroyed at all. Path B must explicitly release `vk_instance.devices[idx]` before `vkDestroyDevice` and guard `device.destroy()` so `vk_device_struct` never destroys a `VkDevice` owned by `VknContext`.

---

## 3. Target Architecture (`VknContext` Owns Vulkan)

In Path B, a new C++ runtime core (`cpp/vknumbers_context.h` + `cpp/vknumbers_context.cpp`) sits at the base of `libvknumbers`. It owns the Vulkan loader, instance, physical device list, active logical device, queues, and device-level function dispatch table. Every consumer — including `ggml-vulkan` — becomes a client of `VknContext`.

```mermaid
flowchart TD
    subgraph VkNumpyCore["libvknumbers Core (cpp/vknumbers_context.h + .cpp)"]
        Ctx["VknContext Singleton"]
        Inst["VknInstanceState: VkInstance, apiVersion, PhysicalDevice list"]
        Dev["VknDeviceContext: VkDevice, VknDeviceDispatch, VknEnabledFeatures, VknMemoryProfile"]
        Queue["VknQueueState: compute VkQueue, transfer VkQueue, shared queue_submit_mutex"]
        Ctx --> Inst
        Ctx --> Dev
        Ctx --> Queue
    end

    Dev -->|"Same VkInstance + VkDevice + VknMemoryProfile"| Vma["cpp/vknumbers_vma.cpp (VmaAllocator)"]
    Dev -->|"Enabled features/exts + VkPhysicalDevice"| Caps["cpp/vknumbers_caps.cpp (device_info)"]
    Queue -->|"Shared queue + submit mutex"| Direct["cpp/vknumbers_vk_direct.cpp (vkn_dispatch_spv)"]

    Inst -->|"ggml_backend_vk_set_external_instance()"| Ggml["ggml-vulkan (Compute BLAS & VknGraph)"]
    Dev -->|"ggml_backend_vk_init_external_device()"| Ggml
    Vma -->|"ggml_backend_vk_wrap_vma_buffer()"| Ggml

    Direct -->|"vkn_vk_get_device / submit / sync / generation"| Shader["libvkshader (cpp/vkshader.cpp)"]
    Direct -->|"vkn_vk_get_device / submit / sync / generation"| Spatial["libvkspatial (cpp/vkspatial.cpp)"]
```

### Key Architectural Invariants

1. **Single Source of Truth for Capabilities:** Feature/extension support is probed once during device creation in `VknContext`, and **the exact set of enabled extensions and feature structs** is stored on `VknDeviceContext`. Neither `ggml-vulkan` nor [`cpp/vknumbers_caps.cpp`](cpp/vknumbers_caps.cpp) ever confuses *"extension exists on physical device"* with *"extension enabled on `VkDevice`"*.
2. **`VknContext` Controls `VkDevice` Lifetime:** `ggml-vulkan` owns its own pipelines, pools, descriptor layouts, staging/grid buffers, and command pools, and destroys all of them in `ggml_backend_vk_release_device()`. `VknContext` owns `vkDestroyDevice` and `vkDestroyInstance`.
3. **Zero-Copy Remains Unchanged:** `VknBuffer` remains backed by VMA `VkBuffer` handles wrapped via `ggml_backend_vk_wrap_vma_buffer()`, so `ggml_cgraph`, `vknumbers.cub`, `@vnp.kernel`, `vnp.fuse()`, `vkshader`, and `vkspatial` continue operating on the exact same `VkBuffer` in VRAM.

---

## 4. `cpp/vknumbers_context.{h,cpp}` Design

All interfaces follow `vkcascade`'s zero-template C core philosophy: plain structs and functions in `cpp/vknumbers_context.h` (internal to `libvknumbers`), without C++ templates across module boundaries.

### 4.1 `VknInstanceState`

Responsible for Vulkan loader entry, `VkInstance` creation, validation/debug hooks, and physical device enumeration/deduplication:

```cpp
struct VknPhysicalDeviceEntry {
    uint32_t         raw_vk_index;         // index in vkEnumeratePhysicalDevices()
    uint32_t         ggml_visible_index;   // index exposed as device 0..N-1
    VkPhysicalDevice physical_device;
    VkPhysicalDeviceProperties properties;
    VkPhysicalDeviceDriverProperties driver_props;
    VkPhysicalDeviceIDProperties id_props;
    uint32_t         effective_api_version; // min(instance_api_version, properties.apiVersion)
    bool             has_16bit_storage;     // mandatory for ggml-vulkan
    bool             supports_memory_budget;
    bool             supports_host_mem_import;
    size_t           min_imported_host_alignment;
};

struct VknInstanceState {
    VkInstance       instance             = VK_NULL_HANDLE;
    uint32_t         instance_api_version = VK_API_VERSION_1_2; // queried via vkEnumerateInstanceVersion
    bool             debug_utils_enabled  = false;
    bool             validation_enabled   = false;
    bool             portability_enabled  = false;

    // Debug utils PFNs (passed to ggml-vulkan when GGML_VK_DEBUG_MARKERS is set)
    PFN_vkSetDebugUtilsObjectNameEXT   pfn_set_debug_name   = nullptr;
    PFN_vkQueueBeginDebugUtilsLabelEXT pfn_queue_begin_lbl  = nullptr;
    PFN_vkQueueEndDebugUtilsLabelEXT   pfn_queue_end_lbl    = nullptr;
    PFN_vkCmdBeginDebugUtilsLabelEXT   pfn_cmd_begin_lbl    = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT     pfn_cmd_end_lbl      = nullptr;
    PFN_vkCmdInsertDebugUtilsLabelEXT  pfn_cmd_insert_lbl   = nullptr;

    std::vector<VknPhysicalDeviceEntry> devices;
};
```

#### Instance Creation & Device Discovery Rules

1. **API Version Negotiation:** Resolve `vkEnumerateInstanceVersion` via `vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion")`. Require `>= VK_API_VERSION_1_2` (matching `ggml-vulkan`). Request the **highest loader-supported version** (e.g., `VK_API_VERSION_1_4` when available, or `1.3`/`1.2` on older drivers/MoltenVK) in `VkApplicationInfo::apiVersion`.
2. **Instance Extensions & Layers:**
   - Enable `VK_KHR_portability_enumeration` + `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR` on Apple/MoltenVK when advertised.
   - Enable `VK_EXT_debug_utils` when `GGML_VK_DEBUG_MARKERS`, `VKCASCADE_DEBUG_MARKERS`, or legacy `VKDATA_DEBUG_MARKERS` is set and supported.
   - Preserve `VK_EXT_layer_settings` best-practices opt-in when `VK_LAYER_KHRONOS_validation` is active.
3. **Physical Device Enumeration & Deduplication (Replicating & Fixing `ggml_vk_instance_init`):**
   - Support `VKCASCADE_VISIBLE_DEVICES` (falling back to legacy `VKDATA_VISIBLE_DEVICES` and `GGML_VK_VISIBLE_DEVICES` for compatibility) to select explicit raw indices — including allowing Mesa Lavapipe (`VK_PHYSICAL_DEVICE_TYPE_CPU`) in CI when `GGML_VK_VISIBLE_DEVICES=0` / `VKCASCADE_ALLOW_CPU_VULKAN=1` (legacy `VKDATA_*` env var names remain supported as transparent fallback aliases) is set.
   - When no `*_VISIBLE_DEVICES` override is given: enumerate `DiscreteGpu` and `IntegratedGpu` devices where `vk11_features.storageBuffer16BitAccess == VK_TRUE`, deduplicate identical physical GPUs exposed through multiple ICDs (e.g., RADV vs. AMDVLK/AMDPRO) by `deviceUUID` / `deviceLUID` using driver-priority ranking (RADV > AMDVLK > AMDPRO; ANV > Intel proprietary; NVIDIA > NVK; Qualcomm > Turnip; skip UUID dedup when both drivers are MoltenVK), and fall back to the first non-CPU device if none matched.
   - Keep `devices` in an exact, deterministic order so `VknContext` indices `0..N-1` match `vk_instance.device_indices` 1:1.

### 4.2 Feature & Extension Negotiation (`VknEnabledFeatures` / `VknEnabledExtensions`)

During logical device creation (`create_logical_device(idx)`), `VknContext` queries `vkEnumerateDeviceExtensionProperties`, `vkGetPhysicalDeviceProperties2`, and `vkGetPhysicalDeviceFeatures2`, then constructs the `VkDeviceCreateInfo` `pNext` chain across **three capability-gated tiers**.

> **Critical Vulkan Spec Guard (Core-Promoted Struct Rule):**  
> Never chain a promoted KHR/EXT feature or property struct alongside the corresponding core version struct (`VkPhysicalDeviceVulkan13Features`, `VkPhysicalDeviceVulkan14Features`, etc.) in the same `VkPhysicalDeviceFeatures2` / `VkDeviceCreateInfo` `pNext` chain (VUID-`VkDeviceCreateInfo-pNext-06532` / `VUID-VkPhysicalDeviceFeatures2-pNext`).
> - When `effective_api >= VK_API_VERSION_1_3`: use `VkPhysicalDeviceVulkan13Features` (contains `subgroupSizeControl`, `computeFullSubgroups`, `shaderIntegerDotProduct`, `maintenance4`, `synchronization2`, `inlineUniformBlock`, etc.) and **do not** chain `VkPhysicalDeviceSubgroupSizeControlFeaturesEXT`, `VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR`, or `VkPhysicalDeviceMaintenance4Features`.
> - When `effective_api >= VK_API_VERSION_1_4`: chain `VkPhysicalDeviceVulkan14Features` (contains `maintenance5`, `maintenance6`, `pushDescriptor`, `hostImageCopy`, `shaderSubgroupRotate`, `shaderSubgroupRotateClustered`, `shaderFloatControls2`, `shaderExpectAssume`, `pipelineRobustness`, `indexTypeUint8`, `dynamicRenderingLocalRead`, etc.) and **do not** chain the standalone KHR/EXT equivalents (`VkPhysicalDeviceMaintenance5FeaturesKHR`, `VkPhysicalDevicePushDescriptorPropertiesKHR`, `VkPhysicalDevicePipelineRobustnessFeaturesEXT`, `VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR`, etc.).
> - When `effective_api < VK_API_VERSION_1_3` (or `1.3` without `1.4`): fall back cleanly to the individual advertised KHR/EXT extension structs and device extension names.

```cpp
struct VknEnabledExtensions {
    // Tier 1: Vulkan 1.1–1.4 Core / Promoted Compute & Runtime
    bool vk_13                            = false;
    bool vk_14                            = false;
    bool khr_16bit_storage                = false; // mandatory for ggml-vulkan
    bool khr_shader_float16_int8          = false;
    bool khr_maintenance4                 = false;
    bool khr_maintenance5                 = false;
    bool khr_maintenance6                 = false;
    bool khr_push_descriptor              = false;
    bool khr_synchronization2             = false;
    bool ext_subgroup_size_control        = false;
    bool khr_shader_integer_dot_product   = false;
    bool khr_shader_subgroup_rotate       = false;
    bool khr_shader_float_controls2       = false;
    bool khr_shader_expect_assume         = false;
    bool ext_host_image_copy              = false;
    bool ext_pipeline_robustness          = false;
    bool khr_global_priority              = false;

    // Tier 2: ggml-vulkan Compute, Memory & Matrix Extensions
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

    // Tier 3: vkcascade Compute/ML & Future 2026+ Extensions (Phase 3–4)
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
};
```

Key negotiation rules matching `ggml-vulkan` and `vkcascade` runtime flags:
- Respect `GGML_VK_DISABLE_F16`, `GGML_VK_DISABLE_COOPMAT`, `GGML_VK_DISABLE_COOPMAT2`, `GGML_VK_DISABLE_OCP_FP4`, and `VKNUMPY_FAST_FP16` (note: [`packages/vknumbers/_backend.py`](packages/vknumbers/_backend.py#L281-L284) sets `GGML_VK_DISABLE_F16/COOPMAT/COOPMAT2=1` before calling `vkn_init()` when `VKNUMPY_FAST_FP16 != 1`, though `VknContext` can still enable `VK_KHR_cooperative_matrix` / `fp16` on the `VkDevice` if desired or honor the env toggles consistently).
- Enable `bufferDeviceAddress` (`VkPhysicalDeviceVulkan12Features::bufferDeviceAddress`) whenever supported (needed for VMA `VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT` and Phase 2 BDA shaders).
- Gate `VK_KHR_cooperative_matrix` with `ggml-vulkan`'s vendor/driver safety check (matching [`cpp/vknumbers_caps.cpp`](cpp/vknumbers_caps.cpp#L310-L318) and `ggml_vk_khr_cooperative_matrix_support`: skip emulated AMD proprietary drivers prior to RDNA3, skip older non-Xe2/non-iGPU Intel Arc drivers that regress).
- Do not enable `shaderInt8` / `shaderFloat16` / `shaderBFloat16` / `shaderFloat8` / `shaderAtomicFloat*` unless the probed feature bit is `VK_TRUE` and the corresponding extension (if not core in `effective_api`) is present.

### 4.3 `VknDeviceDispatch` (Per-Device Function Pointers)

Do **not** rely solely on a process-global Vulkan-Hpp device dispatcher (`VULKAN_HPP_DEFAULT_DISPATCHER.init(device)`), because switching devices via `set_device(idx)` or having two devices with different drivers/extensions can invalidate global device PFNs. Instead, `VknDeviceContext` stores its own `VknDeviceDispatch` populated via `vkGetDeviceProcAddr(dev, ...)`:

```cpp
struct VknDeviceDispatch {
    // Core & 1.3/1.4 dispatch PFNs used by vknumbers_vk_direct / VMA / caps
    PFN_vkGetDeviceQueue2            getDeviceQueue2            = nullptr;
    PFN_vkDeviceWaitIdle             deviceWaitIdle             = nullptr;
    PFN_vkQueueSubmit                queueSubmit                = nullptr;
    PFN_vkQueueSubmit2               queueSubmit2               = nullptr; // 1.3 core / KHR_sync2
    PFN_vkCmdPipelineBarrier2        cmdPipelineBarrier2        = nullptr; // 1.3 core / KHR_sync2
    PFN_vkCmdPushDescriptorSet       cmdPushDescriptorSet       = nullptr; // 1.4 core / KHR_push_descriptor
    PFN_vkCmdPushDescriptorSet2      cmdPushDescriptorSet2      = nullptr; // 1.4 core / KHR_maintenance6
    PFN_vkGetBufferDeviceAddress     getBufferDeviceAddress     = nullptr; // 1.2 core
    PFN_vkGetDeviceFaultInfoEXT      getDeviceFaultInfoEXT      = nullptr; // EXT_device_fault
};
```

### 4.4 `VknQueueState` & `VknMemoryProfile`

```cpp
struct VknQueueState {
    uint32_t compute_queue_family   = UINT32_MAX;
    uint32_t compute_queue_index    = 0;
    VkQueue  compute_queue          = VK_NULL_HANDLE;

    uint32_t transfer_queue_family  = UINT32_MAX;
    uint32_t transfer_queue_index   = 0;
    VkQueue  transfer_queue         = VK_NULL_HANDLE;

    bool     single_queue           = true;
    bool     async_transfer_enabled = false;
    bool     internally_synchronized = false; // VK_KHR_internally_synchronized_queues

    // Single shared mutex protecting vkQueueSubmit on compute_queue across:
    // ggml-vulkan, vknumbers_vk_direct, vkshader, and vkspatial.
    std::mutex* compute_submit_mutex = nullptr;
};

struct VknMemoryProfile {
    bool     uma                        = false; // integrated GPU
    bool     rebar                      = false; // device-local + host-visible >= 256 MiB heap
    bool     buffer_device_address      = false;
    bool     prefer_host_memory         = false;
    bool     disable_host_visible_vidmem = false;
    bool     allow_sysmem_fallback      = false;
    bool     has_memory_budget          = false;
    uint64_t max_buffer_size            = 0;     // VkPhysicalDeviceMaintenance4Properties / Vulkan13Properties
};
```

Queue family selection mirrors `ggml-vulkan` (`GGML_VK_ALLOW_GRAPHICS_QUEUE`):
1. Prefer a compute queue family **without** `VK_QUEUE_GRAPHICS_BIT` (improves async compute overlap on AMD RADV such as the Steam Deck), falling back to a graphics+compute family when none exists.
2. Prefer a dedicated transfer-only family (no graphics/compute bits), or a second queue (`queue_index = 1`) in the compute family when `queueCount >= 2`.
3. `VknMemoryProfile` computes `uma`, `rebar`, `prefer_host_memory`, `disable_host_visible_vidmem`, `allow_sysmem_fallback`, and `max_buffer_size` directly in `VknContext` — completely eliminating `ggml_backend_vk_get_device_alloc_flags` from [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py) and [`cpp/vknumbers_vma.cpp`](cpp/vknumbers_vma.cpp).

### 4.5 `VknDeviceContext` & Generation Counter

```cpp
struct VknDeviceContext {
    uint32_t             active_device_index = 0;
    uint64_t             device_generation   = 0; // increments on every init / set_device
    VkPhysicalDevice     physical_device     = VK_NULL_HANDLE;
    VkDevice             device              = VK_NULL_HANDLE;
    uint32_t             effective_api_version = VK_API_VERSION_1_2;

    VknEnabledExtensions enabled_exts{};
    VkPhysicalDeviceFeatures2          enabled_feats2{};
    VkPhysicalDeviceVulkan11Features   enabled_vk11{};
    VkPhysicalDeviceVulkan12Features   enabled_vk12{};
    VkPhysicalDeviceVulkan13Features   enabled_vk13{};
    // VkPhysicalDeviceVulkan14Features when Vulkan-Headers >= 1.4

    VknDeviceDispatch    dispatch{};
    VknQueueState        queues{};
    VknMemoryProfile     memory{};
    std::vector<void(*)(void)> shutdown_hooks; // registered by vkshader, vkspatial, etc.
};
```

---

## 5. `ggml-vulkan` Injection Contract (`scripts/patch_ggml_vulkan.py`)

Rather than scraping internal flags out of `ggml-vulkan` or duplicating `vkCreateInstance`/`vkCreateDevice` feature setup inside `llama.cpp`, Path B patches `third_party/llama.cpp/ggml/src/ggml-vulkan/ggml-vulkan.cpp` (and `ggml-vulkan-types.h`) with a clean **External Instance & Device Injection ABI**.

### 5.1 Injection C Descriptors

```c
// Plain C ABI appended to ggml-vulkan by scripts/patch_ggml_vulkan.py
// Struct layout requires zero C++ templates and zero ggml internal type exposure.

typedef struct ggml_vk_external_instance_desc {
    uint32_t    struct_size;              // sizeof(ggml_vk_external_instance_desc)
    uint32_t    api_version;              // negotiated VkInstance apiVersion
    void*       instance;                 // VkInstance owned by VknContext
    const size_t* physical_device_indices; // raw vkEnumeratePhysicalDevices indices in VknContext order
    size_t      physical_device_count;
    int         debug_utils_enabled;
    void*       pfn_set_debug_name;
    void*       pfn_queue_begin_label;
    void*       pfn_queue_end_label;
    void*       pfn_cmd_begin_label;
    void*       pfn_cmd_end_label;
    void*       pfn_cmd_insert_label;
} ggml_vk_external_instance_desc;

typedef struct ggml_vk_external_device_desc {
    uint32_t    struct_size;              // sizeof(ggml_vk_external_device_desc)
    size_t      device_idx;               // index in vk_instance.device_indices (0..N-1)
    uint32_t    effective_api_version;    // min(instance_api, phys_dev.apiVersion)
    void*       physical_device;          // VkPhysicalDevice
    void*       device;                   // VkDevice owned by VknContext
    uint32_t    compute_queue_family;
    uint32_t    compute_queue_index;
    void*       compute_queue;            // VkQueue
    uint32_t    transfer_queue_family;
    uint32_t    transfer_queue_index;
    void*       transfer_queue;           // VkQueue (may alias compute_queue)
    int         single_queue;
    int         async_use_transfer_queue;
    int         internally_synchronized_queues;
    void*       external_compute_submit_mutex; // std::mutex* shared with VknContext
    const char* const* enabled_extensions;     // exact extensions enabled at vkCreateDevice
    size_t      enabled_extension_count;
    const void* enabled_features2_pnext;       // VkPhysicalDeviceFeatures2* used at vkCreateDevice
} ggml_vk_external_device_desc;
```

### 5.2 The 4 Injection Entrypoints Inside `ggml-vulkan.cpp`

1. **`int ggml_backend_vk_set_external_instance(const ggml_vk_external_instance_desc* desc)`**
   - Guards against double init (`if (vk_instance_initialized) return -1;` unless `external_instance` matches).
   - Initializes `ggml_vk_default_dispatcher_instance.init(vkGetInstanceProcAddr)`.
   - Sets `vk_instance.instance = vk::Instance(static_cast<VkInstance>(desc->instance))` and `vk_instance.external_instance = true`.
   - Calls `VULKAN_HPP_DEFAULT_DISPATCHER.init(vk_instance.instance)` (instance-level dynamic dispatch only; see multi-GPU note below).
   - Copies `desc->physical_device_indices[0..N-1]` directly into `vk_instance.device_indices` (skipping `ggml_vk_instance_init()`'s device discovery and ensuring 1:1 device index parity with `VknContext`).
   - Populates `vk_instance.device_supports_membudget`, `vk_instance.device_host_buffer_import`, `vk_instance.host_import_alignment`, `vk_instance.multi_device`, and debug-utils PFNs, plus `vk_perf_logger_*` env flags, then sets `vk_instance_initialized = true`.
2. **`ggml_backend_t ggml_backend_vk_init_external_device(const ggml_vk_external_device_desc* desc)`**
   - Allocates `vk_device` (`std::make_shared<vk_device_struct>()`), sets `device->external_device = true`, `device->physical_device`, and `device->device = vk::Device(static_cast<VkDevice>(desc->device))`.
   - **Skips** `physical_device.createDevice(...)`.
   - Queries physical properties/driver properties/coopmat shapes as usual, **but gates every `device->*` capability flag strictly by what `desc->enabled_extensions` and `desc->enabled_features2_pnext` actually enabled** (e.g., `fp16`, `bf16`, `coopmat_support`, `coopmat2`, `coopmat_maintenance1`, `shader_int64`, `buffer_device_address`, `subgroup_size_control`, `integer_dot_product`, `pipeline_robustness`, `device_fault`, `ocp_fp4`, `shader_64bit_indexing`, `workgroup_memory_explicit_layout`).
   - Initializes `device->compute_queue` and `device->transfer_queue` using `desc->compute_queue` / `desc->transfer_queue` (wrapping them in `vk_queue_handle_synchronized` when `!desc->internally_synchronized_queues` or `vk_queue_handle_unsynchronized` when internally synchronized) and sets `h->device_submit_mutex = static_cast<std::mutex*>(desc->external_compute_submit_mutex)` (superseding the NVIDIA-only check so **all** vendors serialize `vkQueueSubmit` with `vknumbers_vk_direct`, `vkshader`, and `vkspatial` when sharing a `VkQueue`).
   - Creates `device->dsl`, loads `ggml` shaders (`ggml_vk_load_shaders`), initializes `iq_grid_buf`, `fence`, `buffer_type`, publishes `vk_instance.devices[desc->device_idx] = device`, and returns `ggml_backend_t` via `ggml_backend_vk_context`.
3. **`void ggml_backend_vk_release_device(size_t dev_idx)`**
   - Moves `vk_instance.devices[dev_idx]` out and explicitly breaks all three `std::shared_ptr<vk_device_struct>` self-reference cycles held on `vk_device_struct` before calling `dev.reset()` (`ggml_backend_vk_free(backend)` must run first):
     - `dev->buffer_type.context` (`ggml_backend_vk_buffer_type_context`, which stores a `vk_device` `shared_ptr`)
     - `dev->sync_staging` (`vk_buffer_struct`, which stores a `vk_device` `shared_ptr`)
     - `dev->iq_grid_buf` (`vk_buffer_struct`, which stores a `vk_device` `shared_ptr`)
   - Inside `vk_device_struct::~vk_device_struct()`, guards `device.destroy()` with:
     ```cpp
     if (!external_device) {
         device.destroy();
     }
     ```
     All `ggml`-owned objects (`fence`, `compute_queue->cmd_pool`, `transfer_queue->cmd_pool`, `all_pipelines`, `dsl`) are destroyed deterministically at `ggml_backend_vk_release_device()` time before `VknContext` calls `vkDestroyDevice()`.
4. **`void ggml_backend_vk_reset_external_instance(void)`**
   - Releases any remaining `vk_instance.devices[i]`, clears `device_indices`, `device_supports_membudget`, `device_host_buffer_import`, `host_allocations`, and sets `vk_instance_initialized = false` and `vk_instance.instance = VK_NULL_HANDLE` without calling `vkDestroyInstance()`.

> **Multi-GPU Vulkan-Hpp Dispatch Note:**  
> Upstream `ggml-vulkan.cpp` calls `VULKAN_HPP_DEFAULT_DISPATCHER.init(vk_instance.instance)` (instance-level) and uses `device->device.getQueue2(...)` / `device->device.createFence(...)` with the default dispatcher. That works across multiple devices on the same platform, **provided** we never overwrite `VULKAN_HPP_DEFAULT_DISPATCHER` with a single-device pointer (`VULKAN_HPP_DEFAULT_DISPATCHER.init(device)`). Keep `VULKAN_HPP_DEFAULT_DISPATCHER` at instance granularity while `VknDeviceContext` resolves device-specific Vulkan 1.4 PFNs via `vkGetDeviceProcAddr(device, ...)` in `VknDeviceDispatch`.

### 5.3 Hook Delta vs. Current `scripts/patch_ggml_vulkan.py`

| Hook in [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py) | Path B Status | Replacement / Reason |
|---|---|---|
| `ggml_backend_vk_get_raw_instance` | **Removed** | `VknContext` owns `VkInstance` directly |
| `ggml_backend_vk_get_raw_physical_device` | **Removed** | `VknContext` owns `VkPhysicalDevice` directly |
| `ggml_backend_vk_get_raw_device` | **Removed** | `VknContext` owns `VkDevice` directly |
| `ggml_backend_vk_get_compute_queue_family` | **Removed** | `VknContext` selects queues and owns `VknQueueState` |
| `ggml_backend_vk_submit_compute_cmd` | **Removed** | `VknContext::submit_compute(cmd, fence)` submits directly using `compute_submit_mutex` |
| `ggml_backend_vk_get_device_alloc_flags` | **Removed** | `VknContext::memory_profile()` computes UMA/ReBAR/BDA/sysmem/limits directly |
| `ggml_backend_vk_get_raw_buffer` | **Retained** | Extracts `VkBuffer` from `ggml_backend_buffer_t` (`VknBuffer`) for `vkn_dispatch_spv` / `vkshader` / `vkspatial` |
| `ggml_backend_vk_wrap_vma_buffer` | **Retained** | Wraps VMA-allocated `VkBuffer` into `ggml_backend_buffer_t` so `ggml_mul_mat` / `VknGraph` remain zero-copy |
| `ggml_backend_vk_set_external_instance` | **Added** | Injects `VknContext`'s `VkInstance` + enumerated physical device order into `vk_instance` |
| `ggml_backend_vk_init_external_device` | **Added** | Initializes `vk_device_struct` + `ggml_backend_t` from `VknContext`'s `VkDevice`, queues, and mutex |
| `ggml_backend_vk_release_device` | **Added** | Drops `vk_instance.devices[idx]` so `~vk_device_struct()` destroys `ggml` pipelines before `vkDestroyDevice()` |
| `ggml_backend_vk_reset_external_instance` | **Added** | Resets `vk_instance` state before `vkDestroyInstance()` |

### 5.4 Patch Maintenance & Upstreamability Strategy

- **Anchor Assertions in `patch_ggml_vulkan.py`:** Because `pixi run update-deps` pulls upstream `llama.cpp` (`third_party/llama.cpp`), `patch_ggml_vulkan.py` must validate every surgical edit anchor (`struct vk_instance_t`, `struct vk_device_struct`, `~vk_device_struct()`, `VULKAN_HPP_DEFAULT_DISPATCHER.init`, `device->device = device->physical_device.createDevice`) and fail loudly with line context if an upstream refactor shifts an anchor rather than silently mispatching.
- **Keep Upstream-Friendly Separation:** Isolating the injection structs in a dedicated block makes it straightforward to propose `ggml_backend_vk_init_external_device` as a clean upstream PR to `ggml-org/llama.cpp` later, which would eventually shrink `scripts/patch_ggml_vulkan.py` to near zero.

---

## 6. Queue Synchronization & Deterministic Teardown Order

### 6.1 Queue Synchronization Strategy

1. **Phase 1 (Shared Compute Queue + Unified Mutex):**
   - `VknContext` passes `&VknQueueState::compute_submit_mutex` into `ggml-vulkan` via `external_compute_submit_mutex`.
   - [`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp) (`vkn_vk_submit_compute`) locks the exact same `compute_submit_mutex` around `vkQueueSubmit()`, eliminating the current `g_mutex` vs. `g_direct_mutex` split.
   - `vkn_vk_synchronize()` flushes pending batched SPIR-V work (`vkn_spv_flush()`) and executes `ggml_backend_synchronize(backend)` + `vkQueueWaitIdle` / fence wait under consistent ordering.
   - [`cpp/vkshader.cpp`](cpp/vkshader.cpp) and [`cpp/vkspatial.cpp`](cpp/vkspatial.cpp) continue calling `submit_fn` (`vkn_vk_submit_compute`) and `sync_fn` (`vkn_vk_synchronize`), so they automatically inherit unified queue locking with zero API breakage.
2. **Phase 2 Optimization (Dedicated Queue + Timeline Semaphores, Optional):**
   - When `queueFamily.queueCount >= 2` (or a second compute queue exists), `VknContext` can allocate a dedicated compute `VkQueue` (`queueIndex = 1`) for `vknumbers_vk_direct` / `vkshader` / `vkspatial` and synchronize cross-queue hazards against `ggml-vulkan` via `VkSemaphore` (`VK_SEMAPHORE_TYPE_TIMELINE`, Vulkan 1.2 core) + `vkQueueSubmit2` instead of full `ggml_backend_synchronize` stalls.

### 6.2 Deterministic 9-Step Reverse-Construction Teardown Sequence

Both `vkn_shutdown()` (full teardown) and `vkn_set_device(idx)` (device switch reusing `VkInstance`) execute this strict reverse-dependency teardown order under `g_mutex`:

```text
Step 1: Flush & idle GPU work
        vkn_internal_flush_spv_gmutex_held()
        if (g_backend) ggml_backend_synchronize(g_backend)
        vkDeviceWaitIdle(active_device)

Step 2: Tear down downstream native libraries (registered shutdown hooks)
        Invoke VknDeviceContext::shutdown_hooks in reverse registration order:
        -> vks_shutdown()  (destroys libvkshader pipelines, ShaderModules, DescPool, CmdPool, Fence; resets ready=false)
        -> vksp_shutdown() (destroys libvkspatial pipelines, dynamic_pipes, ShaderModules, DescPool, CmdPool, Fence; resets ready=false)

Step 3: Tear down vknumbers direct/SPIR-V runtime
        vkn_direct_shutdown()
        -> destroys p_bincount_i32, p_bincount_wf32, p_hist2d_f32, p_hist1d_f32, dyn_cache pipelines/modules/layouts
        -> destroys desc_pool, batch_pool, fence, spv_fence, cmd_pool
        -> clears cached_backend, dev = VK_NULL_HANDLE, initialized = false

Step 4: Free live buffers & graph allocators BEFORE VMA allocator destruction
        Free every VknGraph in g_live_graphs (ggml_gallocr_free, ggml_free)
        Free every VknBuffer in g_live_buffers (triggers ggml_backend_buffer_free -> vkn_vma_destroy_cb -> vmaDestroyBuffer)
        ggml_gallocr_free(g_galloc); g_galloc = nullptr

Step 5: Destroy VMA allocator
        vkn_vma_shutdown() -> vmaDestroyAllocator(allocator) (requires all VmaAllocations freed in Step 4)

Step 6: Release ggml-vulkan backend & vk_device_struct
        ggml_backend_free(g_backend); g_backend = nullptr; g_buft = nullptr
        ggml_backend_vk_release_device(active_device_index)
        (destroys ggml fences, iq_grid_buf, sync_staging, ggml cmd_pools, ggml pipelines, dsl; skips device.destroy())

Step 7: Reset capability cache
        vkn_caps_reset()

Step 8: Destroy VkDevice owned by VknContext
        vkDestroyDevice(active_device, nullptr); active_device = VK_NULL_HANDLE
        [Note: vkn_set_device(new_idx) STOPS HERE and initializes the new device on the existing VkInstance]

Step 9: (Full vkn_shutdown() only) Reset ggml instance & destroy VkInstance
        ggml_backend_vk_reset_external_instance()
        vkDestroyInstance(instance, nullptr); instance = VK_NULL_HANDLE
```

---

## 7. Multi-GPU & Explicit Device Selection (`list_devices` / `set_device`)

Moving ownership into `VknContext` cleanly unlocks `vknumbers.list_devices()` and `vknumbers.set_device(idx)` from [`ROADMAP.md`](ROADMAP.md#L58), and fixes the hardcoded `0` device index in [`cpp/vknumbers_ggml.cpp`](cpp/vknumbers_ggml.cpp#L123-L218).

### 7.1 C ABI Additions ([`cpp/vknumbers_ggml.h`](cpp/vknumbers_ggml.h))

```c
typedef struct {
    uint32_t index;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t device_type;        // VkPhysicalDeviceType
    uint32_t api_version;        // packed Vulkan version
    uint32_t driver_id;
    uint64_t total_memory_bytes;
    uint64_t free_memory_bytes;  // uses VK_EXT_memory_budget when supported
    int32_t  uma;
    int32_t  rebar;
    int32_t  is_active;
    char     name[256];
    char     vendor_name[32];
    char     driver_name[256];
    char     architecture[64];
} VknDeviceSummary;

int      vkn_device_count(void);
int      vkn_list_device_info(VknDeviceSummary* out_list, int max_count);
int      vkn_get_device(void);
int      vkn_set_device(int device_idx);
uint64_t vkn_vk_device_generation(void);
int      vkn_vk_register_shutdown_hook(void (*fn)(void));
```

Also update existing [`cpp/vknumbers_ggml.cpp`](cpp/vknumbers_ggml.cpp) device queries:
- `vkn_device_name()` returns the active `VknPhysicalDeviceEntry::properties.deviceName`.
- `vkn_device_free_memory()` and `vkn_device_total_memory()` query `VkPhysicalDeviceMemoryProperties2` (+ `VkPhysicalDeviceMemoryBudgetPropertiesEXT` when available) directly for `VknContext::active_physical_device()`, instead of calling `ggml_backend_vk_get_device_memory(0, ...)`.
- **Instance-Only Enumeration:** `vkn_device_count()` and `vkn_list_device_info()` initialize only `VknInstanceState` (`VkInstance` + physical device probes), **without** creating a `VkDevice` on every GPU in the system.

### 7.2 Python API ([`packages/vknumbers/device.py`](packages/vknumbers/device.py) & [`packages/vknumbers/__init__.py`](packages/vknumbers/__init__.py))

```python
vnp.device_count() -> int
vnp.list_devices() -> list[dict[str, object]]
vnp.current_device() -> int
vnp.set_device(idx: int) -> None
```

### 7.3 Live-Buffer Safety Contract & Downstream Auto-Reinit

Buffers (`VknBuffer` / `VkBuffer`) are bound to a specific `VkDevice` and cannot silently migrate across GPUs:

1. **Before Allocation or After Emptying Cache:** Calling `vnp.set_device(idx)` right after `import vknumbers as vnp` (or after freeing all arrays + calling `vnp.empty_cache()`) is always valid and cheap.
2. **Non-Empty Device Guard:** If `g_live_buffers` or `g_live_graphs` is non-empty when `vkn_set_device(idx)` is called (and `idx != active_device_index`), `vkn_set_device` **returns `-1` and sets `vkn_last_error()`** explaining that live GPU buffers/graphs still exist on device `old_idx` and must be freed (`del ...; vnp.empty_cache()`) before switching devices — unless those buffers belong solely to downstream internal scratch caches cleared by shutdown hooks.
   - **Important detail for [`vkshader`](packages/vkshader/_backend.py#L20-L21):** `_scratch_stats` and `_scratch_cdf` in `packages/vkshader/_backend.py` are `vnp.ndarray`s allocated at `_ensure_init()` time! If `vkshader` has been used, those two scratch arrays live in `g_live_buffers`. Therefore, Python `vnp.set_device(idx)` (or a Python pre-switch callback / moving `_scratch_stats`/`_scratch_cdf` ownership or clearing them in `vkshader`'s reset hook) must release downstream scratch caches *before* checking `g_live_buffers.empty()`.
3. **`device_generation` Auto-Reinit:** [`packages/vkshader/_backend.py`](packages/vkshader/_backend.py) and [`packages/vkspatial/_backend.py`](packages/vkspatial/_backend.py) record `_last_device_gen = vl.vkn_vk_device_generation()` on `_ensure_init()`. Whenever `vl.vkn_vk_device_generation() != _last_device_gen`, `_ensure_init()` transparently calls `vks_init(...)` / `vksp_init(...)` against the new `VkDevice` and reallocates any module-level scratch arrays.
4. **C++ `atexit` Hook Safety:** Shutdown hooks registered via `vkn_vk_register_shutdown_hook(vks_shutdown)` ensure `vkn_shutdown()` tears down `libvkshader.so` and `libvkspatial.so` Vulkan objects cleanly at process exit, even if Python module finalization order varies.

---

## 8. File-by-File Refactoring Map

| File | Action | Summary of Changes |
|---|---|---|
| `cpp/vknumbers_context.h` | **New** | Internal C++ structs (`VknInstanceState`, `VknEnabledExtensions`, `VknDeviceDispatch`, `VknQueueState`, `VknMemoryProfile`, `VknDeviceContext`) and lifecycle API (`vkn_ctx_*`) |
| `cpp/vknumbers_context.cpp` | **New** | `VkInstance` creation, API 1.2/1.3/1.4 negotiation, physical device dedup/filtering, queue selection, `VkDevice` creation with non-duplicate pNext chains, memory/ReBAR/UMA probing, `vkDestroyDevice`/`vkDestroyInstance` |
| [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py) | **Update** | Replace 6 handle-getter hooks with `ggml_backend_vk_set_external_instance`, `ggml_backend_vk_init_external_device`, `ggml_backend_vk_release_device`, `ggml_backend_vk_reset_external_instance`; keep `get_raw_buffer` + `wrap_vma_buffer`; add patch anchor assertions |
| [`cpp/vknumbers_ggml.h`](cpp/vknumbers_ggml.h) | **Update** | Add `VknDeviceSummary`, `vkn_device_count`, `vkn_list_device_info`, `vkn_get_device`, `vkn_set_device`, `vkn_vk_device_generation`, `vkn_vk_register_shutdown_hook` |
| [`cpp/vknumbers_ggml.cpp`](cpp/vknumbers_ggml.cpp) | **Update** | Delegate instance/device init & teardown to `VknContext`; track `g_live_graphs`; implement 9-step `vkn_shutdown` and `vkn_set_device`; fix hardcoded device `0` memory/name queries |
| [`cpp/vknumbers_vma.h`](cpp/vknumbers_vma.h) & [`cpp/vknumbers_vma.cpp`](cpp/vknumbers_vma.cpp) | **Update** | Initialize `VmaAllocator` directly from `VknDeviceContext` + `VknMemoryProfile` (zero `ggml` raw getters); pass `backend` only to `ggml_backend_vk_wrap_vma_buffer` |
| [`cpp/vknumbers_caps.cpp`](cpp/vknumbers_caps.cpp) | **Update** | Query `VknContext` handles & `enabled_exts`/`enabled_feats` directly instead of calling `ggml` raw getters; report negotiated API version vs physical version |
| [`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp) | **Update** | Use `VknContext`'s `VkDevice`, `VkQueue`, and shared `compute_submit_mutex` directly; add `vkn_direct_shutdown()` destroying all cached pipelines, shader modules, pools, and fences |
| [`cpp/vkshader.h`](cpp/vkshader.h) & [`cpp/vkshader.cpp`](cpp/vkshader.cpp) | **Update** | Add `vks_shutdown()` destroying all `Pipe`s, `bloom_blur_sets`, `desc_pool`, `cmd_pool`, `fence` and resetting `g_st.ready = false` |
| [`cpp/vkspatial.h`](cpp/vkspatial.h) & [`cpp/vkspatial.cpp`](cpp/vkspatial.cpp) | **Update** | Add `vksp_shutdown()` destroying all `Pipe`s, `dynamic_pipes`, `desc_pool`, `cmd_pool`, `fence` and resetting `g_st.ready = false` |
| [`packages/vknumbers/_backend.py`](packages/vknumbers/_backend.py) | **Update** | Bind `VknDeviceSummaryC` and new multi-GPU/generation C symbols; pre-switch hook cleanup |
| [`packages/vknumbers/device.py`](packages/vknumbers/device.py) & [`packages/vknumbers/__init__.py`](packages/vknumbers/__init__.py) | **Update** | Expose `device_count()`, `list_devices()`, `current_device()`, `set_device(idx)` |
| [`packages/vkshader/_backend.py`](packages/vkshader/_backend.py) & [`packages/vkspatial/_backend.py`](packages/vkspatial/_backend.py) | **Update** | Register C++ shutdown hooks; re-init automatically when `vkn_vk_device_generation()` changes |
| [`CMakeLists.txt`](CMakeLists.txt) | **Update** | Add `cpp/vknumbers_context.cpp` to `VKNUMPY_SOURCES` |
| `tests/test_device_ownership.py` | **New** | Lifecycle, VVL clean teardown, device enumeration, `set_device` safety, and zero-copy interop tests |

---

## 9. Phased Implementation Plan

Each milestone lands cleanly as an independent, testable PR without breaking existing packages:

| Milestone | Scope | Exit Criteria |
|---|---|---|
| **PR 1: `VknContext` Core & `ggml-vulkan` Injection** | Add `cpp/vknumbers_context.{h,cpp}`, update [`CMakeLists.txt`](CMakeLists.txt), update [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py), migrate [`cpp/vknumbers_ggml.cpp`](cpp/vknumbers_ggml.cpp), [`cpp/vknumbers_vma.cpp`](cpp/vknumbers_vma.cpp), [`cpp/vknumbers_caps.cpp`](cpp/vknumbers_caps.cpp), and [`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp) away from the 6 removed `ggml` getters | Full 176+ pytest suite passes on Steam Deck (RADV) and CI Lavapipe with zero VVL errors |
| **PR 2: Deterministic Teardown & Downstream Hooks** | Implement `vkn_direct_shutdown()`, `vks_shutdown()`, `vksp_shutdown()`, `g_live_graphs` tracking, unified `compute_submit_mutex`, and `vkn_vk_register_shutdown_hook` + `device_generation` tracking in [`vkshader`](packages/vkshader/_backend.py) & [`vkspatial`](packages/vkspatial/_backend.py) | Repeated `vkn_init()` -> compute (`ggml` + SPIR-V + `vkshader` + `vkspatial`) -> `vkn_shutdown()` loops pass with **zero** `VUID-*` leak errors under `VK_LAYER_KHRONOS_validation` |
| **PR 3: Multi-GPU `list_devices` / `set_device` API** | Add `VknDeviceSummary`, `vkn_device_count`, `vkn_list_device_info`, `vkn_get_device`, `vkn_set_device`, and Python wrappers in [`packages/vknumbers/device.py`](packages/vknumbers/device.py) & [`packages/vknumbers/__init__.py`](packages/vknumbers/__init__.py); remove all hardcoded device `0` lookups | `list_devices()` works without creating logical devices; `set_device()` blocks with helpful error when live user buffers exist and succeeds cleanly after `empty_cache()` |
| **PR 4+: Unblock [`VULKAN_TODO.md`](VULKAN_TODO.md) Phases 1–4** | Wire `VkPhysicalDeviceVulkan14Features`, push descriptors (`VK_KHR_push_descriptor`), persistent `VkPipelineCache`, 256B push constants, `VK_KHR_synchronization2` + timeline semaphores, FP8/BF16/atomic float, cooperative vector, and `VK_EXT_descriptor_heap` directly in `VknContext` + `vknumbers_vk_direct.cpp` | Zero additional patches required in `third_party/llama.cpp` |

---

## 10. Verification & Pitfalls Checklist

### Cross-Platform & Driver Validation Matrix

| Target Environment | Key Things Verified |
|---|---|
| **GitHub Actions Linux CI (Mesa Lavapipe + `VK_LAYER_KHRONOS_validation`)** | Vulkan 1.4 instance/device path, strict `pNext` chain conformance (`VUID-*` zero-error check in [`tests/conftest.py`](tests/conftest.py)), clean `vkDestroyDevice` / `vkDestroyInstance` teardown |
| **Steam Deck (AMD RADV UMA, Linux)** | Non-graphics compute queue selection, UMA + ReBAR allocation flags, VMA suballocation, `ggml` + `@vnp.kernel` + `vkshader` + `vkspatial` shared-queue sync |
| **NVIDIA dGPU (Linux / Colab / Windows MSVC)** | `VK_KHR_cooperative_matrix`, `VK_NV_cooperative_matrix2`, shared `compute_submit_mutex` serialization across `ggml-vulkan` and `vknumbers_vk_direct` |
| **macOS / Apple Silicon (MoltenVK)** | Vulkan 1.2/1.3 runtime fallback, `VK_KHR_portability_enumeration`, skipping UUID dedup for MoltenVK physical devices, optional 1.4 feature gating |

### Required Automated Test Cases (`tests/test_device_ownership.py`)

1. **Idempotent Shutdown / Re-Init Under VVL:** Call `vkn_init()`, run `vnp.matmul` (`ggml-vulkan`), `@vnp.kernel` (`vknumbers_vk_direct`), `vks.shade_rgba_gpu` (`vkshader`), and `vksp.morton_2d_gpu` (`vkspatial`), call `vkn_shutdown()`, and repeat 3 times; assert 0 validation errors on stderr.
2. **Instance-Only Device Listing:** Query `vnp.device_count()` and `vnp.list_devices()` and verify accurate memory/driver/UMA/ReBAR metadata without breaking active allocations.
3. **Device Switch Guard & Auto-Reinit:** Allocate a tensor -> assert `vnp.set_device(...)` raises cleanly with live buffer guidance (or switches cleanly when `device_count() > 1` after `del` + `empty_cache()`) and verify `vkshader`/`vkspatial` reinitialize when `vkn_vk_device_generation()` advances.
4. **Upstream Sync Check:** Re-run `pixi run setup` / `pixi run update-deps` and verify [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py) applies idempotently and fails fast if upstream `llama.cpp` moves an anchor.

### Top Pitfalls to Avoid

- **Duplicate `pNext` Structs on Vulkan 1.3 / 1.4:** Always guard `Vulkan13Features`/`Properties` vs `KHR`/`EXT` and `Vulkan14Features`/`Properties` vs `KHR`/`EXT` mutually exclusively, matching the pattern established in [`cpp/vknumbers_caps.cpp`](cpp/vknumbers_caps.cpp#L419-L510).
- **Assumed Feature Enablement in `ggml-vulkan`:** `ggml_backend_vk_init_external_device()` must check `desc->enabled_extensions` / `desc->enabled_features2_pnext` rather than calling `vkGetPhysicalDeviceFeatures2()` independently and assuming a supported feature was actually enabled on `VkDevice`.
- **Uninitialized `vk_instance.devices[idx]` Release:** Never call `vkDestroyDevice()` before `ggml_backend_vk_release_device(idx)` has dropped `ggml-vulkan`'s `std::shared_ptr<vk_device_struct>` and destroyed all `ggml` pipelines/fences/pools.
- **Global Vulkan-Hpp Device Dispatcher Overwrite:** Never call `VULKAN_HPP_DEFAULT_DISPATCHER.init(device)` globally; keep it at `vk_instance.instance` scope and resolve per-device PFNs in `VknDeviceDispatch`.
- **Internal Scratch Buffers Blocking `set_device()`:** Release `vkshader`'s `_scratch_stats` / `_scratch_cdf` (and any similar module-level caches) via shutdown hooks before enforcing the `g_live_buffers.empty()` guard in `set_device()`.

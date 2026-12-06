# Upstream Vulkan 1.4.x & Full Compute Features TODO

Tracking plan for keeping `vkdata` up to date with **Vulkan 1.4.x** (currently `1.4.370`+) and exposing the full Vulkan compute & ML feature set while preserving `vkdata`'s **zero-template C core** and **Vulkan 1.2/1.3 runtime fallback** (for MoltenVK, older iGPUs, and older distros).

> **Design rule:** Every Vulkan 1.4 core feature and extension below must be **capability-gated** via `vknumpy.device_info()` with clean fallback to the existing Vulkan 1.3 baseline.

---

## Architectural Prerequisite: `VkInstance` / `VkDevice` Ownership

`vknumpy` owns `VkInstance` and `VkDevice` creation directly via [`cpp/vknumpy_context.h`](cpp/vknumpy_context.h) and [`cpp/vknumpy_context.cpp`](cpp/vknumpy_context.cpp), injecting the active handles into `ggml-vulkan` via [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py) and [`cpp/vknumpy_ggml.cpp`](cpp/vknumpy_ggml.cpp) with deterministic teardown and device switching.

- [x] **Decide device ownership strategy:**
  - **Path A (Incremental):** Extend [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py) (or upstream PRs to `llama.cpp`) to request `VK_API_VERSION_1_4` when supported and enable `VkPhysicalDeviceVulkan14Features` + additional compute extensions in `ggml_vk_get_device()`.
  - **Path B (Implemented — Long-term clean ownership):** Have `vknumpy` own `VkInstance` / `VkDevice` creation directly (`cpp/vknumpy_context.{h,cpp}`) and inject it into `ggml-vulkan`, VMA, `vknumpy_vk_direct`, `vkshader`, and `vkspatial` with deterministic teardown and `vknumpy.list_devices()` / `vknumpy.set_device(idx)`. See [`VULKAN_OWNERSHIP.md`](VULKAN_OWNERSHIP.md).

---

## Phase 1 — Vulkan 1.4.x Foundation (Headers, Caps, VMA, Compiler, CI)

- [ ] **Headers & Toolchain ([`pixi.toml`](pixi.toml)):**
  - Bump `vulkan-headers` floor to `>=1.4` (and keep `third_party/vulkan-include` tracking latest `KhronosGroup/Vulkan-Headers`).
  - Keep `spirv-headers`, `glslang`, and `shaderc` aligned for SPIR-V 1.6 + new extensions.
- [x] **Capability Probing ([`cpp/vknumpy_caps.cpp`](cpp/vknumpy_caps.cpp), [`cpp/vknumpy_ggml.h`](cpp/vknumpy_ggml.h), [`packages/vknumpy/device.py`](packages/vknumpy/device.py)):**
  - Detect `eff_api >= VK_API_VERSION_1_4` and chain `VkPhysicalDeviceVulkan14Features` / `VkPhysicalDeviceVulkan14Properties` (guarding against duplicate KHR/EXT structs when on 1.4, matching the existing `use_vk13` pattern).
  - Probe and expose 1.4 core + Tier 2/3 compute extensions in `VknDeviceCapabilities` and `vknumpy.device_info()`.
- [x] **VMA 1.4 Support ([`cpp/vknumpy_vma.cpp`](cpp/vknumpy_vma.cpp)):**
  - `vkn_vma_init` caps `vma_api` at `VK_API_VERSION_1_4` when the device's effective API is 1.4 (VMA `3.5.0` in [`cpp/vendor/vk_mem_alloc.h`](cpp/vendor/vk_mem_alloc.h)).
  - Sets `VMA_ALLOCATOR_CREATE_KHR_MAINTENANCE5_BIT` when `VK_KHR_maintenance5` is enabled. `VK_KHR_map_memory2` has no allocator flag in the vendored VMA, so nothing to enable there yet.
- [ ] **SPIR-V Compiler Target ([`packages/vknumpy/kernel.py`](packages/vknumpy/kernel.py), [`CMakeLists.txt`](CMakeLists.txt)):**
  - Replace hardcoded `--target-env vulkan1.1` in `_compile_glsl_to_spirv` (and default Vulkan 1.0 in `CMakeLists.txt`) with capability-selected `--target-env vulkan1.4` / `spirv1.6` (falling back to `vulkan1.3` / `vulkan1.1`).
  - Include target environment in the `~/.cache/vknumpy/spv/` disk cache key.
  - Evaluate switching from `subprocess.run(glslangValidator)` to in-process `libshaderc` (already in `pixi.toml`).
- [ ] **Headless Validation in CI:**
  - Add Vulkan Validation Layers + Mesa `lavapipe` (Vulkan 1.4) to CI to test 1.4 code paths and 1.3 fallbacks.

---

## Phase 2 — Fast Compute Dispatch & Pipeline Runtime

- [ ] **Push Descriptors (`VK_KHR_push_descriptor`, core in Vulkan 1.4) in [`cpp/vknumpy_vk_direct.cpp`](cpp/vknumpy_vk_direct.cpp):**
  - Use `vkCmdPushDescriptorSet` / `vkCmdPushDescriptorSet2` (`maintenance6`) in `vkn_dispatch_spv` to eliminate per-dispatch `VkDescriptorSet` allocation, `batch_pool` resets, and the 256-dispatch auto-flush cap.
- [ ] **256-Byte Push Constants ([`packages/vknumpy/fuse.py`](packages/vknumpy/fuse.py)):**
  - Replace hardcoded `_MAX_PC_SLOTS = 32` (128B) with dynamic sizing from `device_info()["max_push_constants_size"]` (Vulkan 1.4 guarantees `>= 256` bytes / 64 slots) to fuse larger multi-input & 4D-strided DAGs.
- [ ] **Inline Shader Modules & Persistent `VkPipelineCache` ([`cpp/vknumpy_vk_direct.cpp`](cpp/vknumpy_vk_direct.cpp)):**
  - Use `VK_KHR_maintenance5` (core in 1.4) inline `VkShaderModuleCreateInfo` in `create_dyn_pipeline`.
  - Persist a `VkPipelineCache` to `~/.cache/vknumpy/` instead of passing `VK_NULL_HANDLE` to `vkCreateComputePipelines`.
- [ ] **Specialization Constants & Subgroup Size Control:**
  - Extend `vkn_dispatch_spv` to accept specialization constants (for cooperative matrix shapes, workgroup sizes, tile dimensions).
  - Support `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` and `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`.
- [ ] **Synchronization2, Timeline Semaphores & Async Queues:**
  - Upgrade `vkn_dispatch_spv` from legacy `vkCmdPipelineBarrier` + `VkFence` + full `ggml_backend_synchronize` to `vkCmdPipelineBarrier2` + `vkQueueSubmit2` + timeline semaphores.
  - Support dedicated transfer queues / `VK_EXT_host_image_copy` (core in 1.4) for overlapping H2D/D2H transfers with compute.
- [ ] **Indirect Compute Dispatch & Buffer Device Address (BDA):**
  - Add `vkn_dispatch_spv_indirect` (`vkCmdDispatchIndirect`) for GPU-driven workgroup counts.
  - Expose `vkn_buf_device_address()` (already queried in `ggml_backend_vk_wrap_vma_buffer`) for pointer-based zero-descriptor shaders.

---

## Phase 3 — Vulkan 1.4 Core & High-Impact Compute / ML Extensions

### Vulkan 1.4 Core Compute Features
- [ ] **`VK_KHR_shader_subgroup_rotate`** — accelerate scans, reductions, stencils, and Radix-2 FFTs (`vknumpy.cub`, `vktime`).
- [ ] **`VK_KHR_shader_float_controls2` & `VK_KHR_shader_expect_assume`** — opt-in IEEE-754 strictness vs. fast-math mode (scientific computing vs. ML).
- [ ] **`VK_KHR_global_priority`** — high-priority compute queue selection.
- [ ] **`VK_EXT_pipeline_robustness`** — opt-in bounds-checking mode for kernel debugging, zero-overhead mode for release.
- [ ] **`VK_EXT_host_image_copy`** — fast CPU↔image upload/download for `vkshader` and vision pipelines.

### Matrix & Neural Hardware Extensions
- [ ] **`VK_KHR_cooperative_matrix`** — already probed in `vknumpy_caps.cpp`; wire into custom `vknumpy` / `vktorch` GEMM and FlashAttention shaders (not just `ggml-vulkan`).
- [ ] **`VK_EXT_cooperative_matrix_maintenance1`** *(Vulkan 1.4.359)* — reductions, per-element ops, type/use conversions, element-index-to-coordinate queries, and subgroup/workgroup-aware property queries for fused attention & epilogues.
- [ ] **`VK_NV_cooperative_matrix2`** — workgroup-scope cooperative matrices where supported.
- [ ] **`VK_EXT_cooperative_vector`** *(Vulkan 1.4.370)* — multi-vendor per-invocation matrix-vector multiplies & outer-product accumulation for small MLPs / neural shaders.

### Numeric Types, Atomics & Execution Control
- [ ] **`VK_EXT_shader_atomic_float` & `VK_EXT_shader_atomic_float2`** — native FP32/FP16/FP64 `atomicAdd`/`atomicMin`/`atomicMax` (replace CAS loops in histograms, `bincount`, `embedding_backward`, and `vksparse`).
- [ ] **`VK_KHR_shader_bfloat16`** — already probed; wire `bfloat16` dtype through `VknBuffer`, `ndarray`, and `vktorch`.
- [ ] **`VK_EXT_shader_float8`** — FP8 (`E4M3` / `E5M2`) storage & compute for quantized ML.
- [ ] **`VK_KHR_shader_atomic_int64`, `shaderInt64`, `shaderFloat64`** — 64-bit scientific compute (`vkscipy`, `vkquantum`).
- [ ] **`VK_EXT_shader_64bit_indexing`** — clean >4 GiB tensor indexing without manual hi/lo splits.
- [ ] **`VK_KHR_shader_maximal_reconvergence` & `VK_KHR_shader_quad_control`** — well-defined subgroup convergence semantics for warp-level algorithms.
- [ ] **`VK_KHR_compute_shader_derivatives`** — 2D finite differences / gradients directly in compute shaders.
- [ ] **`VK_KHR_shader_clock`** — per-invocation GPU cycle profiling.

### Python Frontend & Shader Language
- [ ] **Expand `@vnp.kernel` ([`packages/vknumpy/kernel.py`](packages/vknumpy/kernel.py)):** add `fp16`/`bf16`/`int8`/`fp8` dtypes, subgroup intrinsics (`subgroupAdd`, `subgroupShuffle`, `subgroupRotate`), float/int64 atomics, BDA pointers, and cooperative matrix/vector helpers.
- [ ] **Optional Slang Shader Frontend:** support Slang alongside GLSL for newer extensions (e.g., `VK_EXT_cooperative_vector`, `VK_EXT_descriptor_heap`) where Slang receives first-class vendor/Khronos support.

---

## Phase 4 — Next-Gen / Bleeding-Edge Extensions (2026+)

- [ ] **`VK_EXT_descriptor_heap`** *(Vulkan 1.4.340 / Roadmap 2026)* — direct GPU descriptor memory replacing descriptor sets/pools as NVIDIA/ANV/RADV drivers mature.
- [ ] **`VK_EXT_shader_object`** — dispatch compute shaders without monolithic `VkPipeline` objects.
- [ ] **`VK_EXT_device_generated_commands`** — GPU-driven indirect compute graphs to eliminate CPU dispatch loops in iterative sparse solvers (`cg`/`bicgstab`), graph `bfs`/`sssp`, and autoregressive LLM decode.
- [ ] **`VK_KHR_external_memory` & `VK_EXT_external_semaphore_drm_syncobj`** *(Vulkan 1.4.370)* — zero-copy buffer and timeline-semaphore interop with PyTorch, JAX, `wgpu`, and Linux DRM.

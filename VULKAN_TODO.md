# Upstream Vulkan 1.4.x & Full Compute Features TODO

Tracking plan for keeping `vkcascade` up to date with **Vulkan 1.4.x** (currently `1.4.370`+) and exposing the full Vulkan compute & ML feature set while preserving `vkcascade`'s **zero-template C core** and **Vulkan 1.2/1.3 runtime fallback** (for MoltenVK, older iGPUs, and older distros).

> **Design rule:** Every Vulkan 1.4 core feature and extension below must be **capability-gated** via `vknumbers.device_info()` with clean fallback to the existing Vulkan 1.3 baseline.

---

## Architectural Prerequisite: `VkInstance` / `VkDevice` Ownership

`vknumbers` owns `VkInstance` and `VkDevice` creation directly via [`cpp/vknumbers_context.h`](cpp/vknumbers_context.h) and [`cpp/vknumbers_context.cpp`](cpp/vknumbers_context.cpp), injecting the active handles into `ggml-vulkan` via [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py) and [`cpp/vknumbers_ggml.cpp`](cpp/vknumbers_ggml.cpp) with deterministic teardown and device switching.

- [x] **Decide device ownership strategy:**
  - **Path A (Incremental):** Extend [`scripts/patch_ggml_vulkan.py`](scripts/patch_ggml_vulkan.py) (or upstream PRs to `llama.cpp`) to request `VK_API_VERSION_1_4` when supported and enable `VkPhysicalDeviceVulkan14Features` + additional compute extensions in `ggml_vk_get_device()`.
  - **Path B (Implemented — Long-term clean ownership):** Have `vknumbers` own `VkInstance` / `VkDevice` creation directly (`cpp/vknumbers_context.{h,cpp}`) and inject it into `ggml-vulkan`, VMA, `vknumbers_vk_direct`, `vkshader`, and `vkspatial` with deterministic teardown and `vknumbers.list_devices()` / `vknumbers.set_device(idx)`. See [`VULKAN_OWNERSHIP.md`](VULKAN_OWNERSHIP.md).

---

## Phase 1 — Vulkan 1.4.x Foundation (Headers, Caps, VMA, Compiler, CI)

- [x] **Headers & Toolchain ([`pixi.toml`](pixi.toml), [`CMakeLists.txt`](CMakeLists.txt)):**
  - Installed `libvulkan-headers >= 1.4` (`1.4.363`), `vulkan-validation-layers >= 1.4`, and `mesa-lavapipe >= 26` in `pixi.toml` alongside `spirv-headers >= 1.4`, `glslang >= 15`, and `shaderc 2026.4` (keeping `third_party/vulkan-include` auto-detection in `CMakeLists.txt` for non-Pixi builds), with `pixi run test-vvl` and `pixi run test-lavapipe` tasks for local validation.
- [x] **Capability Probing ([`cpp/vknumbers_caps.cpp`](cpp/vknumbers_caps.cpp), [`cpp/vknumbers_ggml.h`](cpp/vknumbers_ggml.h), [`packages/vknumbers/device.py`](packages/vknumbers/device.py)):**
  - Detect `eff_api >= VK_API_VERSION_1_4` and chain `VkPhysicalDeviceVulkan14Features` / `VkPhysicalDeviceVulkan14Properties` (guarding against duplicate KHR/EXT structs when on 1.4, matching the existing `use_vk13` pattern).
  - Probe and expose 1.4 core + Tier 2/3 compute extensions in `VknDeviceCapabilities` and `vknumbers.device_info()`.
- [x] **VMA 1.4 Support ([`cpp/vknumbers_vma.cpp`](cpp/vknumbers_vma.cpp)):**
  - `vkn_vma_init` caps `vma_api` at `VK_API_VERSION_1_4` when the device's effective API is 1.4 (VMA `3.5.0` in [`cpp/vendor/vk_mem_alloc.h`](cpp/vendor/vk_mem_alloc.h)).
  - Sets `VMA_ALLOCATOR_CREATE_KHR_MAINTENANCE5_BIT` when `VK_KHR_maintenance5` is enabled. `VK_KHR_map_memory2` has no allocator flag in the vendored VMA, so nothing to enable there yet.
- [x] **SPIR-V Compiler Target ([`packages/vknumbers/kernel.py`](packages/vknumbers/kernel.py), [`packages/vknumbers/fuse.py`](packages/vknumbers/fuse.py), [`CMakeLists.txt`](CMakeLists.txt)):**
  - Replaced hardcoded `--target-env vulkan1.1` with capability-selected `resolve_spirv_target_env()` (`vulkan1.4`/`vulkan1.3` -> SPIR-V 1.6, `vulkan1.2` -> SPIR-V 1.5, `vulkan1.1` -> SPIR-V 1.3), and added `VKN_SHADER_TARGET_ENV` (default `vulkan1.2`) for AOT shaders in `CMakeLists.txt`.
  - Partitioned memory and `~/.cache/vknumbers/spv/` disk cache keys by target environment (`{target_env}_{sha256}`).
  - Switched runtime compilation to in-process `libshaderc` (`ctypes`) with automatic fallback to `glslangValidator`.
- [x] **Headless Validation in CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`cpp/vknumbers_context.cpp`](cpp/vknumbers_context.cpp)):**
  - Enabled `VKCASCADE_ALLOW_CPU_VULKAN=1` + `VKCASCADE_REQUIRE_GPU=1` on `VK_LAYER_KHRONOS_validation` + Mesa `lavapipe` in CI so tests actually run on Lavapipe instead of skipping.
  - Added `VKCASCADE_MAX_API_VERSION` cap in `vknumbers_context.cpp` and a dedicated CI step exercising `VKCASCADE_MAX_API_VERSION=1.3` fallback paths under validation layers.

---

## Phase 2 — Fast Compute Dispatch & Pipeline Runtime

- [x] **Push Descriptors (`VK_KHR_push_descriptor`, core in Vulkan 1.4) in [`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp):**
  - Uses `cmdPushDescriptorSet2` (`maintenance6`) / `cmdPushDescriptorSet` in `vkn_dispatch_spv` and `dispatch_direct` when `khr_push_descriptor` is active (with automatic fallback to descriptor pools when disabled or `num_bufs > maxPushDescriptors`), eliminating per-dispatch `VkDescriptorSet` allocation, `batch_pool` resets, and the 256-dispatch auto-flush cap.
- [x] **256-Byte Push Constants ([`packages/vknumbers/fuse.py`](packages/vknumbers/fuse.py)):**
  - Replaced hardcoded `_MAX_PC_SLOTS = 32` (128B) with dynamic `max_push_constant_slots()` derived from `caps.max_push_constants_size` (256B / 64 slots on Vulkan 1.4 GPUs, clamped to `[32, 256]`, with `VKCASCADE_MAX_PUSH_CONSTANT_BYTES` override and device-reset invalidation).
- [x] **Inline Shader Modules & Persistent `VkPipelineCache` ([`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp)):**
  - Uses `VK_KHR_maintenance5` inline `VkShaderModuleCreateInfo` via `VkPipelineShaderStageCreateInfo::pNext` in `create_pipeline` and `create_dyn_pipeline` (skipping `vkCreateShaderModule`), with automatic fallback when unavailable.
  - Persists per-GPU/driver/UUID `VkPipelineCache` binaries under `~/.cache/vknumbers/pipeline_cache/` (atomic temp write + `VKNUMPY_PIPELINE_CACHE_DIR` override) instead of passing `VK_NULL_HANDLE` to `vkCreateComputePipelines`.
- [x] **Specialization Constants & Subgroup Size Control ([`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp), [`packages/vknumbers/kernel.py`](packages/vknumbers/kernel.py)):**
  - Extended `vkn_dispatch_spv_ex` / `dispatch_spv_gpu` with `VknSpecMapEntry` / `VknDispatchOptions` specialization constants (cached per specialization key in `dyn_cache`) and `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` + `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` (wired into `@vnp.kernel` and chained cleanly alongside `VkShaderModuleCreateInfo`, with out-of-range fallback).
- [x] **Synchronization2, Timeline Semaphores & Async Queues ([`cpp/vknumbers_context.cpp`](cpp/vknumbers_context.cpp), [`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp), [`cpp/vknumbers_transfer.cpp`](cpp/vknumbers_transfer.cpp)):**
  - Upgraded `vkn_dispatch_spv*` and `dispatch_direct` to `vkCmdPipelineBarrier2` + `vkQueueSubmit2` + double-buffered command buffers with `VK_KHR_timeline_semaphore` (`vkn_spv_submit_async`, `vkn_spv_wait_timeline`), GGML epoch tracking (`ggml_syncs_skipped`), and automatic legacy `VkFence`/`VkSubmitInfo` fallback.
  - Added async transfer queue (`vkn_buf_upload_async` / `vkn_buf_download_async` / GPU-side compute wait via timeline semaphore) and `HostImage2D` (`VK_EXT_host_image_copy` direct host-to-image/image-to-host copies with staging buffer fallback).
- [x] **Indirect Compute Dispatch & Buffer Device Address (BDA) ([`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp), [`packages/vknumbers/ndarray.py`](packages/vknumbers/ndarray.py)):**
  - Added `vkn_dispatch_spv_indirect` / `VulkanKernel.dispatch_indirect` (`vkCmdDispatchIndirect` with `DRAW_INDIRECT` barriers and `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT` in VMA) for GPU-driven workgroup counts.
  - Exposed `vkn_buf_device_address` / `ndarray.device_address` and zero-descriptor pipeline support (`num_bufs == 0`) for pointer-based `GL_EXT_buffer_reference` shaders.

---

## Phase 3 — Vulkan 1.4 Core & High-Impact Compute / ML Extensions

### Vulkan 1.4 Core Compute Features
- [x] **`VK_KHR_shader_subgroup_rotate`** — accelerate scans, reductions, stencils, and Radix-2 FFTs (`vknumbers.cub`, `vktime`).
  - Wired `subgroupRotate` 2-barrier tile scans in [`packages/vknumbers/cub.py`](packages/vknumbers/cub.py) (`uses_subgroup_rotate()`) and `subgroupClusteredRotate` Radix-2 FFT (`fft`, `ifft`, `rfft`, GPU `periodogram`) in [`packages/vktime/spectral.py`](packages/vktime/spectral.py) with `VKCASCADE_DISABLE_SUBGROUP_ROTATE` / Vulkan 1.3 fallbacks.
- [x] **`VK_KHR_shader_float_controls2` & `VK_KHR_shader_expect_assume`** — opt-in IEEE-754 strictness vs. fast-math mode (scientific computing vs. ML).
  - Added [`packages/vknumbers/_spirv_rewrite.py`](packages/vknumbers/_spirv_rewrite.py) (`SPV_KHR_float_controls2` `FPFastMathDefault`), `assume`/`expect` builtins (`GL_EXT_expect_assume`), and `fp_mode` (`"default"`, `"strict"`, `"fast"`, `"contract"`) + `expect_assume` across `vnp.fuse()`, `@vnp.kernel`, and `SlangKernel`.
- [x] **`VK_KHR_global_priority`** — high-priority compute queue selection.
  - Added `VkQueueFamilyGlobalPriorityProperties` query, `VKCASCADE_QUEUE_PRIORITY` (`low`/`medium`/`high`/`realtime`) selection with clamping & `VK_ERROR_NOT_PERMITTED` -> `MEDIUM` retry fallback in [`cpp/vknumbers_context.cpp`](cpp/vknumbers_context.cpp), and priority telemetry in `spv_runtime_info()`.
- [x] **`VK_EXT_pipeline_robustness`** — opt-in bounds-checking mode for kernel debugging, zero-overhead mode for release.
  - Added `VknRobustnessMode` (`DEFAULT`/`OFF`/`BOUNDS`) + `VkPipelineRobustnessCreateInfo` pipeline chaining in [`cpp/vknumbers_vk_direct.cpp`](cpp/vknumbers_vk_direct.cpp), `VKCASCADE_PIPELINE_ROBUSTNESS`, and `robustness=` across `dispatch_spv_*`, `@vnp.kernel`, `vnp.fuse`, and `SlangKernel`.
- [x] **`VK_EXT_host_image_copy`** — fast CPU↔image upload/download for `vkshader` and vision pipelines.
  - Added `vkn_image2d_copy_from_buffer` / `vkn_image2d_copy_to_buffer` in [`cpp/vknumbers_transfer.cpp`](cpp/vknumbers_transfer.cpp) and pooled `HostImage2D` RGBA I/O (`upload_rgba_gpu`, `download_rgba_gpu`, `image_io_info`) in [`packages/vkshader/_backend.py`](packages/vkshader/_backend.py) wired through `shade()`, `hdr_bloom()`, `render_3d()`, and basemap uploads.

### Matrix & Neural Hardware Extensions
- [ ] **`VK_KHR_cooperative_matrix`** — already probed in `vknumbers_caps.cpp`; wire into custom `vknumbers` / `vktensors` GEMM and FlashAttention shaders (not just `ggml-vulkan`).
- [ ] **`VK_EXT_cooperative_matrix_maintenance1`** *(Vulkan 1.4.359)* — reductions, per-element ops, type/use conversions, element-index-to-coordinate queries, and subgroup/workgroup-aware property queries for fused attention & epilogues.
- [ ] **`VK_NV_cooperative_matrix2`** — workgroup-scope cooperative matrices where supported.
- [ ] **`VK_EXT_cooperative_vector`** *(Vulkan 1.4.370)* — multi-vendor per-invocation matrix-vector multiplies & outer-product accumulation for small MLPs / neural shaders.

### Numeric Types, Atomics & Execution Control
- [x] **`VK_EXT_shader_atomic_float` & `VK_EXT_shader_atomic_float2`** — native FP32/FP16/FP64 `atomicAdd`/`atomicMin`/`atomicMax` (replace CAS loops in histograms, `bincount`, `embedding_backward`, and `vksparse`).
  - Wired `shaderBufferFloat32Atomics`, `shaderSharedFloat32Atomics`, `shaderBufferFloat32AtomicMinMax`, `shaderSharedFloat32AtomicMinMax`, `shaderBufferFloat64AtomicMinMax`, `bincount_wf32_atomic.comp`, `vktensors.fused_embedding_backward`, `vkmodels._hist_gpu.build_node_histograms`, and `@vnp.kernel` with automatic portable `atomicCompSwap` CAS fallback when unsupported or disabled via `VKCASCADE_DISABLE_ATOMIC_FLOAT=1`.
- [ ] **`VK_KHR_shader_bfloat16`** — already probed; wire `bfloat16` dtype through `VknBuffer`, `ndarray`, and `vktensors`.
- [ ] **`VK_EXT_shader_float8`** — FP8 (`E4M3` / `E5M2`) storage & compute for quantized ML.
- [x] **`VK_KHR_shader_atomic_int64`, `shaderInt64`, `shaderFloat64`** — 64-bit scientific compute (`vkmath`, `vkquantum`).
  - Enabled device features (`shaderFloat64`, `shaderInt64`, `shaderBufferInt64Atomics`, `shaderSharedInt64Atomics`), added native FP64 `complex128`/`float64` simulation + GPU reductions in `vkquantum.StateVector`, FP64 `erf`/`erfc` in `vkmath.special`, and `f64`/`i64`/`u64` + 64-bit atomics in `@vnp.kernel`.
- [ ] **`VK_EXT_shader_64bit_indexing`** — clean >4 GiB tensor indexing without manual hi/lo splits.
- [x] **`VK_KHR_shader_maximal_reconvergence` & `VK_KHR_shader_quad_control`** — well-defined subgroup convergence semantics for warp-level algorithms.
  - Enabled device features (`VKCASCADE_DISABLE_MAXIMAL_RECONVERGENCE` / `VKCASCADE_DISABLE_QUAD_CONTROL` toggles) and added `maximal_reconvergence=True`, `subgroup_quad_all`, `subgroup_quad_any`, and `subgroup_quad_*` to `@vnp.kernel`.
- [x] **`VK_KHR_compute_shader_derivatives`** — 2D finite differences / gradients directly in compute shaders.
  - Enabled `computeDerivativeGroupQuads` / `computeDerivativeGroupLinear` (`VKCASCADE_DISABLE_COMPUTE_DERIVATIVES` toggle), added `vkmath.ndimage.gradient_2d` (HW quad derivatives + bit-exact fallback), and exposed `derivative_group` / `dFdx` / `dFdxFine` / `dFdy` / `dFdyFine` / `fwidth` in `@vnp.kernel`.
- [x] **`VK_KHR_shader_clock`** — per-invocation GPU cycle profiling.
  - Enabled subgroup & device shader clock features (`VKCASCADE_DISABLE_SHADER_CLOCK` toggle), exposed telemetry in `spv_runtime_info()`, and added `shader_clock()` / `shader_clock_device()` to `@vnp.kernel`.

### Python Frontend & Shader Language
- [ ] **Expand `@vnp.kernel` ([`packages/vknumbers/kernel.py`](packages/vknumbers/kernel.py)):** add `fp16`/`bf16`/`int8`/`fp8` dtypes, subgroup intrinsics (`subgroupAdd`, `subgroupShuffle`, `subgroupRotate`), float/int64 atomics, BDA pointers, and cooperative matrix/vector helpers.
  - Implemented `fp16`/`int8`/`uint8`/`fp64`/`int64`/`uint64` dtypes, subgroup ops (`subgroup_add`, `subgroup_inclusive_add`, `subgroup_shuffle*`, `subgroup_rotate`, `subgroup_clustered_rotate`, `subgroup_quad_*`), float/int64 atomics with CAS fallback, zero-descriptor BDA pointers (`*_ptr`), `shader_clock*`, `maximal_reconvergence`, and `derivative_group` (remaining: hardware-gated `bf16`/`fp8` and cooperative matrix/vector helpers).
- [x] **Optional Slang Shader Frontend:** support Slang alongside GLSL for newer extensions (e.g., `VK_EXT_cooperative_vector`, `VK_EXT_descriptor_heap`) where Slang receives first-class vendor/Khronos support.
  - Added `shader-slang` (`>=2026.14`) to `pixi.toml`, [`packages/vknumbers/slang.py`](packages/vknumbers/slang.py) (`slang_kernel`, `load_slang_kernel`, `compile_slang_to_spirv`, reflection + target-keyed disk cache, push descriptors, specialization constants, subgroup control, indirect dispatch, and zero-descriptor BDA pointers), unified `@vnp.kernel(backend="auto"|"glsl"|"slang", autodiff=True, structs=...)` Python-to-Slang + reverse-mode `bwd_diff` transpilation in [`packages/vknumbers/_kernel_slang.py`](packages/vknumbers/_kernel_slang.py), [`tests/test_slang.py`](tests/test_slang.py), and [`tests/test_kernel_slang.py`](tests/test_kernel_slang.py).

---

## Phase 4 — Next-Gen / Bleeding-Edge Extensions (2026+)

- [ ] **`VK_EXT_descriptor_heap`** *(Vulkan 1.4.340 / Roadmap 2026)* — direct GPU descriptor memory replacing descriptor sets/pools as NVIDIA/ANV/RADV drivers mature.
- [ ] **`VK_EXT_shader_object`** — dispatch compute shaders without monolithic `VkPipeline` objects.
- [ ] **`VK_EXT_device_generated_commands`** — GPU-driven indirect compute graphs to eliminate CPU dispatch loops in iterative sparse solvers (`cg`/`bicgstab`), graph `bfs`/`sssp`, and autoregressive LLM decode.
- [ ] **`VK_KHR_external_memory` & `VK_EXT_external_semaphore_drm_syncobj`** *(Vulkan 1.4.370)* — zero-copy buffer and timeline-semaphore interop with PyTorch, JAX, `wgpu`, and Linux DRM.

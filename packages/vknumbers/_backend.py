"""Low-level ctypes bridge to libvkcore.so (llama.cpp ggml-vulkan backend)."""

from __future__ import annotations

import atexit
import ctypes
import json
import os
import sys
import threading
from pathlib import Path
from typing import Optional
import numpy as _np

# Dtypes matching cpp/vknumbers_ggml.h
VKN_DTYPE_F32 = 0
VKN_DTYPE_F16 = 1
VKN_DTYPE_I32 = 2

# Binary ops
VKN_BIN_ADD = 0
VKN_BIN_SUB = 1
VKN_BIN_MUL = 2
VKN_BIN_DIV = 3
VKN_BIN_MAX = 4
VKN_BIN_MIN = 5
VKN_BIN_GT  = 6
VKN_BIN_LT  = 7
VKN_BIN_GE  = 8
VKN_BIN_LE  = 9
VKN_BIN_EQ  = 10
VKN_BIN_NE  = 11

# ncnn op enums (matching third_party/ncnn/src/layer/{unaryop,binaryop,reduction}.h)
NCNN_UNARY_RSQRT = 6
NCNN_UNARY_ASIN  = 12
NCNN_UNARY_ACOS  = 13
NCNN_UNARY_ATAN  = 14
NCNN_UNARY_ASINH = 23

NCNN_BIN_MAX          = 4
NCNN_BIN_MIN          = 5
NCNN_BIN_POW          = 6
NCNN_BIN_ATAN2        = 10
NCNN_BIN_FMOD         = 12
NCNN_BIN_LOGADDEXP    = 14
NCNN_BIN_FLOOR_DIVIDE = 15
NCNN_BIN_REMAINDER    = 17

NCNN_REDUCE_MAX       = 4
NCNN_REDUCE_MIN       = 5
NCNN_REDUCE_PROD      = 6
NCNN_REDUCE_LOGSUMEXP = 10

# Unary ops
VKN_UNARY_NEG     = 0
VKN_UNARY_ABS     = 1
VKN_UNARY_SQR     = 2
VKN_UNARY_SQRT    = 3
VKN_UNARY_EXP     = 4
VKN_UNARY_LOG     = 5
VKN_UNARY_SIN     = 6
VKN_UNARY_COS     = 7
VKN_UNARY_TANH    = 8
VKN_UNARY_RELU    = 9
VKN_UNARY_SIGMOID = 10
VKN_UNARY_SILU    = 11
VKN_UNARY_GELU    = 12
VKN_UNARY_FLOOR   = 13
VKN_UNARY_CEIL    = 14
VKN_UNARY_ROUND   = 15
VKN_UNARY_TRUNC   = 16
VKN_UNARY_SGN     = 17
VKN_UNARY_EXPM1   = 18
VKN_UNARY_STEP    = 19

# Triangular mask types
VKN_TRI_UPPER_DIAG = 0
VKN_TRI_UPPER      = 1
VKN_TRI_LOWER_DIAG = 2
VKN_TRI_LOWER      = 3

NP_TO_VKN_DTYPE = {
    _np.dtype(_np.float32): VKN_DTYPE_F32,
    _np.dtype(_np.float16): VKN_DTYPE_F16,
    _np.dtype(_np.int32):   VKN_DTYPE_I32,
}

VKN_TO_NP_DTYPE = {
    VKN_DTYPE_F32: _np.dtype(_np.float32),
    VKN_DTYPE_F16: _np.dtype(_np.float16),
    VKN_DTYPE_I32: _np.dtype(_np.int32),
}

NATIVE_FLOAT_DTYPES = (_np.dtype(_np.float32), _np.dtype(_np.float16))
NATIVE_DTYPES = (_np.dtype(_np.float32), _np.dtype(_np.float16), _np.dtype(_np.int32))

VKN_MAX_COOPMAT_SHAPES = 32


class VknVmaStatsC(ctypes.Structure):
    _fields_ = [
        ("active", ctypes.c_int32),
        ("block_count", ctypes.c_uint32),
        ("allocation_count", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("block_bytes", ctypes.c_uint64),
        ("allocation_bytes", ctypes.c_uint64),
        ("total_allocs", ctypes.c_uint64),
        ("total_frees", ctypes.c_uint64),
    ]


class VknVmaBufferInfoC(ctypes.Structure):
    _fields_ = [
        ("memory_type_index", ctypes.c_uint32),
        ("heap_index", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("allocation_size", ctypes.c_uint64),
        ("allocation_offset", ctypes.c_uint64),
        ("heap_size", ctypes.c_uint64),
        ("heap_usage", ctypes.c_uint64),
        ("heap_budget", ctypes.c_uint64),
        ("is_device_local", ctypes.c_int32),
        ("is_host_visible", ctypes.c_int32),
        ("is_host_coherent", ctypes.c_int32),
        ("is_host_cached", ctypes.c_int32),
        ("is_mapped", ctypes.c_int32),
        ("_pad2", ctypes.c_int32),
    ]


class VknCoopMatShapeC(ctypes.Structure):
    _fields_ = [
        ("m", ctypes.c_uint32),
        ("n", ctypes.c_uint32),
        ("k", ctypes.c_uint32),
        ("a_type", ctypes.c_uint32),
        ("b_type", ctypes.c_uint32),
        ("c_type", ctypes.c_uint32),
        ("result_type", ctypes.c_uint32),
        ("saturating", ctypes.c_int32),
        ("scope", ctypes.c_int32),
    ]


class VknDeviceCapabilitiesC(ctypes.Structure):
    _fields_ = [
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("device_type", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("driver_id", ctypes.c_uint32),
        ("driver_version", ctypes.c_uint32),
        ("vendor_name", ctypes.c_char * 32),
        ("driver_name", ctypes.c_char * 256),
        ("driver_info", ctypes.c_char * 256),
        ("architecture", ctypes.c_char * 64),
        ("subgroup_size", ctypes.c_uint32),
        ("min_subgroup_size", ctypes.c_uint32),
        ("max_subgroup_size", ctypes.c_uint32),
        ("max_compute_shared_memory_size", ctypes.c_uint32),
        ("max_compute_workgroup_invocations", ctypes.c_uint32),
        ("max_push_constants_size", ctypes.c_uint32),
        ("uma", ctypes.c_int32),
        ("rebar", ctypes.c_int32),
        ("buffer_device_address", ctypes.c_int32),
        ("vma_active", ctypes.c_int32),
        ("fp16_compute", ctypes.c_int32),
        ("int8_compute", ctypes.c_int32),
        ("bf16_compute", ctypes.c_int32),
        ("coopmat_ext", ctypes.c_int32),
        ("coopmat_supported", ctypes.c_int32),
        ("coopmat_enabled", ctypes.c_int32),
        ("coopmat2_ext", ctypes.c_int32),
        ("coopmat_fp16_f32", ctypes.c_int32),
        ("coopmat_fp16_f16", ctypes.c_int32),
        ("coopmat_bf16_f32", ctypes.c_int32),
        ("coopmat_int8_int32", ctypes.c_int32),
        ("coopmat_shape_count", ctypes.c_uint32),
        ("coopmat_shapes", VknCoopMatShapeC * VKN_MAX_COOPMAT_SHAPES),
        ("dp4a_ext", ctypes.c_int32),
        ("dp4a_feature", ctypes.c_int32),
        ("dp4a_supported", ctypes.c_int32),
        ("dp4a_signed", ctypes.c_int32),
        ("dp4a_unsigned", ctypes.c_int32),
        ("dp4a_mixed", ctypes.c_int32),
        ("dp4a_8bit_signed", ctypes.c_int32),
        ("dp4a_8bit_unsigned", ctypes.c_int32),
        ("dp4a_enabled", ctypes.c_int32),
        ("effective_api_version", ctypes.c_uint32),
        ("vk13_enabled", ctypes.c_int32),
        ("vk14_enabled", ctypes.c_int32),
        ("max_push_descriptors", ctypes.c_uint32),
        ("synchronization2", ctypes.c_int32),
        ("maintenance4", ctypes.c_int32),
        ("subgroup_size_control", ctypes.c_int32),
        ("compute_full_subgroups", ctypes.c_int32),
        ("timeline_semaphore", ctypes.c_int32),
        ("push_descriptor", ctypes.c_int32),
        ("push_descriptor_enabled", ctypes.c_int32),
        ("maintenance5", ctypes.c_int32),
        ("maintenance5_enabled", ctypes.c_int32),
        ("maintenance6", ctypes.c_int32),
        ("maintenance6_enabled", ctypes.c_int32),
        ("shader_subgroup_rotate", ctypes.c_int32),
        ("shader_subgroup_rotate_clustered", ctypes.c_int32),
        ("shader_float_controls2", ctypes.c_int32),
        ("shader_expect_assume", ctypes.c_int32),
        ("host_image_copy", ctypes.c_int32),
        ("pipeline_robustness", ctypes.c_int32),
        ("global_priority_query", ctypes.c_int32),
        ("fp64_compute", ctypes.c_int32),
        ("int64_compute", ctypes.c_int32),
        ("int64_atomics", ctypes.c_int32),
        ("fp8_compute", ctypes.c_int32),
        ("fp8_coopmat", ctypes.c_int32),
        ("shader_atomic_float32_add", ctypes.c_int32),
        ("shader_atomic_float16_add", ctypes.c_int32),
        ("shader_atomic_float32_minmax", ctypes.c_int32),
        ("shader_atomic_float64_add", ctypes.c_int32),
        ("shader_64bit_indexing", ctypes.c_int32),
        ("coopmat_maintenance1", ctypes.c_int32),
        ("cooperative_vector", ctypes.c_int32),
        ("shader_maximal_reconvergence", ctypes.c_int32),
        ("shader_quad_control", ctypes.c_int32),
        ("compute_shader_derivatives", ctypes.c_int32),
        ("shader_clock", ctypes.c_int32),
        ("workgroup_memory_explicit_layout", ctypes.c_int32),
        ("descriptor_heap", ctypes.c_int32),
        ("shader_object", ctypes.c_int32),
        ("device_generated_commands", ctypes.c_int32),
        ("external_memory", ctypes.c_int32),
    ]


class VknRawCapProbeC(ctypes.Structure):
    _fields_ = [
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("device_type", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("driver_id", ctypes.c_uint32),
        ("driver_version", ctypes.c_uint32),
        ("driver_name", ctypes.c_char * 256),
        ("driver_info", ctypes.c_char * 256),
        ("subgroup_size", ctypes.c_uint32),
        ("min_subgroup_size", ctypes.c_uint32),
        ("max_subgroup_size", ctypes.c_uint32),
        ("max_compute_shared_memory_size", ctypes.c_uint32),
        ("max_compute_workgroup_invocations", ctypes.c_uint32),
        ("max_push_constants_size", ctypes.c_uint32),
        ("amd_wavefronts_per_simd", ctypes.c_uint32),
        ("nv_shader_warps_per_sm", ctypes.c_uint32),
        ("ext_shader_float8", ctypes.c_int32),
        ("uma", ctypes.c_int32),
        ("rebar", ctypes.c_int32),
        ("buffer_device_address", ctypes.c_int32),
        ("vma_active", ctypes.c_int32),
        ("fp16_compute", ctypes.c_int32),
        ("int8_compute", ctypes.c_int32),
        ("bf16_compute", ctypes.c_int32),
        ("ext_coopmat", ctypes.c_int32),
        ("feat_coopmat", ctypes.c_int32),
        ("coopmat_supported_stages", ctypes.c_uint32),
        ("ext_coopmat2", ctypes.c_int32),
        ("coopmat_enabled", ctypes.c_int32),
        ("raw_shape_count", ctypes.c_uint32),
        ("raw_shapes", VknCoopMatShapeC * VKN_MAX_COOPMAT_SHAPES),
        ("ext_integer_dot_product", ctypes.c_int32),
        ("feat_integer_dot_product", ctypes.c_int32),
        ("accel_4x8_signed", ctypes.c_int32),
        ("accel_4x8_unsigned", ctypes.c_int32),
        ("accel_4x8_mixed", ctypes.c_int32),
        ("accel_8_signed", ctypes.c_int32),
        ("accel_8_unsigned", ctypes.c_int32),
        ("dp4a_enabled", ctypes.c_int32),
        ("effective_api_version", ctypes.c_uint32),
        ("vk13_enabled", ctypes.c_int32),
        ("vk14_enabled", ctypes.c_int32),
        ("max_push_descriptors", ctypes.c_uint32),
        ("synchronization2", ctypes.c_int32),
        ("maintenance4", ctypes.c_int32),
        ("subgroup_size_control", ctypes.c_int32),
        ("compute_full_subgroups", ctypes.c_int32),
        ("timeline_semaphore", ctypes.c_int32),
        ("push_descriptor", ctypes.c_int32),
        ("push_descriptor_enabled", ctypes.c_int32),
        ("maintenance5", ctypes.c_int32),
        ("maintenance5_enabled", ctypes.c_int32),
        ("maintenance6", ctypes.c_int32),
        ("maintenance6_enabled", ctypes.c_int32),
        ("shader_subgroup_rotate", ctypes.c_int32),
        ("shader_subgroup_rotate_clustered", ctypes.c_int32),
        ("shader_float_controls2", ctypes.c_int32),
        ("shader_expect_assume", ctypes.c_int32),
        ("host_image_copy", ctypes.c_int32),
        ("pipeline_robustness", ctypes.c_int32),
        ("global_priority_query", ctypes.c_int32),
        ("fp64_compute", ctypes.c_int32),
        ("int64_compute", ctypes.c_int32),
        ("int64_atomics", ctypes.c_int32),
        ("fp8_compute", ctypes.c_int32),
        ("fp8_coopmat", ctypes.c_int32),
        ("shader_atomic_float32_add", ctypes.c_int32),
        ("shader_atomic_float16_add", ctypes.c_int32),
        ("shader_atomic_float32_minmax", ctypes.c_int32),
        ("shader_atomic_float64_add", ctypes.c_int32),
        ("shader_64bit_indexing", ctypes.c_int32),
        ("coopmat_maintenance1", ctypes.c_int32),
        ("cooperative_vector", ctypes.c_int32),
        ("shader_maximal_reconvergence", ctypes.c_int32),
        ("shader_quad_control", ctypes.c_int32),
        ("compute_shader_derivatives", ctypes.c_int32),
        ("shader_clock", ctypes.c_int32),
        ("workgroup_memory_explicit_layout", ctypes.c_int32),
        ("descriptor_heap", ctypes.c_int32),
        ("shader_object", ctypes.c_int32),
        ("device_generated_commands", ctypes.c_int32),
        ("external_memory", ctypes.c_int32),
    ]


class VknDeviceSummaryC(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("device_type", ctypes.c_uint32),
        ("api_version", ctypes.c_uint32),
        ("driver_id", ctypes.c_uint32),
        ("total_memory_bytes", ctypes.c_uint64),
        ("free_memory_bytes", ctypes.c_uint64),
        ("uma", ctypes.c_int32),
        ("rebar", ctypes.c_int32),
        ("is_active", ctypes.c_int32),
        ("name", ctypes.c_char * 256),
        ("vendor_name", ctypes.c_char * 32),
        ("driver_name", ctypes.c_char * 256),
        ("architecture", ctypes.c_char * 64),
    ]


VKN_IMG_RGBA8_UNORM = 0
VKN_IMG_R32_SFLOAT = 1
VKN_IMG_RGBA32_SFLOAT = 2

VKN_ROBUSTNESS_DEFAULT = 0
VKN_ROBUSTNESS_OFF = 1
VKN_ROBUSTNESS_BOUNDS = 2

_ROBUSTNESS_MODES = {
    "default": VKN_ROBUSTNESS_DEFAULT,
    "off": VKN_ROBUSTNESS_OFF,
    "disabled": VKN_ROBUSTNESS_OFF,
    "bounds": VKN_ROBUSTNESS_BOUNDS,
    "debug": VKN_ROBUSTNESS_BOUNDS,
    "robust": VKN_ROBUSTNESS_BOUNDS,
}

_GLOBAL_PRIORITY_NAMES = {
    128: "low",
    256: "medium",
    512: "high",
    1024: "realtime",
}


def _parse_robustness(mode: object) -> int:
    if mode is None:
        return VKN_ROBUSTNESS_DEFAULT
    if isinstance(mode, bool):
        return VKN_ROBUSTNESS_BOUNDS if mode else VKN_ROBUSTNESS_OFF
    if isinstance(mode, int):
        if mode in (VKN_ROBUSTNESS_DEFAULT, VKN_ROBUSTNESS_OFF, VKN_ROBUSTNESS_BOUNDS):
            return int(mode)
        raise ValueError(f"Unsupported robustness integer mode={mode!r}; expected 0, 1, or 2")
    key = str(mode).strip().lower()
    if key in _ROBUSTNESS_MODES:
        return _ROBUSTNESS_MODES[key]
    raise ValueError(
        f"Unsupported robustness={mode!r}; expected 'default', 'off', or 'bounds'"
    )


class VknSpecMapEntryC(ctypes.Structure):
    _fields_ = [
        ("constant_id", ctypes.c_uint32),
        ("offset", ctypes.c_uint32),
        ("size", ctypes.c_size_t),
    ]


class VknDispatchOptionsC(ctypes.Structure):
    _fields_ = [
        ("spec_entries", ctypes.POINTER(VknSpecMapEntryC)),
        ("spec_entry_count", ctypes.c_uint32),
        ("spec_data", ctypes.c_void_p),
        ("spec_data_bytes", ctypes.c_size_t),
        ("required_subgroup_size", ctypes.c_uint32),
        ("require_full_subgroups", ctypes.c_int32),
        ("robustness_mode", ctypes.c_int32),
        ("entry_point", ctypes.c_char_p),
        ("binding_numbers", ctypes.POINTER(ctypes.c_uint32)),
        ("binding_count", ctypes.c_uint32),
    ]


class VknSpvRuntimeInfoC(ctypes.Structure):
    _fields_ = [
        ("push_descriptor_active", ctypes.c_int32),
        ("push_descriptor2_active", ctypes.c_int32),
        ("max_push_descriptors", ctypes.c_uint32),
        ("inline_shader_module_active", ctypes.c_int32),
        ("pipeline_cache_active", ctypes.c_int32),
        ("pipeline_cache_loaded_bytes", ctypes.c_uint64),
        ("push_descriptor_dispatches", ctypes.c_uint64),
        ("pool_descriptor_dispatches", ctypes.c_uint64),
        ("inline_pipelines_created", ctypes.c_uint64),
        ("module_pipelines_created", ctypes.c_uint64),
        ("pipeline_cache_path", ctypes.c_char * 512),
        ("sync2_active", ctypes.c_int32),
        ("timeline_semaphore_active", ctypes.c_int32),
        ("subgroup_size_control_active", ctypes.c_int32),
        ("compute_full_subgroups_active", ctypes.c_int32),
        ("dedicated_transfer_queue_active", ctypes.c_int32),
        ("host_image_copy_active", ctypes.c_int32),
        ("min_subgroup_size", ctypes.c_uint32),
        ("max_subgroup_size", ctypes.c_uint32),
        ("sync2_submits", ctypes.c_uint64),
        ("legacy_submits", ctypes.c_uint64),
        ("indirect_dispatches", ctypes.c_uint64),
        ("specialized_pipelines_created", ctypes.c_uint64),
        ("subgroup_size_controlled_pipelines", ctypes.c_uint64),
        ("ggml_syncs_skipped", ctypes.c_uint64),
        ("async_transfer_submits", ctypes.c_uint64),
        ("host_image_copy_ops", ctypes.c_uint64),
        ("subgroup_rotate_active", ctypes.c_int32),
        ("subgroup_rotate_clustered_active", ctypes.c_int32),
        ("float_controls2_active", ctypes.c_int32),
        ("expect_assume_active", ctypes.c_int32),
        ("pipeline_robustness_active", ctypes.c_int32),
        ("global_priority_active", ctypes.c_int32),
        ("compute_queue_global_priority", ctypes.c_int32),
        ("supported_global_priorities_mask", ctypes.c_int32),
        ("robust_bounds_pipelines_created", ctypes.c_uint64),
        ("robust_disabled_pipelines_created", ctypes.c_uint64),
        ("fp64_active", ctypes.c_int32),
        ("int64_active", ctypes.c_int32),
        ("fp16_active", ctypes.c_int32),
        ("int8_active", ctypes.c_int32),
        ("storage_8bit_active", ctypes.c_int32),
        ("int64_atomics_active", ctypes.c_int32),
        ("shared_int64_atomics_active", ctypes.c_int32),
        ("atomic_float32_add_active", ctypes.c_int32),
        ("atomic_shared_float32_add_active", ctypes.c_int32),
        ("atomic_float64_add_active", ctypes.c_int32),
        ("atomic_float16_add_active", ctypes.c_int32),
        ("atomic_float32_minmax_active", ctypes.c_int32),
        ("atomic_shared_float32_minmax_active", ctypes.c_int32),
        ("atomic_float64_minmax_active", ctypes.c_int32),
        ("shader_subgroup_clock_active", ctypes.c_int32),
        ("shader_device_clock_active", ctypes.c_int32),
        ("maximal_reconvergence_active", ctypes.c_int32),
        ("quad_control_active", ctypes.c_int32),
        ("compute_derivatives_quads_active", ctypes.c_int32),
        ("compute_derivatives_linear_active", ctypes.c_int32),
        ("bincount_wf32_uses_atomic_float", ctypes.c_int32),
    ]


def _find_library() -> Path:
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    candidates = [
        pkg_dir / "_lib" / "libvkcore.so",
        pkg_dir / "_lib" / "vkcore.dll",
        pkg_dir / "_lib" / "libvkcore.dll",
        pkg_dir / "_lib" / "libvkcore.dylib",
        repo_root / "build" / "libvkcore.so",
        repo_root / "build" / "vkcore.dll",
        repo_root / "build" / "Release" / "vkcore.dll",
        pkg_dir.parent / "build" / "libvkcore.so",
        pkg_dir.parent / "build" / "vkcore.dll",
        pkg_dir.parent / "build" / "Release" / "vkcore.dll",
        # Builds made before the library was renamed
        pkg_dir / "_lib" / "libvknumpy.so",
        pkg_dir / "_lib" / "vknumpy.dll",
        repo_root / "build" / "libvknumpy.so",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise RuntimeError(
        "Could not find the vkops native library (libvkcore). "
        "Build it first with `cmake -B build -G Ninja && cmake --build build`."
    )


def _ensure_headless_nvidia_icd() -> None:
    """Auto-configure the headless NVIDIA Vulkan ICD manifest on Google Colab runtimes."""
    if sys.platform != "linux":
        return
    if os.environ.get("VK_ICD_FILENAMES") or os.environ.get("VK_DRIVER_FILES"):
        return
    egl_lib = Path("/usr/lib64-nvidia/libEGL_nvidia.so.0")
    etc_icd = Path("/etc/vulkan/icd.d/nvidia_icd.json")
    if not egl_lib.exists() or etc_icd.exists():
        return
    import json
    import tempfile

    manifest = json.dumps({
        "file_format_version": "1.0.0",
        "ICD": {
            "library_path": str(egl_lib),
            "api_version": "1.4.312",
        },
    }, indent=2)
    try:
        etc_icd.parent.mkdir(parents=True, exist_ok=True)
        etc_icd.write_text(manifest, encoding="utf-8")
    except OSError:
        tmp_icd = Path(tempfile.gettempdir()) / "vkops_nvidia_icd.json"
        tmp_icd.write_text(manifest, encoding="utf-8")
        os.environ["VK_ICD_FILENAMES"] = str(tmp_icd)
        os.environ["VK_DRIVER_FILES"] = str(tmp_icd)


class _LibHandle:
    def __init__(self) -> None:
        self._lib: Optional[ctypes.CDLL] = None
        self._initialized = False
        self._atexit_registered = False

    def raw_lib(self) -> ctypes.CDLL:
        if self._lib is None:
            # Default to true IEEE FP32 GEMM precision for NumPy drop-in parity
            # unless the user opts into FP16/Tensor-Core acceleration via VKNUMPY_FAST_FP16=1
            if os.environ.get("VKNUMPY_FAST_FP16", "0") not in ("1", "true", "TRUE"):
                os.environ.setdefault("GGML_VK_DISABLE_F16", "1")
                os.environ.setdefault("GGML_VK_DISABLE_COOPMAT", "1")
                os.environ.setdefault("GGML_VK_DISABLE_COOPMAT2", "1")
            _ensure_headless_nvidia_icd()
            lib_path = _find_library()
            if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(lib_path.parent))
            lib = ctypes.CDLL(str(lib_path))
            self._bind(lib)
            self._lib = lib
            if not self._atexit_registered:
                atexit.register(self._shutdown)
                self._atexit_registered = True
        return self._lib

    def get(self) -> ctypes.CDLL:
        lib = self.raw_lib()
        if not self._initialized:
            rc = lib.vkn_init()
            if rc != 0:
                err = lib.vkn_last_error().decode("utf-8", errors="replace")
                print(err, file=sys.stderr)
                raise RuntimeError(err)
            self._initialized = True
        return lib

    def _shutdown(self) -> None:
        if self._lib is not None:
            self._initialized = False
            try:
                run_device_reset_hooks()
            except Exception:
                pass
            try:
                self._lib.vkn_shutdown()
            except Exception:
                pass

    @staticmethod
    def _bind(lib: ctypes.CDLL) -> None:
        c_void_p = ctypes.c_void_p
        c_size_t = ctypes.c_size_t
        c_int = ctypes.c_int
        c_int64_p = ctypes.POINTER(ctypes.c_int64)
        c_int_p = ctypes.POINTER(ctypes.c_int)
        c_float = ctypes.c_float
        c_char_p = ctypes.c_char_p

        lib.vkn_init.argtypes = []
        lib.vkn_init.restype = c_int

        lib.vkn_shutdown.argtypes = []
        lib.vkn_shutdown.restype = None

        lib.vkn_is_vulkan.argtypes = []
        lib.vkn_is_vulkan.restype = c_int

        lib.vkn_device_name.argtypes = []
        lib.vkn_device_name.restype = c_char_p

        lib.vkn_device_free_memory.argtypes = []
        lib.vkn_device_free_memory.restype = c_size_t

        lib.vkn_device_total_memory.argtypes = []
        lib.vkn_device_total_memory.restype = c_size_t

        lib.vkn_last_error.argtypes = []
        lib.vkn_last_error.restype = c_char_p

        lib.vkn_device_count.argtypes = []
        lib.vkn_device_count.restype = c_int

        lib.vkn_list_device_info.argtypes = [ctypes.POINTER(VknDeviceSummaryC), c_int]
        lib.vkn_list_device_info.restype = c_int

        lib.vkn_get_device.argtypes = []
        lib.vkn_get_device.restype = c_int

        lib.vkn_set_device.argtypes = [c_int]
        lib.vkn_set_device.restype = c_int

        lib.vkn_vma_stats.argtypes = [ctypes.POINTER(VknVmaStatsC)]
        lib.vkn_vma_stats.restype = c_int

        lib.vkn_vma_buffer_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(VknVmaBufferInfoC)]
        lib.vkn_vma_buffer_info.restype = c_int

        lib.vkn_buf_memory_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(VknVmaBufferInfoC)]
        lib.vkn_buf_memory_info.restype = c_int

        lib.vkn_device_capabilities.argtypes = [ctypes.POINTER(VknDeviceCapabilitiesC)]
        lib.vkn_device_capabilities.restype = c_int

        lib.vkn_eval_device_capabilities.argtypes = [
            ctypes.POINTER(VknRawCapProbeC),
            ctypes.POINTER(VknDeviceCapabilitiesC),
        ]
        lib.vkn_eval_device_capabilities.restype = None

        lib.vkn_buf_alloc.argtypes = [c_size_t]
        lib.vkn_buf_alloc.restype = c_void_p

        lib.vkn_buf_free.argtypes = [c_void_p]
        lib.vkn_buf_free.restype = None

        lib.vkn_buf_size.argtypes = [c_void_p]
        lib.vkn_buf_size.restype = c_size_t

        lib.vkn_buf_upload.argtypes = [c_void_p, c_size_t, c_void_p, c_size_t]
        lib.vkn_buf_upload.restype = c_int

        lib.vkn_buf_download.argtypes = [c_void_p, c_size_t, c_void_p, c_size_t]
        lib.vkn_buf_download.restype = c_int

        lib.vkn_buf_copy.argtypes = [c_void_p, c_size_t, c_void_p, c_size_t, c_size_t]
        lib.vkn_buf_copy.restype = c_int

        lib.vkn_matmul.argtypes = [
            c_void_p, c_size_t, c_int64_p, c_int,
            c_void_p, c_size_t, c_int64_p, c_int,
            c_int,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_matmul.restype = c_int

        lib.vkn_dot_1d.argtypes = [
            c_void_p, c_size_t,
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_dot_1d.restype = c_int

        lib.vkn_outer.argtypes = [
            c_void_p, c_size_t, ctypes.c_int64,
            c_void_p, c_size_t, ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_outer.restype = c_int

        lib.vkn_binary_op.argtypes = [
            c_int,
            c_void_p, c_size_t, c_int64_p,
            c_void_p, c_size_t, c_int64_p,
            c_void_p, c_size_t, c_int64_p,
            c_int,
            c_int,
        ]
        lib.vkn_binary_op.restype = c_int

        lib.vkn_unary_op.argtypes = [
            c_int,
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_unary_op.restype = c_int

        lib.vkn_scale_bias.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_float, c_float,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_scale_bias.restype = c_int

        lib.vkn_clamp.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_float, c_float,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_clamp.restype = c_int

        lib.vkn_sum_all.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_sum_all.restype = c_int

        lib.vkn_sum_rows.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64, ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_sum_rows.restype = c_int

        lib.vkn_mean_rows.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64, ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_mean_rows.restype = c_int

        lib.vkn_argmax_rows.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64, ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_argmax_rows.restype = c_int

        lib.vkn_transpose_cont.argtypes = [
            c_void_p, c_size_t,
            c_int64_p, c_int_p, c_int,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_transpose_cont.restype = c_int

        lib.vkn_cast.argtypes = [
            c_void_p, c_size_t, c_int,
            ctypes.c_int64,
            c_void_p, c_size_t, c_int,
        ]
        lib.vkn_cast.restype = c_int

        # Phase 1 bindings
        lib.vkn_fill.argtypes = [c_void_p, c_size_t, ctypes.c_int64, c_float, c_int]
        lib.vkn_fill.restype = c_int

        lib.vkn_arange.argtypes = [c_float, c_float, c_float, c_void_p, c_size_t, c_int]
        lib.vkn_arange.restype = c_int

        lib.vkn_diag.argtypes = [c_void_p, c_size_t, ctypes.c_int64, c_void_p, c_size_t, c_int]
        lib.vkn_diag.restype = c_int

        lib.vkn_tri.argtypes = [
            c_void_p, c_size_t,
            c_int64_p, c_int,
            c_int,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_tri.restype = c_int

        lib.vkn_concat.argtypes = [
            c_void_p, c_size_t, c_int64_p,
            c_void_p, c_size_t, c_int64_p,
            c_int, c_int,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_concat.restype = c_int

        lib.vkn_pad.argtypes = [
            c_void_p, c_size_t,
            c_int64_p, c_int,
            c_int_p, c_int_p,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_pad.restype = c_int

        lib.vkn_roll.argtypes = [
            c_void_p, c_size_t,
            c_int64_p, c_int,
            c_int_p,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_roll.restype = c_int

        lib.vkn_repeat.argtypes = [
            c_void_p, c_size_t, c_int64_p,
            c_void_p, c_size_t, c_int64_p,
            c_int,
            c_int,
        ]
        lib.vkn_repeat.restype = c_int

        lib.vkn_cumsum_rows.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64, ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_cumsum_rows.restype = c_int

        lib.vkn_argsort_rows.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64, ctypes.c_int64,
            c_int,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_argsort_rows.restype = c_int

        lib.vkn_top_k_rows.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64, ctypes.c_int64,
            c_int,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_top_k_rows.restype = c_int

        lib.vkn_get_rows.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64, ctypes.c_int64,
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_get_rows.restype = c_int

        lib.vkn_solve_tri.argtypes = [
            c_void_p, c_size_t, c_int64_p,
            c_void_p, c_size_t, c_int64_p,
            c_int,
            c_int, c_int, c_int,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_solve_tri.restype = c_int

        # Phase 2 bindings
        lib.vkn_where.argtypes = [
            c_void_p, c_size_t, c_int64_p,
            c_void_p, c_size_t, c_int64_p,
            c_void_p, c_size_t, c_int64_p,
            c_void_p, c_size_t, c_int64_p,
            c_int,
            c_int,
        ]
        lib.vkn_where.restype = c_int

        lib.vkn_ncnn_available.argtypes = []
        lib.vkn_ncnn_available.restype = c_int

        lib.vkn_ncnn_unary.argtypes = [
            c_int,
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_ncnn_unary.restype = c_int

        lib.vkn_ncnn_binary.argtypes = [
            c_int,
            c_void_p, c_size_t,
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_ncnn_binary.restype = c_int

        lib.vkn_ncnn_reduce_rows.argtypes = [
            c_int,
            c_void_p, c_size_t,
            ctypes.c_int64, ctypes.c_int64,
            c_void_p, c_size_t,
            c_int,
        ]
        lib.vkn_ncnn_reduce_rows.restype = c_int

        # vkdataframes Track A & B bindings
        lib.vkn_set_rows.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64, ctypes.c_int64,
            c_void_p, c_size_t,
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_int,
        ]
        lib.vkn_set_rows.restype = c_int

        lib.vkn_scatter_nonzero.argtypes = [
            c_void_p, c_size_t,
            c_void_p, c_size_t,
            ctypes.c_int64, ctypes.c_int64,
            c_void_p, c_size_t,
        ]
        lib.vkn_scatter_nonzero.restype = c_int

        # Zero-copy O(N) Vulkan atomicAdd bincount & 2D histogram directly on ggml-vulkan's VkDevice
        lib.vkn_vk_direct_available.argtypes = []
        lib.vkn_vk_direct_available.restype = c_int

        lib.vkn_vk_bincount_i32.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_void_p, c_size_t,
            ctypes.c_int64,
        ]
        lib.vkn_vk_bincount_i32.restype = c_int

        lib.vkn_vk_bincount_weighted_f32.argtypes = [
            c_void_p, c_size_t,
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_void_p, c_size_t,
            ctypes.c_int64,
        ]
        lib.vkn_vk_bincount_weighted_f32.restype = c_int

        lib.vkn_vk_histogram2d_f32.argtypes = [
            c_void_p, c_size_t,
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_float, c_float,
            c_float, c_float,
            c_int, c_int,
            c_int,
            c_void_p, c_size_t,
        ]
        lib.vkn_vk_histogram2d_f32.restype = c_int

        lib.vkn_vk_histogram1d_f32.argtypes = [
            c_void_p, c_size_t,
            c_void_p, c_size_t,
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_int,
            c_float, c_float,
            c_int,
            c_float, c_float,
            c_float, c_float,
            c_void_p, c_size_t,
        ]
        lib.vkn_vk_histogram1d_f32.restype = c_int

        # General-purpose zero-copy Vulkan interop hooks (for downstream libs like vkshader)
        lib.vkn_vk_get_device.argtypes = []
        lib.vkn_vk_get_device.restype = c_void_p

        lib.vkn_vk_get_compute_queue_family.argtypes = []
        lib.vkn_vk_get_compute_queue_family.restype = ctypes.c_uint32

        lib.vkn_vk_get_raw_buffer.argtypes = [c_void_p]
        lib.vkn_vk_get_raw_buffer.restype = c_void_p

        lib.vkn_vk_submit_compute.argtypes = [c_void_p, c_void_p]
        lib.vkn_vk_submit_compute.restype = c_int

        lib.vkn_vk_synchronize.argtypes = []
        lib.vkn_vk_synchronize.restype = None

        lib.vkn_vk_device_generation.argtypes = []
        lib.vkn_vk_device_generation.restype = ctypes.c_uint64

        lib.vkn_vk_register_shutdown_hook.argtypes = [c_void_p]
        lib.vkn_vk_register_shutdown_hook.restype = c_int

        # Fast O(N) Vulkan atomicAdd bincount & 2D histogram
        lib.vkn_ncnn_bincount_i32.argtypes = [
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_void_p, c_size_t,
            ctypes.c_int64,
        ]
        lib.vkn_ncnn_bincount_i32.restype = c_int

        lib.vkn_ncnn_bincount_weighted_f32.argtypes = [
            c_void_p, c_size_t,
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_void_p, c_size_t,
            ctypes.c_int64,
        ]
        lib.vkn_ncnn_bincount_weighted_f32.restype = c_int

        lib.vkn_ncnn_histogram2d_f32.argtypes = [
            c_void_p, c_size_t,
            c_void_p, c_size_t,
            ctypes.c_int64,
            c_float, c_float,
            c_float, c_float,
            c_int, c_int,
            c_int,
            c_void_p, c_size_t,
        ]
        lib.vkn_ncnn_histogram2d_f32.restype = c_int

        lib.vkn_pipeline_stats.argtypes = [
            ctypes.c_void_p,
            c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_char_p,
            c_size_t,
            ctypes.POINTER(c_size_t),
        ]
        lib.vkn_pipeline_stats.restype = c_int

        lib.vkn_dispatch_spv.argtypes = [
            c_void_p, c_size_t,
            c_void_p, c_void_p, ctypes.c_uint32,
            c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.vkn_dispatch_spv.restype = c_int
        lib.vkn_dispatch_spv_ex.argtypes = [
            c_void_p, c_size_t,
            c_void_p, c_void_p, ctypes.c_uint32,
            c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(VknDispatchOptionsC),
        ]
        lib.vkn_dispatch_spv_ex.restype = c_int
        lib.vkn_dispatch_spv_indirect.argtypes = [
            c_void_p, c_size_t,
            c_void_p, c_void_p, ctypes.c_uint32,
            c_void_p, ctypes.c_uint32,
            c_void_p, c_size_t,
            ctypes.POINTER(VknDispatchOptionsC),
        ]
        lib.vkn_dispatch_spv_indirect.restype = c_int
        lib.vkn_buf_device_address.argtypes = [c_void_p, c_size_t]
        lib.vkn_buf_device_address.restype = ctypes.c_uint64
        lib.vkn_spv_begin_batch.argtypes = []
        lib.vkn_spv_begin_batch.restype = c_int
        lib.vkn_spv_end_batch.argtypes = []
        lib.vkn_spv_end_batch.restype = c_int
        lib.vkn_spv_flush.argtypes = []
        lib.vkn_spv_flush.restype = c_int
        lib.vkn_spv_pending.argtypes = []
        lib.vkn_spv_pending.restype = c_int
        lib.vkn_spv_submit_async.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        lib.vkn_spv_submit_async.restype = c_int
        lib.vkn_spv_wait_timeline.argtypes = [ctypes.c_uint64]
        lib.vkn_spv_wait_timeline.restype = c_int
        lib.vkn_spv_completed_timeline.argtypes = []
        lib.vkn_spv_completed_timeline.restype = ctypes.c_uint64
        lib.vkn_spv_runtime_info.argtypes = [ctypes.POINTER(VknSpvRuntimeInfoC)]
        lib.vkn_spv_runtime_info.restype = c_int
        lib.vkn_spv_save_pipeline_cache.argtypes = []
        lib.vkn_spv_save_pipeline_cache.restype = c_int

        lib.vkn_buf_upload_async.argtypes = [
            c_void_p, c_size_t, c_void_p, c_size_t, ctypes.POINTER(ctypes.c_uint64)
        ]
        lib.vkn_buf_upload_async.restype = c_int
        lib.vkn_buf_download_async.argtypes = [
            c_void_p, c_size_t, c_void_p, c_size_t, ctypes.POINTER(ctypes.c_uint64)
        ]
        lib.vkn_buf_download_async.restype = c_int
        lib.vkn_transfer_wait.argtypes = [ctypes.c_uint64]
        lib.vkn_transfer_wait.restype = c_int
        lib.vkn_transfer_wait_all.argtypes = []
        lib.vkn_transfer_wait_all.restype = c_int

        lib.vkn_image2d_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, c_int]
        lib.vkn_image2d_create.restype = c_void_p
        lib.vkn_image2d_destroy.argtypes = [c_void_p]
        lib.vkn_image2d_destroy.restype = None
        lib.vkn_image2d_upload.argtypes = [c_void_p, c_void_p, c_size_t]
        lib.vkn_image2d_upload.restype = c_int
        lib.vkn_image2d_download.argtypes = [c_void_p, c_void_p, c_size_t]
        lib.vkn_image2d_download.restype = c_int
        lib.vkn_image2d_copy_from_buffer.argtypes = [c_void_p, c_void_p, c_size_t]
        lib.vkn_image2d_copy_from_buffer.restype = c_int
        lib.vkn_image2d_copy_to_buffer.argtypes = [c_void_p, c_void_p, c_size_t]
        lib.vkn_image2d_copy_to_buffer.restype = c_int
        lib.vkn_image2d_uses_host_copy.argtypes = [c_void_p]
        lib.vkn_image2d_uses_host_copy.restype = c_int

        lib.vkn_graph_new.argtypes = []
        lib.vkn_graph_new.restype = c_void_p
        lib.vkn_graph_free.argtypes = [c_void_p]
        lib.vkn_graph_free.restype = None
        lib.vkn_graph_input.argtypes = [c_void_p, c_void_p, c_size_t, c_void_p, c_int, c_int]
        lib.vkn_graph_input.restype = c_int
        lib.vkn_graph_rebind.argtypes = [c_void_p, c_int, c_void_p, c_size_t]
        lib.vkn_graph_rebind.restype = c_int
        lib.vkn_graph_matmul.argtypes = [c_void_p, c_int, c_int, c_int]
        lib.vkn_graph_matmul.restype = c_int
        lib.vkn_graph_binary.argtypes = [c_void_p, c_int, c_int, c_int]
        lib.vkn_graph_binary.restype = c_int
        lib.vkn_graph_unary.argtypes = [c_void_p, c_int, c_int]
        lib.vkn_graph_unary.restype = c_int
        lib.vkn_graph_scale_bias.argtypes = [c_void_p, c_int, c_float, c_float]
        lib.vkn_graph_scale_bias.restype = c_int
        lib.vkn_graph_rms_norm.argtypes = [c_void_p, c_int, c_float]
        lib.vkn_graph_rms_norm.restype = c_int
        lib.vkn_graph_layer_norm.argtypes = [c_void_p, c_int, c_float]
        lib.vkn_graph_layer_norm.restype = c_int
        lib.vkn_graph_softmax.argtypes = [c_void_p, c_int]
        lib.vkn_graph_softmax.restype = c_int
        lib.vkn_graph_bind_output.argtypes = [c_void_p, c_int, c_void_p, c_size_t]
        lib.vkn_graph_bind_output.restype = c_int
        lib.vkn_graph_compile.argtypes = [c_void_p, c_void_p, c_int]
        lib.vkn_graph_compile.restype = c_int
        lib.vkn_graph_execute.argtypes = [c_void_p]
        lib.vkn_graph_execute.restype = c_int
        lib.vkn_graph_num_nodes.argtypes = [c_void_p]
        lib.vkn_graph_num_nodes.restype = c_int


_DEVICE_RESET_HOOKS = []


def register_device_reset_hook(fn) -> None:
    if fn not in _DEVICE_RESET_HOOKS:
        _DEVICE_RESET_HOOKS.append(fn)


def run_device_reset_hooks() -> None:
    for fn in list(_DEVICE_RESET_HOOKS):
        try:
            fn()
        except Exception:
            pass
    # Hooks may have dropped arrays, which park rather than free; drain the pool
    # after them or the device switch still sees live buffers.
    try:
        clear_buffer_pool()
    except Exception:
        pass


_handle = _LibHandle()


def raw_lib() -> ctypes.CDLL:
    return _handle.raw_lib()


def lib() -> ctypes.CDLL:
    return _handle.get()


def check_rc(rc: int, op_name: str) -> None:
    if rc != 0:
        err = lib().vkn_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"{op_name} failed (rc={rc}): {err}")


class _MemTracker:
    """Thread-safe Vulkan VRAM allocation & transfer tracker."""

    __slots__ = (
        "_lock",
        "allocated_bytes",
        "peak_bytes",
        "live_buffers",
        "total_allocs",
        "total_frees",
        "upload_bytes",
        "download_bytes",
    )

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.allocated_bytes = 0
        self.peak_bytes = 0
        self.live_buffers = 0
        self.total_allocs = 0
        self.total_frees = 0
        self.upload_bytes = 0
        self.download_bytes = 0

    def on_alloc(self, nbytes: int) -> None:
        with self._lock:
            self.allocated_bytes += nbytes
            if self.allocated_bytes > self.peak_bytes:
                self.peak_bytes = self.allocated_bytes
            self.live_buffers += 1
            self.total_allocs += 1

    def on_free(self, nbytes: int) -> None:
        with self._lock:
            self.allocated_bytes = max(0, self.allocated_bytes - nbytes)
            self.live_buffers = max(0, self.live_buffers - 1)
            self.total_frees += 1

    def on_upload(self, nbytes: int) -> None:
        with self._lock:
            self.upload_bytes += nbytes

    def on_download(self, nbytes: int) -> None:
        with self._lock:
            self.download_bytes += nbytes

    def reset_peak(self) -> None:
        with self._lock:
            self.peak_bytes = self.allocated_bytes

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "allocated": self.allocated_bytes,
                "peak": self.peak_bytes,
                "live_buffers": self.live_buffers,
                "total_allocs": self.total_allocs,
                "total_frees": self.total_frees,
                "upload_bytes": self.upload_bytes,
                "download_bytes": self.download_bytes,
            }


_mem_tracker = _MemTracker()


# Device allocation costs ~25 us, which is a third of a batched 4k-element op.
# Freed buffers are parked here and handed back on the next request of the same
# size. The tracker is deliberately not updated: the bytes really are allocated.
_BUFFER_POOL: "dict[int, list[DeviceBuffer]]" = {}
_BUFFER_POOL_BYTES = 0
_BUFFER_POOL_MAX_BYTES = 256 << 20
_BUFFER_POOL_LOCK = threading.Lock()
# On by default. Parked buffers are still allocated, so memory_allocated()
# reports live bytes (total minus parked) and memory_reserved() reports what the
# process holds, the same split torch.cuda makes. VKOPS_BUFFER_POOL=0 turns it off.
_BUFFER_POOL_ENABLED = os.environ.get("VKOPS_BUFFER_POOL", "1") != "0"


def set_buffer_pool(on: bool = True) -> None:
    """Enable or disable reuse of freed device buffers.

    Reuse removes the ~25 us allocation from small batched operations, at the
    cost of ``memory_allocated()`` including buffers nobody is using.
    """
    global _BUFFER_POOL_ENABLED
    _BUFFER_POOL_ENABLED = bool(on)
    if not on:
        clear_buffer_pool()


def buffer_pool_enabled() -> bool:
    return _BUFFER_POOL_ENABLED


def parked_bytes() -> int:
    """Device bytes sitting in the reuse pool, allocated but not in use."""
    return int(_BUFFER_POOL_BYTES)


# Parked buffers must be returned before the backend tears down, or ggml frees
# its arena while they are still in it.
register_device_reset_hook(lambda: clear_buffer_pool())


def buffer_pool_stats() -> "dict[str, int]":
    with _BUFFER_POOL_LOCK:
        return {
            "buffers": sum(len(v) for v in _BUFFER_POOL.values()),
            "bytes": _BUFFER_POOL_BYTES,
            "max_bytes": _BUFFER_POOL_MAX_BYTES,
        }


def clear_buffer_pool() -> None:
    global _BUFFER_POOL_BYTES
    with _BUFFER_POOL_LOCK:
        parked = [buf for bucket in _BUFFER_POOL.values() for buf in bucket]
        _BUFFER_POOL.clear()
        _BUFFER_POOL_BYTES = 0
    for buf in parked:
        buf._release()


def _park(buf: "DeviceBuffer") -> bool:
    global _BUFFER_POOL_BYTES
    if not _BUFFER_POOL_ENABLED:
        return False
    if not _handle._initialized or not getattr(buf, "ptr", None):
        return False
    nbytes = int(getattr(buf, "nbytes", 0) or 0)
    with _BUFFER_POOL_LOCK:
        if _BUFFER_POOL_BYTES + nbytes > _BUFFER_POOL_MAX_BYTES:
            return False
        _BUFFER_POOL.setdefault(nbytes, []).append(buf)
        _BUFFER_POOL_BYTES += nbytes
        return True


class DeviceBuffer:
    """Owns a ggml-vulkan device allocation and frees it on GC.

    Freed buffers are parked in a bounded pool and reused for the next allocation
    of the same size.
    """

    __slots__ = ("ptr", "nbytes", "_lib")

    def __init__(self, nbytes: int) -> None:
        self._lib = lib()
        self.nbytes = int(nbytes)
        self.ptr = self._lib.vkn_buf_alloc(self.nbytes)
        if not self.ptr:
            err = self._lib.vkn_last_error().decode("utf-8", errors="replace")
            raise MemoryError(f"Failed to allocate {nbytes} bytes on Vulkan device: {err}")
        _mem_tracker.on_alloc(self.nbytes)

    @classmethod
    def acquire(cls, nbytes: int) -> "DeviceBuffer":
        """Allocate, or reuse a parked buffer of exactly this size."""
        global _BUFFER_POOL_BYTES
        want = int(nbytes)
        with _BUFFER_POOL_LOCK:
            bucket = _BUFFER_POOL.get(want)
            if bucket:
                buf = bucket.pop()
                if not bucket:
                    del _BUFFER_POOL[want]
                _BUFFER_POOL_BYTES -= want
                return buf
        return cls(want)

    def upload(self, arr: _np.ndarray, offset: int = 0) -> None:
        c_arr = _np.ascontiguousarray(arr)
        if c_arr.nbytes == 0:
            return
        rc = self._lib.vkn_buf_upload(
            self.ptr, offset, c_arr.ctypes.data_as(ctypes.c_void_p), c_arr.nbytes
        )
        check_rc(rc, "vkn_buf_upload")
        _mem_tracker.on_upload(c_arr.nbytes)

    def download(self, shape: tuple[int, ...], dtype: _np.dtype, offset: int = 0) -> _np.ndarray:
        out = _np.empty(shape, dtype=dtype)
        if out.nbytes == 0:
            return out
        rc = self._lib.vkn_buf_download(
            self.ptr, offset, out.ctypes.data_as(ctypes.c_void_p), out.nbytes
        )
        check_rc(rc, "vkn_buf_download")
        _mem_tracker.on_download(out.nbytes)
        return out

    def copy_to(self, dst: "DeviceBuffer", nbytes: int, src_off: int = 0, dst_off: int = 0) -> None:
        if nbytes == 0:
            return
        rc = self._lib.vkn_buf_copy(self.ptr, src_off, dst.ptr, dst_off, nbytes)
        check_rc(rc, "vkn_buf_copy")

    def device_address(self, offset: int = 0) -> int:
        if not self.ptr:
            return 0
        return int(self._lib.vkn_buf_device_address(self.ptr, int(offset)))

    def upload_async(self, arr: _np.ndarray, offset: int = 0) -> int:
        c_arr = _np.ascontiguousarray(arr)
        if c_arr.nbytes == 0:
            return 0
        ticket = ctypes.c_uint64(0)
        rc = self._lib.vkn_buf_upload_async(
            self.ptr,
            int(offset),
            c_arr.ctypes.data_as(ctypes.c_void_p),
            c_arr.nbytes,
            ctypes.byref(ticket),
        )
        check_rc(rc, "vkn_buf_upload_async")
        _mem_tracker.on_upload(c_arr.nbytes)
        return int(ticket.value)

    def download_async(
        self,
        shape: tuple[int, ...],
        dtype: _np.dtype,
        offset: int = 0,
    ) -> tuple[_np.ndarray, int]:
        out = _np.empty(shape, dtype=dtype)
        if out.nbytes == 0:
            return out, 0
        ticket = ctypes.c_uint64(0)
        rc = self._lib.vkn_buf_download_async(
            self.ptr,
            int(offset),
            out.ctypes.data_as(ctypes.c_void_p),
            out.nbytes,
            ctypes.byref(ticket),
        )
        check_rc(rc, "vkn_buf_download_async")
        _mem_tracker.on_download(out.nbytes)
        t_val = int(ticket.value)
        if t_val > 0:
            with _PENDING_DL_LOCK:
                _PENDING_DOWNLOADS[t_val] = out
        return out, t_val

    def __del__(self) -> None:
        try:
            if _park(self):
                return
        except Exception:
            pass
        self._release()

    def _release(self) -> None:
        ptr = getattr(self, "ptr", None)
        if ptr and _handle._initialized:
            self.ptr = None
            nbytes = getattr(self, "nbytes", 0)
            try:
                self._lib.vkn_buf_free(ptr)
            except Exception:
                pass
            try:
                _mem_tracker.on_free(nbytes)
            except Exception:
                pass



def pipeline_stats(spv_bytes: bytes, num_bufs: int, push_bytes: int) -> dict:
    """Return VK_KHR_pipeline_executable_properties statistics for a dispatched module.

    Raises RuntimeError when the pipeline has not been created yet (dispatch the
    kernel once) or when the driver does not expose the extension.
    """
    spv = bytes(spv_bytes)
    buf = ctypes.create_string_buffer(spv, len(spv))
    need = ctypes.c_size_t(0)
    args = (
        ctypes.addressof(buf),
        len(spv),
        int(num_bufs),
        int(push_bytes),
    )
    rc = lib().vkn_pipeline_stats(*args, None, 0, ctypes.byref(need))
    if rc == -1:
        raise RuntimeError(
            "no pipeline cached for this module yet; dispatch the kernel once before reading stats"
        )
    if rc == -2:
        raise RuntimeError(
            "this driver does not expose VK_KHR_pipeline_executable_properties for compute pipelines"
        )
    if rc != -3:
        raise RuntimeError(f"vkn_pipeline_stats failed (rc={rc})")
    out = ctypes.create_string_buffer(need.value + 1)
    rc = lib().vkn_pipeline_stats(*args, out, need.value + 1, ctypes.byref(need))
    if rc != 0:
        raise RuntimeError(f"vkn_pipeline_stats failed (rc={rc})")
    return json.loads(out.value.decode("utf-8"))


def i64_array(values) -> ctypes.Array:
    arr_t = ctypes.c_int64 * len(values)
    return arr_t(*values)


def i32_array(values) -> ctypes.Array:
    arr_t = ctypes.c_int * len(values)
    return arr_t(*values)


_BATCH_DEPTH = threading.local()
_PENDING_DL_LOCK = threading.Lock()
_PENDING_DOWNLOADS: dict[int, _np.ndarray] = {}


def _extract_buf_ptrs_and_offsets(bufs, offsets):
    n_bufs = len(bufs)
    if n_bufs == 0:
        return 0, 0, None
    ptrs = []
    offs = [] if offsets is not None else None
    for idx, b in enumerate(bufs):
        ptrs.append(b.ptr if isinstance(b, DeviceBuffer) else b._buf.ptr)
        if offs is not None:
            offs.append(int(offsets[idx]))
    buf_ptrs = (ctypes.c_void_p * n_bufs)(*ptrs)
    off_arr = (ctypes.c_size_t * n_bufs)(*offs) if offs is not None else None
    return (
        ctypes.addressof(buf_ptrs),
        ctypes.addressof(off_arr) if off_arr is not None else 0,
        (buf_ptrs, off_arr),
    )


def _build_dispatch_options(
    spec_constants=None,
    required_subgroup_size: Optional[int] = None,
    require_full_subgroups: bool = False,
    robustness: object = "default",
    entry_point: Optional[str] = None,
    bindings: Optional[Sequence[int]] = None,
):
    import struct as _struct

    has_spec = bool(spec_constants)
    req_sg = 0 if required_subgroup_size is None else int(required_subgroup_size)
    full_sg = bool(require_full_subgroups)
    rob_mode = _parse_robustness(robustness)
    entry_name = None if entry_point in (None, "", "main") else str(entry_point)
    binding_list = [int(b) for b in bindings] if bindings is not None else None
    if not has_spec and req_sg == 0 and not full_sg and rob_mode == VKN_ROBUSTNESS_DEFAULT \
            and entry_name is None and not binding_list:
        return None, None

    if req_sg < 0 or (req_sg != 0 and (req_sg & (req_sg - 1)) != 0):
        raise ValueError(f"required_subgroup_size must be a positive power of 2, got {required_subgroup_size!r}")

    entries_list = []
    raw_chunks = []
    offset = 0
    if has_spec:
        items = spec_constants.items() if isinstance(spec_constants, dict) else spec_constants
        seen_ids = set()
        for cid_raw, val in sorted(items, key=lambda kv: int(kv[0])):
            cid = int(cid_raw)
            if cid < 0:
                raise ValueError(f"Specialization constant_id must be non-negative, got {cid}")
            if cid in seen_ids:
                raise ValueError(f"Duplicate specialization constant_id: {cid}")
            seen_ids.add(cid)

            if isinstance(val, (bool, _np.bool_)):
                chunk = _struct.pack("<I", 1 if val else 0)
            elif isinstance(val, (int, _np.integer)):
                iv = int(val)
                if iv < 0:
                    if iv < -(1 << 31):
                        raise OverflowError(f"Specialization int {iv} out of signed 32-bit range")
                    chunk = _struct.pack("<i", iv)
                else:
                    if iv > 0xFFFFFFFF:
                        raise OverflowError(f"Specialization int {iv} out of unsigned 32-bit range")
                    chunk = _struct.pack("<I", iv)
            elif isinstance(val, (float, _np.floating)):
                chunk = _struct.pack("<f", float(val))
            elif isinstance(val, (bytes, bytearray)):
                chunk = bytes(val)
                if len(chunk) == 0:
                    raise ValueError(f"Empty bytes for specialization constant {cid}")
            else:
                raise TypeError(f"Unsupported specialization constant type for id={cid}: {type(val).__name__}")

            entries_list.append(VknSpecMapEntryC(constant_id=cid, offset=offset, size=len(chunk)))
            raw_chunks.append(chunk)
            offset += len(chunk)

    opts = VknDispatchOptionsC()
    if entries_list:
        entries_arr = (VknSpecMapEntryC * len(entries_list))(*entries_list)
        raw_bytes = b"".join(raw_chunks)
        data_buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        opts.spec_entries = ctypes.cast(entries_arr, ctypes.POINTER(VknSpecMapEntryC))
        opts.spec_entry_count = len(entries_list)
        opts.spec_data = ctypes.addressof(data_buf)
        opts.spec_data_bytes = len(raw_bytes)
    else:
        entries_arr = None
        data_buf = None
        opts.spec_entries = None
        opts.spec_entry_count = 0
        opts.spec_data = 0
        opts.spec_data_bytes = 0

    opts.required_subgroup_size = req_sg
    opts.require_full_subgroups = 1 if full_sg else 0
    opts.robustness_mode = rob_mode

    entry_bytes = None
    if entry_name is not None:
        entry_bytes = entry_name.encode("utf-8")
        opts.entry_point = entry_bytes
    else:
        opts.entry_point = None

    binding_arr = None
    if binding_list:
        binding_arr = (ctypes.c_uint32 * len(binding_list))(*binding_list)
        opts.binding_numbers = ctypes.cast(binding_arr, ctypes.POINTER(ctypes.c_uint32))
        opts.binding_count = len(binding_list)
    else:
        opts.binding_numbers = None
        opts.binding_count = 0

    keepalive = (opts, entries_arr, data_buf, entry_bytes, binding_arr)
    return ctypes.byref(opts), keepalive


def dispatch_spv_gpu(
    spv_bytes: bytes,
    bufs,
    push_data: bytes = b"",
    grid=(1, 1, 1),
    offsets=None,
    *,
    spec_constants=None,
    required_subgroup_size: Optional[int] = None,
    require_full_subgroups: bool = False,
    robustness: object = "default",
    entry_point: Optional[str] = None,
    bindings: Optional[Sequence[int]] = None,
) -> None:
    """Dispatch an arbitrary SPIR-V compute shader directly via libvkcore (zero-copy + optional async batching)."""
    n_bufs = len(bufs)
    buf_ptr_addr, off_ptr_addr, _buf_keepalive = _extract_buf_ptrs_and_offsets(bufs, offsets)
    spv_buf = ctypes.create_string_buffer(spv_bytes, len(spv_bytes))
    push_buf = ctypes.create_string_buffer(push_data, len(push_data)) if push_data else None
    gx, gy, gz = int(grid[0]), int(grid[1]), int(grid[2])
    opts_ptr, _opts_keepalive = _build_dispatch_options(
        spec_constants=spec_constants,
        required_subgroup_size=required_subgroup_size,
        require_full_subgroups=require_full_subgroups,
        robustness=robustness,
        entry_point=entry_point,
        bindings=bindings,
    )
    if opts_ptr is None:
        rc = lib().vkn_dispatch_spv(
            ctypes.addressof(spv_buf),
            len(spv_bytes),
            buf_ptr_addr,
            off_ptr_addr,
            n_bufs,
            ctypes.addressof(push_buf) if push_buf is not None else 0,
            len(push_data),
            gx, gy, gz,
        )
        check_rc(rc, "vkn_dispatch_spv")
    else:
        rc = lib().vkn_dispatch_spv_ex(
            ctypes.addressof(spv_buf),
            len(spv_bytes),
            buf_ptr_addr,
            off_ptr_addr,
            n_bufs,
            ctypes.addressof(push_buf) if push_buf is not None else 0,
            len(push_data),
            gx, gy, gz,
            opts_ptr,
        )
        check_rc(rc, "vkn_dispatch_spv_ex")


def dispatch_spv_indirect_gpu(
    spv_bytes: bytes,
    bufs,
    indirect_buf,
    indirect_offset: int = 0,
    push_data: bytes = b"",
    offsets=None,
    *,
    spec_constants=None,
    required_subgroup_size: Optional[int] = None,
    require_full_subgroups: bool = False,
    robustness: object = "default",
    entry_point: Optional[str] = None,
    bindings: Optional[Sequence[int]] = None,
) -> None:
    """Dispatch a SPIR-V compute shader with GPU-resident (gx, gy, gz) workgroup counts."""
    n_bufs = len(bufs)
    buf_ptr_addr, off_ptr_addr, _buf_keepalive = _extract_buf_ptrs_and_offsets(bufs, offsets)
    if isinstance(indirect_buf, DeviceBuffer):
        ind_ptr = indirect_buf.ptr
        ind_off = int(indirect_offset)
    else:
        ind_ptr = indirect_buf._buf.ptr
        ind_off = int(indirect_buf._offset) + int(indirect_offset)
    spv_buf = ctypes.create_string_buffer(spv_bytes, len(spv_bytes))
    push_buf = ctypes.create_string_buffer(push_data, len(push_data)) if push_data else None
    opts_ptr, _opts_keepalive = _build_dispatch_options(
        spec_constants=spec_constants,
        required_subgroup_size=required_subgroup_size,
        require_full_subgroups=require_full_subgroups,
        robustness=robustness,
        entry_point=entry_point,
        bindings=bindings,
    )
    rc = lib().vkn_dispatch_spv_indirect(
        ctypes.addressof(spv_buf),
        len(spv_bytes),
        buf_ptr_addr,
        off_ptr_addr,
        n_bufs,
        ctypes.addressof(push_buf) if push_buf is not None else 0,
        len(push_data),
        ind_ptr,
        ind_off,
        opts_ptr,
    )
    check_rc(rc, "vkn_dispatch_spv_indirect")


_ASYNC = {"on": False, "open": False}


def async_enabled() -> bool:
    return _ASYNC["on"]


def set_async(on: bool = True) -> None:
    """Keep a SPIR-V batch open so elementwise work queues instead of waiting.

    Every op currently ends with a fence wait (~67 us on this device). With async
    on, dispatches are recorded into one command buffer and submitted when
    something needs the data: a readback, or an op on a path that is not batched.
    """
    on = bool(on)
    if on and not _ASYNC["open"]:
        lib().vkn_spv_begin_batch()
        _ASYNC["open"] = True
    elif not on and _ASYNC["open"]:
        sync_pending()
        _ASYNC["open"] = False
    _ASYNC["on"] = on


def sync_pending() -> None:
    """Submit and wait for anything recorded, then reopen if async is on."""
    if not _ASYNC["open"]:
        return
    rc = lib().vkn_spv_end_batch()
    check_rc(rc, "vkn_spv_end_batch")
    if _ASYNC["on"]:
        lib().vkn_spv_begin_batch()
    else:
        _ASYNC["open"] = False


def flush() -> None:
    """Submit and synchronize any pending batched SPIR-V GPU dispatches."""
    rc = lib().vkn_spv_flush()
    check_rc(rc, "vkn_spv_flush")


def submit_spv_async() -> int:
    """Submit currently batched SPIR-V work without waiting on the CPU; returns timeline ticket."""
    ticket = ctypes.c_uint64(0)
    rc = int(lib().vkn_spv_submit_async(ctypes.byref(ticket)))
    check_rc(rc, "vkn_spv_submit_async")
    return int(ticket.value)


def wait_spv_timeline(ticket: int) -> None:
    """Wait for a submitted SPIR-V compute timeline ticket."""
    rc = int(lib().vkn_spv_wait_timeline(int(ticket)))
    check_rc(rc, "vkn_spv_wait_timeline")


def completed_spv_timeline() -> int:
    """Return the latest completed SPIR-V compute timeline ticket."""
    return int(lib().vkn_spv_completed_timeline())


def transfer_wait(ticket: int) -> None:
    """Wait for an async transfer ticket and finalize any pending downloads up to that ticket."""
    t_val = int(ticket)
    rc = int(lib().vkn_transfer_wait(t_val))
    check_rc(rc, "vkn_transfer_wait")
    with _PENDING_DL_LOCK:
        for k in [k for k in _PENDING_DOWNLOADS if k <= t_val]:
            _PENDING_DOWNLOADS.pop(k, None)


def transfer_wait_all() -> None:
    """Wait for all in-flight async transfers on the transfer queue."""
    rc = int(lib().vkn_transfer_wait_all())
    check_rc(rc, "vkn_transfer_wait_all")
    with _PENDING_DL_LOCK:
        _PENDING_DOWNLOADS.clear()


_IMG_FORMAT_SPECS = {
    "rgba8": (VKN_IMG_RGBA8_UNORM, _np.dtype(_np.uint8), 4),
    "rgba8_unorm": (VKN_IMG_RGBA8_UNORM, _np.dtype(_np.uint8), 4),
    VKN_IMG_RGBA8_UNORM: (VKN_IMG_RGBA8_UNORM, _np.dtype(_np.uint8), 4),
    "r32f": (VKN_IMG_R32_SFLOAT, _np.dtype(_np.float32), 1),
    "r32_sfloat": (VKN_IMG_R32_SFLOAT, _np.dtype(_np.float32), 1),
    VKN_IMG_R32_SFLOAT: (VKN_IMG_R32_SFLOAT, _np.dtype(_np.float32), 1),
    "rgba32f": (VKN_IMG_RGBA32_SFLOAT, _np.dtype(_np.float32), 4),
    "rgba32_sfloat": (VKN_IMG_RGBA32_SFLOAT, _np.dtype(_np.float32), 4),
    VKN_IMG_RGBA32_SFLOAT: (VKN_IMG_RGBA32_SFLOAT, _np.dtype(_np.float32), 4),
}


class HostImage2D:
    """Device-local 2D VkImage supporting Vulkan 1.4 VK_EXT_host_image_copy with staging fallback."""

    def __init__(self, width: int, height: int, fmt: object = "rgba8_unorm") -> None:
        key = fmt.lower() if isinstance(fmt, str) else fmt
        if key not in _IMG_FORMAT_SPECS:
            raise ValueError(f"Unsupported image format: {fmt!r}")
        fmt_id, np_dtype, channels = _IMG_FORMAT_SPECS[key]
        w, h = int(width), int(height)
        if w <= 0 or h <= 0:
            raise ValueError(f"Image dimensions must be positive, got ({w}, {h})")
        self._lib = lib()
        self.width = w
        self.height = h
        self.format_id = fmt_id
        self.dtype = np_dtype
        self.channels = channels
        self._expected_nbytes = w * h * channels * np_dtype.itemsize
        self._ptr = self._lib.vkn_image2d_create(w, h, fmt_id)
        if not self._ptr:
            raise RuntimeError(f"Failed to create HostImage2D({w}, {h}, fmt={fmt!r})")

    @property
    def uses_host_copy(self) -> bool:
        return bool(self._ptr and self._lib.vkn_image2d_uses_host_copy(self._ptr))

    def upload(self, arr: _np.ndarray) -> None:
        if not self._ptr:
            raise RuntimeError("HostImage2D is closed")
        c_arr = _np.ascontiguousarray(arr, dtype=self.dtype)
        expected_shapes = (
            ((self.height, self.width), (self.height, self.width, 1))
            if self.channels == 1
            else ((self.height, self.width, self.channels),)
        )
        if c_arr.shape not in expected_shapes or c_arr.nbytes != self._expected_nbytes:
            raise ValueError(
                f"Expected shape in {expected_shapes} ({self._expected_nbytes} bytes), "
                f"got shape={c_arr.shape} ({c_arr.nbytes} bytes)"
            )
        rc = int(self._lib.vkn_image2d_upload(self._ptr, c_arr.ctypes.data_as(ctypes.c_void_p), c_arr.nbytes))
        check_rc(rc, "vkn_image2d_upload")

    def download(self) -> _np.ndarray:
        if not self._ptr:
            raise RuntimeError("HostImage2D is closed")
        shape = (self.height, self.width) if self.channels == 1 else (self.height, self.width, self.channels)
        out = _np.empty(shape, dtype=self.dtype)
        rc = int(self._lib.vkn_image2d_download(self._ptr, out.ctypes.data_as(ctypes.c_void_p), out.nbytes))
        check_rc(rc, "vkn_image2d_download")
        return out

    @staticmethod
    def _extract_buf_ptr_and_offset(arr_or_buf, offset: int):
        if isinstance(arr_or_buf, DeviceBuffer):
            return arr_or_buf.ptr, int(offset)
        return arr_or_buf._buf.ptr, int(arr_or_buf._offset) + int(offset)

    def copy_from_buffer(self, arr_or_buf, offset: int = 0) -> None:
        if not self._ptr:
            raise RuntimeError("HostImage2D is closed")
        buf_ptr, total_off = self._extract_buf_ptr_and_offset(arr_or_buf, offset)
        rc = int(self._lib.vkn_image2d_copy_from_buffer(self._ptr, buf_ptr, total_off))
        check_rc(rc, "vkn_image2d_copy_from_buffer")

    def copy_to_buffer(self, arr_or_buf, offset: int = 0) -> None:
        if not self._ptr:
            raise RuntimeError("HostImage2D is closed")
        buf_ptr, total_off = self._extract_buf_ptr_and_offset(arr_or_buf, offset)
        rc = int(self._lib.vkn_image2d_copy_to_buffer(self._ptr, buf_ptr, total_off))
        check_rc(rc, "vkn_image2d_copy_to_buffer")

    def close(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._ptr = None
            try:
                self._lib.vkn_image2d_destroy(ptr)
            except Exception:
                pass

    def __enter__(self) -> "HostImage2D":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


def spv_runtime_info() -> dict[str, object]:
    """Return runtime flags and counters for the direct SPIR-V compute dispatcher."""
    info = VknSpvRuntimeInfoC()
    rc = int(lib().vkn_spv_runtime_info(ctypes.byref(info)))
    check_rc(rc, "vkn_spv_runtime_info")
    return {
        "push_descriptor_active": bool(info.push_descriptor_active),
        "push_descriptor2_active": bool(info.push_descriptor2_active),
        "max_push_descriptors": int(info.max_push_descriptors),
        "inline_shader_module_active": bool(info.inline_shader_module_active),
        "pipeline_cache_active": bool(info.pipeline_cache_active),
        "pipeline_cache_loaded_bytes": int(info.pipeline_cache_loaded_bytes),
        "push_descriptor_dispatches": int(info.push_descriptor_dispatches),
        "pool_descriptor_dispatches": int(info.pool_descriptor_dispatches),
        "inline_pipelines_created": int(info.inline_pipelines_created),
        "module_pipelines_created": int(info.module_pipelines_created),
        "pipeline_cache_path": info.pipeline_cache_path.decode("utf-8", errors="replace"),
        "sync2_active": bool(info.sync2_active),
        "timeline_semaphore_active": bool(info.timeline_semaphore_active),
        "subgroup_size_control_active": bool(info.subgroup_size_control_active),
        "compute_full_subgroups_active": bool(info.compute_full_subgroups_active),
        "dedicated_transfer_queue_active": bool(info.dedicated_transfer_queue_active),
        "host_image_copy_active": bool(info.host_image_copy_active),
        "min_subgroup_size": int(info.min_subgroup_size),
        "max_subgroup_size": int(info.max_subgroup_size),
        "sync2_submits": int(info.sync2_submits),
        "legacy_submits": int(info.legacy_submits),
        "indirect_dispatches": int(info.indirect_dispatches),
        "specialized_pipelines_created": int(info.specialized_pipelines_created),
        "subgroup_size_controlled_pipelines": int(info.subgroup_size_controlled_pipelines),
        "ggml_syncs_skipped": int(info.ggml_syncs_skipped),
        "async_transfer_submits": int(info.async_transfer_submits),
        "host_image_copy_ops": int(info.host_image_copy_ops),
        "subgroup_rotate_active": bool(info.subgroup_rotate_active),
        "subgroup_rotate_clustered_active": bool(info.subgroup_rotate_clustered_active),
        "float_controls2_active": bool(info.float_controls2_active),
        "expect_assume_active": bool(info.expect_assume_active),
        "pipeline_robustness_active": bool(info.pipeline_robustness_active),
        "global_priority_active": bool(info.global_priority_active),
        "compute_queue_global_priority": _GLOBAL_PRIORITY_NAMES.get(
            int(info.compute_queue_global_priority), "medium"
        ),
        "compute_queue_global_priority_value": int(info.compute_queue_global_priority),
        "supported_global_priorities": [
            name
            for bit, name in (
                (0x1, "low"),
                (0x2, "medium"),
                (0x4, "high"),
                (0x8, "realtime"),
            )
            if int(info.supported_global_priorities_mask) & bit
        ],
        "robust_bounds_pipelines_created": int(info.robust_bounds_pipelines_created),
        "robust_disabled_pipelines_created": int(info.robust_disabled_pipelines_created),
        "fp64_active": bool(info.fp64_active),
        "int64_active": bool(info.int64_active),
        "fp16_active": bool(info.fp16_active),
        "int8_active": bool(info.int8_active),
        "storage_8bit_active": bool(info.storage_8bit_active),
        "int64_atomics_active": bool(info.int64_atomics_active),
        "shared_int64_atomics_active": bool(info.shared_int64_atomics_active),
        "atomic_float32_add_active": bool(info.atomic_float32_add_active),
        "atomic_shared_float32_add_active": bool(info.atomic_shared_float32_add_active),
        "atomic_float64_add_active": bool(info.atomic_float64_add_active),
        "atomic_float16_add_active": bool(info.atomic_float16_add_active),
        "atomic_float32_minmax_active": bool(info.atomic_float32_minmax_active),
        "atomic_shared_float32_minmax_active": bool(info.atomic_shared_float32_minmax_active),
        "atomic_float64_minmax_active": bool(info.atomic_float64_minmax_active),
        "shader_subgroup_clock_active": bool(info.shader_subgroup_clock_active),
        "shader_device_clock_active": bool(info.shader_device_clock_active),
        "maximal_reconvergence_active": bool(info.maximal_reconvergence_active),
        "quad_control_active": bool(info.quad_control_active),
        "compute_derivatives_quads_active": bool(info.compute_derivatives_quads_active),
        "compute_derivatives_linear_active": bool(info.compute_derivatives_linear_active),
        "bincount_wf32_uses_atomic_float": bool(info.bincount_wf32_uses_atomic_float),
    }


class batch:
    """Context manager for deferred async Vulkan SPIR-V command-buffer batching.

    Records consecutive SPIR-V dispatches into a single ``VkCommandBuffer`` separated
    by lightweight ``vkCmdPipelineBarrier``s and submits + waits once on exit (or
    automatically when reading back to CPU or crossing into a ggml op).
    """

    def __enter__(self) -> "batch":
        depth = getattr(_BATCH_DEPTH, "n", 0)
        _BATCH_DEPTH.n = depth + 1
        if depth == 0:
            lib().vkn_spv_begin_batch()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        depth = max(0, getattr(_BATCH_DEPTH, "n", 1) - 1)
        _BATCH_DEPTH.n = depth
        if depth == 0:
            rc = lib().vkn_spv_end_batch()
            check_rc(rc, "vkn_spv_end_batch")

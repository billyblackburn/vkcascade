"""Low-level ctypes bridge to libvknumpy.so (llama.cpp ggml-vulkan backend)."""

from __future__ import annotations

import atexit
import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Optional
import numpy as _np

# Dtypes matching cpp/vknumpy_ggml.h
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


def _find_library() -> Path:
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    candidates = [
        pkg_dir / "_lib" / "libvknumpy.so",
        pkg_dir / "_lib" / "vknumpy.dll",
        pkg_dir / "_lib" / "libvknumpy.dll",
        pkg_dir / "_lib" / "libvknumpy.dylib",
        repo_root / "build" / "libvknumpy.so",
        repo_root / "build" / "vknumpy.dll",
        repo_root / "build" / "Release" / "vknumpy.dll",
        pkg_dir.parent / "build" / "libvknumpy.so",
        pkg_dir.parent / "build" / "vknumpy.dll",
        pkg_dir.parent / "build" / "Release" / "vknumpy.dll",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise RuntimeError(
        "Could not find libvknumpy shared library. "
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
        tmp_icd = Path(tempfile.gettempdir()) / "vkdata_nvidia_icd.json"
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

        # vkpandas Track A & B bindings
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

        lib.vkn_dispatch_spv.argtypes = [
            c_void_p, c_size_t,
            c_void_p, c_void_p, ctypes.c_uint32,
            c_void_p, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.vkn_dispatch_spv.restype = c_int
        lib.vkn_spv_begin_batch.argtypes = []
        lib.vkn_spv_begin_batch.restype = c_int
        lib.vkn_spv_end_batch.argtypes = []
        lib.vkn_spv_end_batch.restype = c_int
        lib.vkn_spv_flush.argtypes = []
        lib.vkn_spv_flush.restype = c_int
        lib.vkn_spv_pending.argtypes = []
        lib.vkn_spv_pending.restype = c_int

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


class DeviceBuffer:
    """Owns a ggml-vulkan device allocation and frees it on GC."""

    __slots__ = ("ptr", "nbytes", "_lib")

    def __init__(self, nbytes: int) -> None:
        self._lib = lib()
        self.nbytes = int(nbytes)
        self.ptr = self._lib.vkn_buf_alloc(self.nbytes)
        if not self.ptr:
            err = self._lib.vkn_last_error().decode("utf-8", errors="replace")
            raise MemoryError(f"Failed to allocate {nbytes} bytes on Vulkan device: {err}")
        _mem_tracker.on_alloc(self.nbytes)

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

    def __del__(self) -> None:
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


def i64_array(values) -> ctypes.Array:
    arr_t = ctypes.c_int64 * len(values)
    return arr_t(*values)


def i32_array(values) -> ctypes.Array:
    arr_t = ctypes.c_int * len(values)
    return arr_t(*values)


_BATCH_DEPTH = threading.local()


def dispatch_spv_gpu(
    spv_bytes: bytes,
    bufs,
    push_data: bytes = b"",
    grid=(1, 1, 1),
    offsets=None,
) -> None:
    """Dispatch an arbitrary SPIR-V compute shader directly via libvknumpy (zero-copy + optional async batching)."""
    n_bufs = len(bufs)
    buf_ptrs = (ctypes.c_void_p * n_bufs)(*(b._buf.ptr for b in bufs)) if n_bufs > 0 else None
    off_arr = (
        (ctypes.c_size_t * n_bufs)(*(int(o) for o in offsets))
        if (offsets is not None and n_bufs > 0)
        else None
    )
    spv_buf = ctypes.create_string_buffer(spv_bytes, len(spv_bytes))
    push_buf = ctypes.create_string_buffer(push_data, len(push_data)) if push_data else None
    gx, gy, gz = int(grid[0]), int(grid[1]), int(grid[2])
    rc = lib().vkn_dispatch_spv(
        ctypes.addressof(spv_buf),
        len(spv_bytes),
        ctypes.addressof(buf_ptrs) if buf_ptrs is not None else 0,
        ctypes.addressof(off_arr) if off_arr is not None else 0,
        n_bufs,
        ctypes.addressof(push_buf) if push_buf is not None else 0,
        len(push_data),
        gx, gy, gz,
    )
    check_rc(rc, "vkn_dispatch_spv")


def flush() -> None:
    """Submit and synchronize any pending batched SPIR-V GPU dispatches."""
    rc = lib().vkn_spv_flush()
    check_rc(rc, "vkn_spv_flush")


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

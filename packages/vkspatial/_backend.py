"""Zero-copy Vulkan bridge from libvkspatial.so to vknumbers's VkDevice and VkBuffers."""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import c_float, c_int, c_int64, c_size_t, c_uint32, c_void_p
from pathlib import Path
from typing import Optional

import numpy as _np
import vknumbers as vnp
from vknumbers._backend import lib as vkn_lib

_lib: Optional[ctypes.CDLL] = None
_initialized: bool = False
_last_device_gen: int = 0


def _reset_vkspatial() -> None:
    global _initialized, _last_device_gen
    _initialized = False
    _last_device_gen = 0


from vknumbers._backend import register_device_reset_hook as _register_device_reset_hook  # noqa: E402

_register_device_reset_hook(_reset_vkspatial)


def _load_lib() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    lib_dir = Path(__file__).resolve().parent / "_lib"
    so_path = next(
        (p for p in (
            lib_dir / "libvkspatial.so",
            lib_dir / "vkspatial.dll",
            lib_dir / "libvkspatial.dll",
            lib_dir / "libvkspatial.dylib",
        ) if p.is_file()),
        None,
    )
    if so_path is None:
        raise RuntimeError(f"vkspatial shared library not found in {lib_dir}. Run `pixi run build`.")
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(so_path.parent))
    lib = ctypes.CDLL(str(so_path))

    lib.vksp_init.argtypes = [c_void_p, c_uint32, c_void_p, c_void_p]
    lib.vksp_init.restype = c_int
    lib.vksp_shutdown.argtypes = []
    lib.vksp_shutdown.restype = None

    lib.vksp_morton_2d.argtypes = [
        c_void_p, c_size_t,
        c_void_p, c_size_t,
        c_int64,
        c_float, c_float,
        c_float, c_float,
        c_void_p, c_size_t,
    ]
    lib.vksp_morton_2d.restype = c_int

    lib.vksp_point_in_polygon.argtypes = [
        c_void_p, c_size_t,
        c_void_p, c_size_t,
        c_int64,
        c_void_p, c_size_t,
        c_int,
        c_void_p, c_size_t,
    ]
    lib.vksp_point_in_polygon.restype = c_int

    lib.vksp_sjoin_polygons.argtypes = [
        c_void_p, c_size_t,
        c_void_p, c_size_t,
        c_int64,
        c_void_p,
        c_void_p,
        c_void_p,
        c_int,
        c_void_p, c_size_t,
    ]
    lib.vksp_sjoin_polygons.restype = c_int

    lib.vksp_barnes_hut_step.argtypes = [
        c_void_p, c_void_p,
        c_void_p, c_void_p,
        c_void_p, c_void_p,
        c_void_p, c_void_p,
        c_uint32,
        c_float, c_float, c_float, c_float, c_float, c_float, c_float,
    ]
    lib.vksp_barnes_hut_step.restype = c_int

    lib.vksp_dispatch_spv.argtypes = [
        c_void_p, c_size_t,
        c_void_p, c_uint32,
        c_void_p, c_uint32,
        c_uint32, c_uint32, c_uint32,
    ]
    lib.vksp_dispatch_spv.restype = c_int

    _lib = lib
    return lib


def _ensure_init() -> ctypes.CDLL:
    global _initialized, _last_device_gen
    lib = _load_lib()
    vl = vkn_lib()
    gen = int(vl.vkn_vk_device_generation())
    if _initialized and _last_device_gen == gen and gen != 0:
        return lib

    dev = vl.vkn_vk_get_device()
    qfam = vl.vkn_vk_get_compute_queue_family()
    if not dev or qfam == 0xFFFFFFFF:
        raise RuntimeError("vknumbers Vulkan device unavailable for vkspatial")
    submit_ptr = ctypes.cast(vl.vkn_vk_submit_compute, c_void_p).value
    sync_ptr = ctypes.cast(vl.vkn_vk_synchronize, c_void_p).value
    rc = lib.vksp_init(dev, qfam, submit_ptr, sync_ptr)
    if rc != 0:
        raise RuntimeError(f"vksp_init failed (rc={rc})")
    vl.vkn_vk_register_shutdown_hook(ctypes.cast(lib.vksp_shutdown, c_void_p).value)
    _last_device_gen = int(vl.vkn_vk_device_generation())
    _initialized = True
    return lib


def morton_2d_gpu(
    x: vnp.ndarray,
    y: vnp.ndarray,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> vnp.ndarray:
    """Compute 24-bit 2D Morton (Z-order) codes on GPU (zero-copy VkBuffer)."""
    lib = _ensure_init()
    vl = vkn_lib()
    xx = vnp.asarray(x, dtype=_np.float32).ravel().contiguous()
    yy = vnp.asarray(y, dtype=_np.float32).ravel().contiguous()
    if xx.size != yy.size:
        raise ValueError("x and y must have the same length")
    out = vnp.ndarray._empty_uninit((xx.size,), _np.int32)
    if xx.size == 0:
        return out
    rc = lib.vksp_morton_2d(
        vl.vkn_vk_get_raw_buffer(xx._buf.ptr), xx._offset,
        vl.vkn_vk_get_raw_buffer(yy._buf.ptr), yy._offset,
        xx.size,
        float(xmin), float(xmax),
        float(ymin), float(ymax),
        vl.vkn_vk_get_raw_buffer(out._buf.ptr), 0,
    )
    if rc != 0:
        raise RuntimeError(f"vksp_morton_2d failed (rc={rc})")
    return out


def point_in_polygon_gpu(x: vnp.ndarray, y: vnp.ndarray, poly_xy: vnp.ndarray) -> vnp.ndarray:
    """Test millions of (x, y) points against a polygon on GPU; returns int32 {0, 1} mask."""
    lib = _ensure_init()
    vl = vkn_lib()
    xx = vnp.asarray(x, dtype=_np.float32).ravel().contiguous()
    yy = vnp.asarray(y, dtype=_np.float32).ravel().contiguous()
    poly = vnp.asarray(poly_xy, dtype=_np.float32).ravel().contiguous()
    if xx.size != yy.size:
        raise ValueError("x and y must have the same length")
    if poly.size < 6 or (poly.size % 2) != 0:
        raise ValueError("poly_xy must have shape (M, 2) with M >= 3 vertices")
    n_verts = poly.size // 2
    out = vnp.ndarray._empty_uninit((xx.size,), _np.int32)
    if xx.size == 0:
        return out
    rc = lib.vksp_point_in_polygon(
        vl.vkn_vk_get_raw_buffer(xx._buf.ptr), xx._offset,
        vl.vkn_vk_get_raw_buffer(yy._buf.ptr), yy._offset,
        xx.size,
        vl.vkn_vk_get_raw_buffer(poly._buf.ptr), poly._offset,
        n_verts,
        vl.vkn_vk_get_raw_buffer(out._buf.ptr), 0,
    )
    if rc != 0:
        raise RuntimeError(f"vksp_point_in_polygon failed (rc={rc})")
    return out


def sjoin_polygons_gpu(
    x: vnp.ndarray,
    y: vnp.ndarray,
    verts_xy: vnp.ndarray,
    offsets: vnp.ndarray,
    bboxes: vnp.ndarray,
    n_polys: int,
) -> vnp.ndarray:
    """Single-pass zero-copy GPU multi-polygon spatial join; returns int32 zone_id (-1 if outside)."""
    lib = _ensure_init()
    vl = vkn_lib()
    xx = vnp.asarray(x, dtype=_np.float32).ravel().contiguous()
    yy = vnp.asarray(y, dtype=_np.float32).ravel().contiguous()
    vv = vnp.asarray(verts_xy, dtype=_np.float32).ravel().contiguous()
    oo = vnp.asarray(offsets, dtype=_np.int32).ravel().contiguous()
    bb = vnp.asarray(bboxes, dtype=_np.float32).ravel().contiguous()
    if xx.size != yy.size:
        raise ValueError("x and y must have the same length")
    out = vnp.ndarray._empty_uninit((xx.size,), _np.int32)
    if xx.size == 0 or n_polys <= 0:
        return out
    rc = lib.vksp_sjoin_polygons(
        vl.vkn_vk_get_raw_buffer(xx._buf.ptr), xx._offset,
        vl.vkn_vk_get_raw_buffer(yy._buf.ptr), yy._offset,
        xx.size,
        vl.vkn_vk_get_raw_buffer(vv._buf.ptr),
        vl.vkn_vk_get_raw_buffer(oo._buf.ptr),
        vl.vkn_vk_get_raw_buffer(bb._buf.ptr),
        int(n_polys),
        vl.vkn_vk_get_raw_buffer(out._buf.ptr), 0,
    )
    if rc != 0:
        raise RuntimeError(f"vksp_sjoin_polygons failed (rc={rc})")
    return out


def barnes_hut_step_gpu(
    src_pm: vnp.ndarray,
    src_vg: vnp.ndarray,
    dst_pm: vnp.ndarray,
    dst_vg: vnp.ndarray,
    leaf_heads: vnp.ndarray,
    particle_next: vnp.ndarray,
    tree_com: vnp.ndarray,
    tree_size: vnp.ndarray,
    n: int,
    G: float,
    softening_sq: float,
    dt: float,
    damping: float,
    theta: float,
    restitution: float,
    world_half: float,
) -> None:
    """Execute one 6-level 3D Barnes-Hut Morton octree gravity + collision step on GPU."""
    lib = _ensure_init()
    vl = vkn_lib()
    rc = lib.vksp_barnes_hut_step(
        vl.vkn_vk_get_raw_buffer(src_pm._buf.ptr),
        vl.vkn_vk_get_raw_buffer(src_vg._buf.ptr),
        vl.vkn_vk_get_raw_buffer(dst_pm._buf.ptr),
        vl.vkn_vk_get_raw_buffer(dst_vg._buf.ptr),
        vl.vkn_vk_get_raw_buffer(leaf_heads._buf.ptr),
        vl.vkn_vk_get_raw_buffer(particle_next._buf.ptr),
        vl.vkn_vk_get_raw_buffer(tree_com._buf.ptr),
        vl.vkn_vk_get_raw_buffer(tree_size._buf.ptr),
        int(n),
        float(G),
        float(softening_sq),
        float(dt),
        float(damping),
        float(theta),
        float(restitution),
        float(world_half),
    )
    if rc != 0:
        raise RuntimeError(f"vksp_barnes_hut_step failed (rc={rc})")


def dispatch_spv_gpu(
    spv_bytes: bytes,
    buffers: list,
    push_bytes: bytes,
    grid: tuple[int, int, int],
) -> None:
    """Dispatch a runtime-compiled SPIR-V compute shader zero-copy on vknumbers.ndarray buffers."""
    lib = _ensure_init()
    vl = vkn_lib()

    spv_arr = _np.frombuffer(spv_bytes, dtype=_np.uint32)
    n_bufs = len(buffers)
    raw_ptrs = (c_void_p * max(1, n_bufs))()
    for idx, buf in enumerate(buffers):
        if not isinstance(buf, vnp.ndarray):
            raise TypeError(f"Buffer argument {idx} must be a vknumbers.ndarray, got {type(buf)}")
        raw_ptrs[idx] = vl.vkn_vk_get_raw_buffer(buf._buf.ptr)

    pc_buf = ctypes.create_string_buffer(push_bytes) if push_bytes else None
    rc = lib.vksp_dispatch_spv(
        spv_arr.ctypes.data,
        len(spv_bytes),
        raw_ptrs if n_bufs > 0 else None,
        n_bufs,
        ctypes.addressof(pc_buf) if pc_buf is not None else None,
        len(push_bytes),
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
    )
    if rc != 0:
        raise RuntimeError(f"vksp_dispatch_spv failed (rc={rc})")

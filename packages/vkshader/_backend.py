"""Zero-copy Vulkan bridge from libvkshader.so to vknumbers's VkDevice and VkBuffers."""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import c_float, c_int, c_size_t, c_uint32, c_void_p
from pathlib import Path
from typing import Optional, Tuple

import numpy as _np
import vknumbers as vnp
from vknumbers._backend import lib as vkn_lib

_SHADE_HOW_MAP = {"eq_hist": 0, "log": 1, "cbrt": 2, "linear": 3}

_lib: Optional[ctypes.CDLL] = None
_initialized: bool = False
_last_device_gen: int = 0
_scratch_stats: Optional[vnp.ndarray] = None
_scratch_cdf: Optional[vnp.ndarray] = None
_BLOOM_SCRATCH: dict = {}
_HIC_IMAGE_CACHE: dict[Tuple[int, int], object] = {}
_HIC_STATS = {"uploads": 0, "downloads": 0}


def _close_hic_cache() -> None:
    for img in _HIC_IMAGE_CACHE.values():
        try:
            img.close()
        except Exception:
            pass
    _HIC_IMAGE_CACHE.clear()


def _reset_vkshader() -> None:
    global _initialized, _last_device_gen, _scratch_stats, _scratch_cdf
    import sys

    _initialized = False
    _last_device_gen = 0
    _scratch_stats = None
    _scratch_cdf = None
    _BLOOM_SCRATCH.clear()
    _close_hic_cache()
    for mod_name, attr_name in (
        ("vkshader.basemap", "_MOSAIC_GPU_CACHE"),
        ("vkshader.canvas", "_CAT_CODES_CACHE"),
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, attr_name):
            getattr(mod, attr_name).clear()


from vknumbers._backend import register_device_reset_hook as _register_device_reset_hook  # noqa: E402

_register_device_reset_hook(_reset_vkshader)


def _load_lib() -> ctypes.CDLL:
    global _lib
    if _lib is not None:
        return _lib
    lib_dir = Path(__file__).resolve().parent / "_lib"
    so_path = next(
        (p for p in (
            lib_dir / "libvkshader.so",
            lib_dir / "vkshader.dll",
            lib_dir / "libvkshader.dll",
            lib_dir / "libvkshader.dylib",
        ) if p.is_file()),
        None,
    )
    if so_path is None:
        raise RuntimeError(
            f"vkshader shared library not found in {lib_dir}. Build it with:\n"
            f"  cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel"
        )
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(so_path.parent))
    lib = ctypes.CDLL(str(so_path))

    lib.vks_init.argtypes = [c_void_p, c_uint32, c_void_p, c_void_p]
    lib.vks_init.restype = c_int
    lib.vks_shutdown.argtypes = []
    lib.vks_shutdown.restype = None

    lib.vks_shade_rgba.argtypes = [
        c_void_p, c_size_t,
        c_int, c_int,
        c_int, c_float,
        c_int,
        c_void_p, c_size_t,
        c_int, c_int,
        c_float, c_float, c_float, c_float,
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p, c_size_t,
    ]
    lib.vks_shade_rgba.restype = c_int

    lib.vks_raster_lines.argtypes = [
        c_void_p, c_size_t,
        c_void_p, c_size_t,
        c_void_p, c_size_t,
        c_void_p,
        c_uint32,
        c_int, c_int,
        c_int,
        c_float, c_float, c_float, c_float,
        c_void_p,
        c_void_p,
    ]
    lib.vks_raster_lines.restype = c_int

    lib.vks_shade_aux_rgba.argtypes = [
        c_void_p,
        c_void_p,
        c_int, c_int,
        c_int, c_float,
        c_float, c_float,
        c_void_p, c_size_t,
        c_int, c_int,
        c_float, c_float, c_float, c_float,
        c_void_p, c_size_t,
    ]
    lib.vks_shade_aux_rgba.restype = c_int

    lib.vks_raster_3d.argtypes = [
        c_void_p, c_size_t,
        c_void_p, c_size_t,
        c_void_p, c_size_t,
        c_void_p, c_size_t,
        c_void_p,
        c_void_p,
        c_uint32,
        c_int, c_int,
        c_int,
        c_void_p,
        c_void_p,
    ]
    lib.vks_raster_3d.restype = c_int

    lib.vks_shade_3d_rgba.argtypes = [
        c_void_p,
        c_void_p,
        c_void_p,
        c_int, c_int,
        c_float, c_float,
        c_void_p, c_size_t,
        c_int, c_int,
        c_float, c_float, c_float, c_float,
        c_void_p, c_size_t,
    ]
    lib.vks_shade_3d_rgba.restype = c_int

    lib.vks_hdr_bloom_rgba.argtypes = [
        c_void_p, c_void_p,
        c_void_p, c_void_p,
        c_void_p, c_void_p, c_void_p, c_void_p,
        c_int, c_int,
        c_float, c_float, c_float, c_float,
    ]
    lib.vks_hdr_bloom_rgba.restype = c_int

    _lib = lib
    return lib


def _ensure_init() -> ctypes.CDLL:
    global _initialized, _last_device_gen, _scratch_stats, _scratch_cdf
    lib = _load_lib()
    vl = vkn_lib()
    gen = int(vl.vkn_vk_device_generation())
    if _initialized:
        if _last_device_gen == gen and gen != 0:
            return lib
        _reset_vkshader()
    else:
        _scratch_stats = None
        _scratch_cdf = None

    dev = vl.vkn_vk_get_device()
    qfam = vl.vkn_vk_get_compute_queue_family()
    if not dev or qfam == 0xFFFFFFFF:
        raise RuntimeError("vknumbers Vulkan device is not available for zero-copy vkshader interop")

    # Pass C function pointers from libvkcore.so directly into libvkshader.so
    submit_ptr = ctypes.cast(vl.vkn_vk_submit_compute, c_void_p).value
    sync_ptr = ctypes.cast(vl.vkn_vk_synchronize, c_void_p).value

    rc = lib.vks_init(dev, qfam, submit_ptr, sync_ptr)
    if rc != 0:
        raise RuntimeError(f"vks_init failed (rc={rc})")

    vl.vkn_vk_register_shutdown_hook(ctypes.cast(lib.vks_shutdown, c_void_p).value)
    _scratch_stats = vnp.zeros((2050,), dtype=_np.int32)
    _scratch_cdf = vnp.zeros((2048,), dtype=_np.float32)
    _last_device_gen = int(vl.vkn_vk_device_generation())
    _initialized = True
    return lib


def shade_rgba_gpu(
    grid: vnp.ndarray,
    how: str = "eq_hist",
    alpha: float = 235.0 / 255.0,
    bg: Optional[vnp.ndarray] = None,
    uv_rect: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    spread_px: int = 0,
    cmap: object = "fire",
) -> vnp.ndarray:
    """Shade a 2D int32 count grid with any vkcolormaps colormap + optional GPU basemap compositing.

    Runs 100% on vknumbers's VkDevice with zero host intermediate copies.
    Returns a GPU int32 array of shape (H, W) whose bytes are packed RGBA8.
    """
    if how not in _SHADE_HOW_MAP:
        raise ValueError(f"Unsupported how={how!r}; expected one of {tuple(_SHADE_HOW_MAP)}")

    from vkcolormaps import get_lut_gpu

    lib = _ensure_init()
    vl = vkn_lib()

    g = vnp.asarray(grid, dtype=_np.int32).contiguous()
    if g.ndim != 2:
        raise ValueError(f"grid must be 2D, got shape {g.shape}")
    height, width = int(g.shape[0]), int(g.shape[1])

    grid_vkbuf = vl.vkn_vk_get_raw_buffer(g._buf.ptr)
    bg_vkbuf = None
    bg_off = 0
    bg_w = 0
    bg_h = 0
    if bg is not None:
        bg_arr = vnp.asarray(bg, dtype=_np.int32).contiguous()
        if bg_arr.ndim != 2:
            raise ValueError(f"bg must be 2D packed RGBA int32, got shape {bg_arr.shape}")
        bg_h, bg_w = int(bg_arr.shape[0]), int(bg_arr.shape[1])
        bg_vkbuf = vl.vkn_vk_get_raw_buffer(bg_arr._buf.ptr)
        bg_off = bg_arr._offset

    assert _scratch_stats is not None and _scratch_cdf is not None
    stats_vkbuf = vl.vkn_vk_get_raw_buffer(_scratch_stats._buf.ptr)
    cdf_vkbuf = vl.vkn_vk_get_raw_buffer(_scratch_cdf._buf.ptr)

    lut_g = get_lut_gpu(cmap)
    lut_vkbuf = vl.vkn_vk_get_raw_buffer(lut_g._buf.ptr)

    out = vnp.ndarray._empty_uninit((height, width), _np.int32)
    out_vkbuf = vl.vkn_vk_get_raw_buffer(out._buf.ptr)

    rc = lib.vks_shade_rgba(
        grid_vkbuf, g._offset,
        width, height,
        _SHADE_HOW_MAP[how], float(alpha),
        int(spread_px),
        bg_vkbuf, bg_off,
        bg_w, bg_h,
        float(uv_rect[0]), float(uv_rect[1]), float(uv_rect[2]), float(uv_rect[3]),
        stats_vkbuf,
        cdf_vkbuf,
        lut_vkbuf,
        out_vkbuf, 0,
    )
    if rc != 0:
        raise RuntimeError(f"vks_shade_rgba failed (rc={rc})")
    return out


def raster_lines_gpu(
    x: vnp.ndarray,
    y: vnp.ndarray,
    width: int,
    height: int,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    mode: int = 0,
    vals: Optional[vnp.ndarray] = None,
    palette: Optional[vnp.ndarray] = None,
) -> Tuple[vnp.ndarray, Optional[vnp.ndarray]]:
    """Rasterize NaN-separated polylines directly on Vulkan GPU.

    mode: 0=count, 1=mean (vals=float32), 2=cat (vals=int32, palette=256x uint32/int32 RGBA).
    Returns (grid_count, grid_aux) where grid_aux is None for mode=0.
    """
    lib = _ensure_init()
    vl = vkn_lib()

    xf = vnp.asarray(x, dtype=_np.float32).ravel().contiguous()
    yf = vnp.asarray(y, dtype=_np.float32).ravel().contiguous()
    n = min(xf.size, yf.size)

    x_vk = vl.vkn_vk_get_raw_buffer(xf._buf.ptr)
    y_vk = vl.vkn_vk_get_raw_buffer(yf._buf.ptr)

    v_vk = None
    v_off = 0
    if vals is not None:
        if mode == 1:
            vf = vnp.asarray(vals, dtype=_np.float32).ravel().contiguous()
        else:
            vf = vnp.asarray(vals, dtype=_np.int32).ravel().contiguous()
        v_vk = vl.vkn_vk_get_raw_buffer(vf._buf.ptr)
        v_off = vf._offset

    p_vk = None
    if palette is not None:
        pf = vnp.asarray(palette, dtype=_np.int32).ravel().contiguous()
        p_vk = vl.vkn_vk_get_raw_buffer(pf._buf.ptr)

    count_grid = vnp.ndarray._empty_uninit((height, width), _np.int32)
    c_vk = vl.vkn_vk_get_raw_buffer(count_grid._buf.ptr)

    aux_grid = None
    a_vk = None
    if mode == 1:
        aux_grid = vnp.ndarray._empty_uninit((height, width), _np.int32)
        a_vk = vl.vkn_vk_get_raw_buffer(aux_grid._buf.ptr)
    elif mode == 2:
        aux_grid = vnp.ndarray._empty_uninit((height, width, 3), _np.int32)
        a_vk = vl.vkn_vk_get_raw_buffer(aux_grid._buf.ptr)

    rc = lib.vks_raster_lines(
        x_vk, xf._offset,
        y_vk, yf._offset,
        v_vk, v_off,
        p_vk,
        int(n),
        int(width), int(height),
        int(mode),
        float(x_range[0]), float(x_range[1]), float(y_range[0]), float(y_range[1]),
        c_vk,
        a_vk,
    )
    if rc != 0:
        raise RuntimeError(f"vks_raster_lines failed (rc={rc})")
    return count_grid, aux_grid


def shade_aux_rgba_gpu(
    count_grid: vnp.ndarray,
    aux_grid: vnp.ndarray,
    mode: int,
    alpha: float = 235.0 / 255.0,
    vmin: float = 0.0,
    vmax: float = 250.0,
    bg: Optional[vnp.ndarray] = None,
    uv_rect: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> vnp.ndarray:
    """Shade mean (mode=1 fire, mode=2 fire_r) or categorical RGB (mode=3) line grids on GPU."""
    lib = _ensure_init()
    vl = vkn_lib()

    cg = vnp.asarray(count_grid, dtype=_np.int32).contiguous()
    ag = vnp.asarray(aux_grid, dtype=_np.int32).contiguous()
    height, width = int(cg.shape[0]), int(cg.shape[1])

    c_vk = vl.vkn_vk_get_raw_buffer(cg._buf.ptr)
    a_vk = vl.vkn_vk_get_raw_buffer(ag._buf.ptr)

    bg_vk = None
    bg_off = 0
    bg_w = 0
    bg_h = 0
    if bg is not None:
        bg_arr = vnp.asarray(bg, dtype=_np.int32).contiguous()
        bg_h, bg_w = int(bg_arr.shape[0]), int(bg_arr.shape[1])
        bg_vk = vl.vkn_vk_get_raw_buffer(bg_arr._buf.ptr)
        bg_off = bg_arr._offset

    out = vnp.ndarray._empty_uninit((height, width), _np.int32)
    out_vk = vl.vkn_vk_get_raw_buffer(out._buf.ptr)

    rc = lib.vks_shade_aux_rgba(
        c_vk, a_vk,
        width, height,
        int(mode), float(alpha),
        float(vmin), float(vmax),
        bg_vk, bg_off,
        bg_w, bg_h,
        float(uv_rect[0]), float(uv_rect[1]), float(uv_rect[2]), float(uv_rect[3]),
        out_vk, 0,
    )
    if rc != 0:
        raise RuntimeError(f"vks_shade_aux_rgba failed (rc={rc})")
    return out


def render_3d_gpu(
    x: vnp.ndarray,
    y: vnp.ndarray,
    z: vnp.ndarray,
    cam_params: _np.ndarray,
    width: int,
    height: int,
    mode: int = 1,
    vals: Optional[vnp.ndarray] = None,
    palette: Optional[vnp.ndarray] = None,
    alpha: float = 235.0 / 255.0,
    bg: Optional[vnp.ndarray] = None,
    uv_rect: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> vnp.ndarray:
    """Zero-copy GPU 3D perspective rasterization + tilted satellite ground-plane compositing."""
    lib = _ensure_init()
    vl = vkn_lib()

    xf = x if (isinstance(x, vnp.ndarray) and x.dtype == _np.float32) else vnp.asarray(x, dtype=_np.float32)
    yf = y if (isinstance(y, vnp.ndarray) and y.dtype == _np.float32) else vnp.asarray(y, dtype=_np.float32)
    zf = z if (isinstance(z, vnp.ndarray) and z.dtype == _np.float32) else vnp.asarray(z, dtype=_np.float32)
    xf = xf.ravel().contiguous()
    yf = yf.ravel().contiguous()
    zf = zf.ravel().contiguous()
    n = min(xf.size, yf.size, zf.size)

    x_vk = vl.vkn_vk_get_raw_buffer(xf._buf.ptr)
    y_vk = vl.vkn_vk_get_raw_buffer(yf._buf.ptr)
    z_vk = vl.vkn_vk_get_raw_buffer(zf._buf.ptr)

    v_vk = None
    v_off = 0
    if vals is not None:
        vf = vals if (isinstance(vals, vnp.ndarray) and vals.dtype == _np.int32) else vnp.asarray(vals, dtype=_np.int32)
        vf = vf.ravel().contiguous()
        v_vk = vl.vkn_vk_get_raw_buffer(vf._buf.ptr)
        v_off = vf._offset

    p_vk = None
    if palette is not None:
        pf = palette if (isinstance(palette, vnp.ndarray) and palette.dtype == _np.int32) else vnp.asarray(palette, dtype=_np.int32)
        pf = pf.ravel().contiguous()
        p_vk = vl.vkn_vk_get_raw_buffer(pf._buf.ptr)

    cam_g = vnp.array(_np.asarray(cam_params, dtype=_np.float32).ravel(), dtype=_np.float32)
    cam_vk = vl.vkn_vk_get_raw_buffer(cam_g._buf.ptr)

    count_grid = vnp.ndarray._empty_uninit((height, width), _np.int32)
    aux_grid = vnp.ndarray._empty_uninit((height, width, 3), _np.int32)
    c_vk = vl.vkn_vk_get_raw_buffer(count_grid._buf.ptr)
    a_vk = vl.vkn_vk_get_raw_buffer(aux_grid._buf.ptr)

    rc = lib.vks_raster_3d(
        x_vk, xf._offset,
        y_vk, yf._offset,
        z_vk, zf._offset,
        v_vk, v_off,
        p_vk,
        cam_vk,
        int(n),
        int(width), int(height),
        int(mode),
        c_vk,
        a_vk,
    )
    if rc != 0:
        raise RuntimeError(f"vks_raster_3d failed (rc={rc})")

    max_c = -1.0 if int(mode) == 4 else (float(vnp.max(count_grid).item()) if count_grid.size else 1.0)

    bg_vk = None
    bg_off = 0
    bg_w = 0
    bg_h = 0
    if bg is not None:
        bg_arr = vnp.asarray(bg, dtype=_np.int32).contiguous()
        bg_h, bg_w = int(bg_arr.shape[0]), int(bg_arr.shape[1])
        bg_vk = vl.vkn_vk_get_raw_buffer(bg_arr._buf.ptr)
        bg_off = bg_arr._offset

    out = vnp.ndarray._empty_uninit((height, width), _np.int32)
    out_vk = vl.vkn_vk_get_raw_buffer(out._buf.ptr)

    rc2 = lib.vks_shade_3d_rgba(
        c_vk, a_vk, cam_vk,
        int(width), int(height),
        float(alpha), (-1.0 if int(mode) == 4 else max(max_c, 1.0)),
        bg_vk, bg_off,
        bg_w, bg_h,
        float(uv_rect[0]), float(uv_rect[1]), float(uv_rect[2]), float(uv_rect[3]),
        out_vk, 0,
    )
    if rc2 != 0:
        raise RuntimeError(f"vks_shade_3d_rgba failed (rc={rc2})")
    return out


def _should_use_hic(override: Optional[bool] = None) -> bool:
    if override is not None:
        return bool(override)
    env = os.environ.get("VKSHADER_HOST_IMAGE_COPY", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    if env in ("1", "true", "yes", "on"):
        return True
    try:
        from vknumbers._backend import spv_runtime_info

        return bool(spv_runtime_info().get("host_image_copy_active", False))
    except Exception:
        return False


def _acquire_hic_image(width: int, height: int):
    from vknumbers._backend import HostImage2D

    _ensure_init()
    key = (int(height), int(width))
    img = _HIC_IMAGE_CACHE.get(key)
    if img is not None:
        return img
    if len(_HIC_IMAGE_CACHE) >= 8:
        old_key = next(iter(_HIC_IMAGE_CACHE))
        old_img = _HIC_IMAGE_CACHE.pop(old_key)
        try:
            old_img.close()
        except Exception:
            pass
    img = HostImage2D(width, height, "rgba8_unorm")
    _HIC_IMAGE_CACHE[key] = img
    return img


def upload_rgba_gpu(
    rgba: _np.ndarray,
    *,
    use_host_image_copy: Optional[bool] = None,
) -> vnp.ndarray:
    """Upload an ``(H, W, 4)`` uint8 RGBA image into a packed ``(H, W)`` int32 GPU array."""
    arr = _np.ascontiguousarray(rgba, dtype=_np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) uint8 RGBA array, got shape={arr.shape}")
    height, width = int(arr.shape[0]), int(arr.shape[1])

    if _should_use_hic(use_host_image_copy):
        _ensure_init()
        img = _acquire_hic_image(width, height)
        img.upload(arr)
        out = vnp.ndarray._empty_uninit((height, width), _np.int32)
        img.copy_to_buffer(out)
        _HIC_STATS["uploads"] += 1
        return out

    packed = arr.view(_np.int32).reshape(height, width)
    return vnp.array(packed, dtype=_np.int32)


def download_rgba_gpu(
    rgba_gpu: vnp.ndarray,
    *,
    use_host_image_copy: Optional[bool] = None,
) -> _np.ndarray:
    """Download a packed ``(H, W)`` int32 GPU RGBA image to ``(H, W, 4)`` uint8 NumPy array."""
    g = vnp.asarray(rgba_gpu, dtype=_np.int32).contiguous()
    if g.ndim != 2:
        raise ValueError(f"Expected 2D packed (H, W) int32 GPU buffer, got shape={g.shape}")
    height, width = int(g.shape[0]), int(g.shape[1])

    if _should_use_hic(use_host_image_copy):
        _ensure_init()
        img = _acquire_hic_image(width, height)
        img.copy_from_buffer(g)
        out = img.download()
        _HIC_STATS["downloads"] += 1
        return out

    return g.to_numpy().view(_np.uint8).reshape(height, width, 4)


def image_io_info() -> dict[str, object]:
    """Return ``VK_EXT_host_image_copy`` status & transfer counters for ``vkshader``."""
    from vknumbers._backend import spv_runtime_info

    try:
        rt_hic = bool(spv_runtime_info().get("host_image_copy_active", False))
    except Exception:
        rt_hic = False
    return {
        "host_image_copy_active": rt_hic and _should_use_hic(),
        "uploads": int(_HIC_STATS["uploads"]),
        "downloads": int(_HIC_STATS["downloads"]),
        "cached_images": len(_HIC_IMAGE_CACHE),
    }


def hdr_bloom_rgba_gpu(
    rgba_in: vnp.ndarray,
    intensity: float = 1.45,
    exposure: float = 1.75,
    threshold: float = 0.06,
    hdr_lift: float = 9.0,
) -> vnp.ndarray:
    """Single-command-buffer 3-mip Vulkan GPU HDR Bloom + ACES Filmic tone mapping (~1-2 ms)."""
    lib = _ensure_init()
    vl = vkn_lib()

    inp = vnp.asarray(rgba_in, dtype=_np.int32).contiguous()
    if inp.ndim != 2:
        raise ValueError(f"Expected packed (H, W) int32 RGBA GPU buffer, got {inp.shape}")
    height, width = int(inp.shape[0]), int(inp.shape[1])

    key = (height, width)
    scratch = _BLOOM_SCRATCH.get(key)
    if scratch is None:
        if len(_BLOOM_SCRATCH) > 4:
            _BLOOM_SCRATCH.clear()
        w1, h1 = max(1, width // 2), max(1, height // 2)
        w2, h2 = max(1, w1 // 2), max(1, h1 // 2)
        w3, h3 = max(1, w2 // 2), max(1, h2 // 2)
        scratch = (
            vnp.ndarray._empty_uninit((height, width, 4), _np.float32),  # hdr
            vnp.ndarray._empty_uninit((height, width, 4), _np.float32),  # bright
            vnp.ndarray._empty_uninit((h1, w1, 4), _np.float32),         # mip1
            vnp.ndarray._empty_uninit((h2, w2, 4), _np.float32),         # mip2
            vnp.ndarray._empty_uninit((h3, w3, 4), _np.float32),         # mip3
            vnp.ndarray._empty_uninit((h1, w1, 4), _np.float32),         # tmp
            vnp.ndarray._empty_uninit((height, width), _np.int32),       # out
        )
        _BLOOM_SCRATCH[key] = scratch

    hdr_b, br_b, m1_b, m2_b, m3_b, tmp_b, out_b = scratch
    rc = lib.vks_hdr_bloom_rgba(
        vl.vkn_vk_get_raw_buffer(inp._buf.ptr),
        vl.vkn_vk_get_raw_buffer(out_b._buf.ptr),
        vl.vkn_vk_get_raw_buffer(hdr_b._buf.ptr),
        vl.vkn_vk_get_raw_buffer(br_b._buf.ptr),
        vl.vkn_vk_get_raw_buffer(m1_b._buf.ptr),
        vl.vkn_vk_get_raw_buffer(m2_b._buf.ptr),
        vl.vkn_vk_get_raw_buffer(m3_b._buf.ptr),
        vl.vkn_vk_get_raw_buffer(tmp_b._buf.ptr),
        int(width), int(height),
        float(intensity), float(exposure), float(threshold), float(hdr_lift),
    )
    if rc != 0:
        raise RuntimeError(f"vks_hdr_bloom_rgba failed (rc={rc})")
    return out_b


def hdr_bloom(
    img,
    *,
    intensity: float = 1.45,
    exposure: float = 1.75,
    threshold: float = 0.06,
    hdr_lift: float = 9.0,
):
    """Apply zero-copy Vulkan GPU 3-mip HDR Bloom + ACES Filmic tone mapping.

    Accepts a ``ShadedImage``, an ``(H, W, 4)`` uint8 NumPy RGBA array, or a
    packed ``(H, W)`` int32 ``vnp.ndarray``. Returns the matching type.
    """
    from .canvas import ShadedImage

    if isinstance(img, ShadedImage):
        in_gpu = upload_rgba_gpu(img.rgba)
        out_gpu = hdr_bloom_rgba_gpu(in_gpu, intensity=intensity, exposure=exposure, threshold=threshold, hdr_lift=hdr_lift)
        out_rgba = download_rgba_gpu(out_gpu)
        return ShadedImage(rgba=out_rgba, x_range=img.x_range, y_range=img.y_range)
    if isinstance(img, vnp.ndarray):
        return hdr_bloom_rgba_gpu(img, intensity=intensity, exposure=exposure, threshold=threshold, hdr_lift=hdr_lift)
    arr = _np.ascontiguousarray(img, dtype=_np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        in_gpu = upload_rgba_gpu(arr)
        out_gpu = hdr_bloom_rgba_gpu(in_gpu, intensity=intensity, exposure=exposure, threshold=threshold, hdr_lift=hdr_lift)
        return download_rgba_gpu(out_gpu)
    raise ValueError(f"Expected ShadedImage, (H, W, 4) uint8 RGBA array, or (H, W) int32 vnp.ndarray; got {type(img)}")

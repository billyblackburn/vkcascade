"""GPU 2D image filtering (scipy.ndimage compatible): convolve, gaussian_filter, sobel, laplace, uniform_filter."""

from __future__ import annotations

import struct
from typing import Any, Dict, Optional, Tuple

import numpy as np
import vknumbers as vnp
from vknumbers._backend import dispatch_spv_gpu, register_device_reset_hook, spv_runtime_info
from vknumbers.kernel import _compile_glsl_to_spirv, resolve_spirv_target_env

from .special import _to_f32

_SPV_NDIMAGE: Dict[Tuple[str, str], bytes] = {}
_DERIVS_ACTIVE_CACHE: Optional[bool] = None


def _reset_ndimage_cache() -> None:
    global _DERIVS_ACTIVE_CACHE
    _DERIVS_ACTIVE_CACHE = None
    _SPV_NDIMAGE.clear()


register_device_reset_hook(_reset_ndimage_cache)


def _get_spv(name: str, src: str) -> bytes:
    env = resolve_spirv_target_env()
    key = (name, env)
    spv = _SPV_NDIMAGE.get(key)
    if spv is None:
        spv = _compile_glsl_to_spirv(src, target_env=env)
        _SPV_NDIMAGE[key] = spv
    return spv


def uses_compute_shader_derivatives() -> bool:
    """Return True when ``VK_KHR_compute_shader_derivatives`` (quad group) is active."""
    global _DERIVS_ACTIVE_CACHE
    if _DERIVS_ACTIVE_CACHE is None:
        try:
            _DERIVS_ACTIVE_CACHE = bool(
                vnp.is_vulkan_available() and spv_runtime_info().get("compute_derivatives_quads_active", False)
            )
        except Exception:
            _DERIVS_ACTIVE_CACHE = False
    return _DERIVS_ACTIVE_CACHE


_GLSL_GRADIENT_2D_HW = """#version 450
#extension GL_KHR_compute_shader_derivatives : require
layout(local_size_x = 8, local_size_y = 8) in;
layout(derivative_group_quadsKHR) in;
layout(set = 0, binding = 0) readonly buffer In { float inp[]; };
layout(set = 0, binding = 1) writeonly buffer OutGX { float gx[]; };
layout(set = 0, binding = 2) writeonly buffer OutGY { float gy[]; };
layout(set = 0, binding = 3) writeonly buffer OutMag { float mag[]; };
layout(push_constant) uniform PC { uint h; uint w; } pc;
void main() {
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    uint cx = min(x, pc.w - 1u);
    uint cy = min(y, pc.h - 1u);
    float v = inp[cy * pc.w + cx];
    float dx = dFdxFine(v);
    float dy = dFdyFine(v);
    if (x < pc.w && y < pc.h) {
        uint idx = y * pc.w + x;
        gx[idx] = dx;
        gy[idx] = dy;
        mag[idx] = abs(dx) + abs(dy);
    }
}
"""

_GLSL_GRADIENT_2D_SW = """#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) readonly buffer In { float inp[]; };
layout(set = 0, binding = 1) writeonly buffer OutGX { float gx[]; };
layout(set = 0, binding = 2) writeonly buffer OutGY { float gy[]; };
layout(set = 0, binding = 3) writeonly buffer OutMag { float mag[]; };
layout(push_constant) uniform PC { uint h; uint w; } pc;
void main() {
    uint x = gl_GlobalInvocationID.x;
    uint y = gl_GlobalInvocationID.y;
    if (x >= pc.w || y >= pc.h) return;
    uint cx = min(x, pc.w - 1u);
    uint cy = min(y, pc.h - 1u);
    uint x0 = min(cx & ~1u, pc.w - 1u);
    uint x1 = min(cx | 1u, pc.w - 1u);
    uint y0 = min(cy & ~1u, pc.h - 1u);
    uint y1 = min(cy | 1u, pc.h - 1u);
    float dx = inp[cy * pc.w + x1] - inp[cy * pc.w + x0];
    float dy = inp[y1 * pc.w + cx] - inp[y0 * pc.w + cx];
    uint idx = y * pc.w + x;
    gx[idx] = dx;
    gy[idx] = dy;
    mag[idx] = abs(dx) + abs(dy);
}
"""


def gradient_2d(img: Any) -> Tuple[vnp.ndarray, vnp.ndarray, vnp.ndarray]:
    """Compute 2x2 quad partial derivatives ``(gx, gy, mag)`` using hardware compute derivatives or fallback."""
    ig = _to_f32(img).contiguous()
    if ig.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {ig.shape}")
    h, w = ig.shape
    gx = vnp.ndarray._empty_uninit((h, w), np.float32)
    gy = vnp.ndarray._empty_uninit((h, w), np.float32)
    mag = vnp.ndarray._empty_uninit((h, w), np.float32)
    if h == 0 or w == 0:
        return gx, gy, mag
    spv = (
        _get_spv("gradient_2d_hw", _GLSL_GRADIENT_2D_HW)
        if uses_compute_shader_derivatives()
        else _get_spv("gradient_2d_sw", _GLSL_GRADIENT_2D_SW)
    )
    pc = struct.pack("<II", int(h), int(w))
    grid = ((w + 7) // 8, (h + 7) // 8, 1)
    dispatch_spv_gpu(spv, [ig, gx, gy, mag], pc, grid, offsets=[ig._offset, 0, 0, 0])
    return gx, gy, mag


def _pad_edge_2d(img: vnp.ndarray, ph: int, pw: int) -> vnp.ndarray:
    h, w = img.shape
    # Pad using fast GPU slice/concat or numpy-free pad
    arr = img.to_numpy()
    padded = np.pad(arr, ((ph, ph), (pw, pw)), mode="edge")
    return vnp.array(padded.astype(np.float32), dtype=np.float32)


def convolve(img: Any, kernel: Any) -> vnp.ndarray:
    """2D convolution with arbitrary (kh, kw) kernel on Vulkan GPU."""
    ig = _to_f32(img)
    if ig.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {ig.shape}")
    k_np = np.asarray(kernel, dtype=np.float32)[::-1, ::-1]
    kh, kw = k_np.shape
    ph, pw = kh // 2, kw // 2
    h, w = ig.shape
    pad = _pad_edge_2d(ig, ph, pw)
    out = vnp.zeros((h, w), dtype=np.float32)
    for dy in range(kh):
        for dx in range(kw):
            w_val = float(k_np[dy, dx])
            if abs(w_val) < 1e-12:
                continue
            out = out + pad[dy : dy + h, dx : dx + w] * w_val
    return out


def _convolve_separable_2d(img: Any, k1d: np.ndarray) -> vnp.ndarray:
    ig = _to_f32(img)
    h, w = ig.shape
    r = len(k1d) // 2
    # Horizontal pass
    pad_x = _pad_edge_2d(ig, 0, r)
    tmp = vnp.zeros((h, w), dtype=np.float32)
    for dx, wv in enumerate(k1d):
        if abs(float(wv)) > 1e-12:
            tmp = tmp + pad_x[:, dx : dx + w] * float(wv)
    # Vertical pass
    pad_y = _pad_edge_2d(tmp, r, 0)
    out = vnp.zeros((h, w), dtype=np.float32)
    for dy, wv in enumerate(k1d):
        if abs(float(wv)) > 1e-12:
            out = out + pad_y[dy : dy + h, :] * float(wv)
    return out


def gaussian_filter(img: Any, sigma: float = 1.0, truncate: float = 3.0) -> vnp.ndarray:
    """Separable 2D Gaussian blur on Vulkan GPU."""
    if sigma <= 0.0:
        return _to_f32(img)
    r = max(1, int(round(truncate * sigma)))
    xs = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (xs / float(sigma)) ** 2)
    k /= k.sum()
    return _convolve_separable_2d(img, k)


def uniform_filter(img: Any, size: int = 3) -> vnp.ndarray:
    """Separable 2D box/mean filter on Vulkan GPU."""
    s = max(1, int(size))
    if s % 2 == 0:
        s += 1
    k = np.full((s,), 1.0 / s, dtype=np.float32)
    return _convolve_separable_2d(img, k)


def sobel(img: Any, axis: Optional[int] = None) -> vnp.ndarray:
    """2D Sobel edge filter on Vulkan GPU (axis=0, axis=1, or magnitude when axis=None)."""
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    ky = kx.T
    if axis == 0:
        return convolve(img, ky)
    if axis == 1:
        return convolve(img, kx)
    gx = convolve(img, kx)
    gy = convolve(img, ky)
    return vnp.sqrt(gx * gx + gy * gy)


def laplace(img: Any) -> vnp.ndarray:
    """2D discrete Laplacian filter on Vulkan GPU."""
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    return convolve(img, k)

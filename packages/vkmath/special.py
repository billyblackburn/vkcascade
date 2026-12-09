"""GPU special mathematical functions (SciPy-compatible): expit, logit, erf, erfc, ndtr, softmax, logsumexp."""

from __future__ import annotations

import math
import struct
from typing import Any, Optional

import numpy as np
import vknumbers as vnp
from vknumbers._backend import dispatch_spv_gpu, spv_runtime_info
from vknumbers.cub import _WG, _grid, _launch


_GLSL_ERF_F64 = """#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer In { double xs[]; };
layout(set = 0, binding = 1) writeonly buffer Out { double ys[]; };
layout(push_constant) uniform PC { uint n; uint is_erfc; } pc;

double exp_f64(double x) {
    if (x < -745.0lf) return 0.0lf;
    if (x > 709.782712893384lf) return 1.0lf / 0.0lf;
    int k = int(floor(x * 1.4426950408889634074lf + 0.5lf));
    double r = (x - double(k) * 0.6931471803691238lf) - double(k) * 1.9082146973659064e-10lf;
    double p = 1.6059043836821613e-10lf;
    p = p * r + 2.08767569878681e-9lf;
    p = p * r + 2.505210838544172e-8lf;
    p = p * r + 2.7557319223985893e-7lf;
    p = p * r + 2.755731922398589e-6lf;
    p = p * r + 2.48015873015873e-5lf;
    p = p * r + 1.9841269841269841e-4lf;
    p = p * r + 1.388888888888889e-3lf;
    p = p * r + 8.333333333333333e-3lf;
    p = p * r + 4.1666666666666664e-2lf;
    p = p * r + 1.6666666666666666e-1lf;
    p = p * r + 0.5lf;
    p = p * r + 1.0lf;
    p = p * r + 1.0lf;
    return ldexp(p, k);
}

double erfc_cf_f64(double x) {
    double tiny = 1.0e-30lf;
    double f = x;
    double C = f;
    double D = 0.0lf;
    for (int k = 1; k <= 64; ++k) {
        double a = 0.5lf * double(k);
        D = x + a * D;
        if (abs(D) < tiny) D = tiny;
        C = x + a / C;
        if (abs(C) < tiny) C = tiny;
        D = 1.0lf / D;
        double delta = C * D;
        f *= delta;
        if (abs(delta - 1.0lf) < 1.0e-16lf) break;
    }
    return exp_f64(-x * x) / (1.7724538509055160273lf * f);
}

double erf_series_f64(double x) {
    double term = x;
    double s = x;
    double xx = x * x;
    for (int k = 1; k <= 80; ++k) {
        term *= (2.0lf * xx) / double(2 * k + 1);
        s += term;
        if (term <= s * 1.0e-16lf) break;
    }
    return 1.1283791670955125739lf * exp_f64(-xx) * s;
}

void main() {
    uint blk = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint i = blk * 256u + gl_LocalInvocationID.x;
    if (i >= pc.n) return;
    double x = xs[i];
    double ax = abs(x);
    double res;
    if (pc.is_erfc != 0u) {
        double pos = (ax < 1.5lf) ? (1.0lf - erf_series_f64(ax)) : erfc_cf_f64(ax);
        res = (x < 0.0lf) ? (2.0lf - pos) : pos;
    } else {
        double pos = (ax <= 3.0lf) ? erf_series_f64(ax) : (1.0lf - erfc_cf_f64(ax));
        res = (x < 0.0lf) ? -pos : pos;
    }
    ys[i] = res;
}
"""


def _erf_erfc_f64(x: Any, *, is_erfc: bool) -> vnp.ndarray:
    if not (vnp.is_vulkan_available() and spv_runtime_info().get("fp64_active", False)):
        raise RuntimeError("float64 erf/erfc requires Vulkan shaderFloat64 capability")
    xg = x if isinstance(x, vnp.ndarray) and x.dtype == np.dtype(np.float64) else vnp.asarray(x, dtype=np.float64)
    shape = xg.shape
    flat = xg.ravel().contiguous()
    out = vnp.ndarray._empty_uninit(shape, np.float64)
    if flat.size > 0:
        groups = max(1, (int(flat.size) + _WG - 1) // _WG)
        _launch(
            "vsp_erf_f64",
            _GLSL_ERF_F64,
            [flat, out],
            struct.pack("<II", int(flat.size), 1 if is_erfc else 0),
            groups,
        )
    return out


def _to_f32(a: Any) -> vnp.ndarray:
    if hasattr(a, "values") and isinstance(a.values, vnp.ndarray):
        arr = a.values
        return arr if arr.dtype == np.float32 else arr.astype(np.float32)
    if isinstance(a, vnp.ndarray):
        return a if a.dtype == np.float32 else a.astype(np.float32)
    return vnp.asarray(a, dtype=np.float32)


def expit(x: Any) -> vnp.ndarray:
    """Logistic sigmoid 1 / (1 + exp(-x)) on Vulkan GPU (fused SPIR-V)."""
    xg = _to_f32(x)
    with vnp.fuse():
        res = 1.0 / (1.0 + vnp.exp(-vnp.clip(xg, -40.0, 40.0)))
    return res


def logit(p: Any) -> vnp.ndarray:
    """Log-odds log(p / (1 - p)) on Vulkan GPU (fused SPIR-V)."""
    raw = _to_f32(p)
    with vnp.fuse():
        pg = vnp.clip(raw, 1e-7, 1.0 - 1e-7)
        res = vnp.log(pg / (1.0 - pg))
    return res


def erf(x: Any, dtype: Any = None) -> vnp.ndarray:
    """Error function erf(x) on Vulkan GPU (float32 fused SPIR-V or native shaderFloat64)."""
    if dtype is not None and np.dtype(dtype) == np.dtype(np.float64):
        return _erf_erfc_f64(x, is_erfc=False)
    xg = _to_f32(x)
    with vnp.fuse():
        ax = vnp.abs(xg)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = t * (
            0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
        )
        y = 1.0 - poly * vnp.exp(-(ax * ax))
        res = vnp.where(xg >= 0.0, y, -y)
    return res


def erfc(x: Any, dtype: Any = None) -> vnp.ndarray:
    """Complementary error function 1 - erf(x) on Vulkan GPU (float32 fused SPIR-V or native shaderFloat64)."""
    if dtype is not None and np.dtype(dtype) == np.dtype(np.float64):
        return _erf_erfc_f64(x, is_erfc=True)
    xg = _to_f32(x)
    with vnp.fuse():
        ax = vnp.abs(xg)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = t * (
            0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
        )
        y = 1.0 - poly * vnp.exp(-(ax * ax))
        res = 1.0 - vnp.where(xg >= 0.0, y, -y)
    return res


def ndtr(x: Any) -> vnp.ndarray:
    """Standard normal cumulative distribution function Phi(x) on Vulkan GPU (fused SPIR-V)."""
    xg = _to_f32(x)
    inv_sqrt2 = float(1.0 / math.sqrt(2.0))
    with vnp.fuse():
        xs = xg * inv_sqrt2
        ax = vnp.abs(xs)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = t * (
            0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
        )
        y = 1.0 - poly * vnp.exp(-(ax * ax))
        res = 0.5 * (1.0 + vnp.where(xs >= 0.0, y, -y))
    return res


def logsumexp(x: Any, axis: Optional[int] = None, keepdims: bool = False) -> vnp.ndarray:
    """Numerically stable log(sum(exp(x))) on Vulkan GPU."""
    xg = _to_f32(x)
    m = vnp.max(xg, axis=axis, keepdims=True)
    s = vnp.log(vnp.sum(vnp.exp(xg - m), axis=axis, keepdims=True)) + m
    if not keepdims:
        if axis is None:
            return s.reshape(())
        return vnp.squeeze(s, axis=axis) if hasattr(vnp, "squeeze") else vnp.array(np.squeeze(s.to_numpy(), axis=axis), dtype=np.float32)
    return s


def softmax(x: Any, axis: int = -1) -> vnp.ndarray:
    """Numerically stable softmax on Vulkan GPU."""
    xg = _to_f32(x)
    m = vnp.max(xg, axis=axis, keepdims=True)
    ex = vnp.exp(xg - m)
    return ex / vnp.sum(ex, axis=axis, keepdims=True)

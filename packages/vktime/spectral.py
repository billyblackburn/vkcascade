"""vktime.spectral: GPU autocorrelation, Radix-2 FFT, periodogram, anomaly detection, seasonal decomposition, & phase folding."""

from __future__ import annotations

import math
import struct
from typing import Any, Dict, Optional, Tuple

import numpy as np
import vknumbers as vnp
from vknumbers._backend import dispatch_spv_gpu, register_device_reset_hook
from vknumbers.kernel import _compile_glsl_to_spirv, resolve_spirv_target_env

from .features import _to_np_f32, rolling_mean, rolling_std

_FFT_SPV_CACHE: Dict[Tuple[str, ...], bytes] = {}


def _reset_fft_cache() -> None:
    _FFT_SPV_CACHE.clear()


register_device_reset_hook(_reset_fft_cache)


def fft_uses_subgroup_rotate() -> bool:
    """Return True when Vulkan 1.4 ``shaderSubgroupRotateClustered`` accelerates ``vktime.fft``."""
    try:
        from vknumbers._backend import spv_runtime_info

        if not vnp.is_vulkan_available():
            return False
        rt = spv_runtime_info()
        min_sg = int(rt.get("min_subgroup_size", 0))
        return (
            bool(rt.get("subgroup_rotate_clustered_active", False))
            and min_sg >= 2
            and (min_sg & (min_sg - 1)) == 0
        )
    except Exception:
        return False


def _fft_bitrev_and_intra_src(log_n: int, max_cluster: int, use_rot: bool) -> str:
    rot_ext = "#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_rotate : require\n" if use_rot else ""
    stages = []
    span = 2
    while use_rot and span <= max_cluster:
        half = span // 2
        stages.append(f"""    {{
        bool is_odd = (tid & {half}u) != 0u;
        float pr = subgroupClusteredRotate(r, {half}u, {span}u);
        float pi = subgroupClusteredRotate(im, {half}u, {span}u);
        float ar = is_odd ? pr : r;
        float ai = is_odd ? pi : im;
        float br = is_odd ? r : pr;
        float bi = is_odd ? im : pi;
        uint j = tid & {half - 1}u;
        float ang = sign_f * 6.283185307179586 * float(j) / {float(span)};
        float c = cos(ang);
        float s = sin(ang);
        float tr = br * c - bi * s;
        float ti = br * s + bi * c;
        r = is_odd ? (ar - tr) : (ar + tr);
        im = is_odd ? (ai - ti) : (ai + ti);
    }}""")
        span <<= 1
    stages_src = "\n".join(stages)
    return f"""#version 450
{rot_ext}layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) readonly buffer InRe {{ float in_re[]; }};
layout(set = 0, binding = 1) readonly buffer InIm {{ float in_im[]; }};
layout(set = 0, binding = 2) writeonly buffer OutRe {{ float out_re[]; }};
layout(set = 0, binding = 3) writeonly buffer OutIm {{ float out_im[]; }};
layout(push_constant) uniform PC {{ uint n; uint has_im; float sign_f; float scale; }} pc;
uint bitrev(uint x) {{
    uint r = 0u;
    for (int k = 0; k < {log_n}; ++k) {{
        r = (r << 1u) | (x & 1u);
        x >>= 1u;
    }}
    return r;
}}
void main() {{
    uint tid = gl_GlobalInvocationID.x;
    float sign_f = pc.sign_f;
    float r = 0.0;
    float im = 0.0;
    if (tid < pc.n) {{
        uint rv = bitrev(tid);
        r = in_re[rv];
        im = (pc.has_im != 0u) ? in_im[rv] : 0.0;
    }}
{stages_src}
    if (tid < pc.n) {{
        out_re[tid] = r * pc.scale;
        out_im[tid] = im * pc.scale;
    }}
}}
"""


_FFT_GLOBAL_STAGE_GLSL = """#version 450
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0) buffer BufRe { float re[]; };
layout(set = 0, binding = 1) buffer BufIm { float im[]; };
layout(push_constant) uniform PC { uint half_n; uint half_span; float sign_f; float scale; } pc;
void main() {
    uint k = gl_GlobalInvocationID.x;
    if (k >= pc.half_n) return;
    uint hs = pc.half_span;
    uint grp = k / hs;
    uint j = k - grp * hs;
    uint i0 = grp * (hs * 2u) + j;
    uint i1 = i0 + hs;
    float ar = re[i0];
    float ai = im[i0];
    float br = re[i1];
    float bi = im[i1];
    float ang = pc.sign_f * 6.283185307179586 * float(j) / float(hs * 2u);
    float c = cos(ang);
    float s = sin(ang);
    float tr = br * c - bi * s;
    float ti = br * s + bi * c;
    re[i0] = (ar + tr) * pc.scale;
    im[i0] = (ai + ti) * pc.scale;
    re[i1] = (ar - tr) * pc.scale;
    im[i1] = (ai - ti) * pc.scale;
}
"""


def _get_fft_spv(key: Tuple[str, ...], glsl_fn) -> bytes:
    env = resolve_spirv_target_env()
    full_key = (env, *key)
    spv = _FFT_SPV_CACHE.get(full_key)
    if spv is None:
        spv = _compile_glsl_to_spirv(glsl_fn(), target_env=env)
        _FFT_SPV_CACHE[full_key] = spv
    return spv


def fft(
    x: Any,
    imag: Optional[Any] = None,
    *,
    inverse: bool = False,
) -> Tuple[vnp.ndarray, vnp.ndarray]:
    """Compute 1D Radix-2 Cooley-Tukey FFT on Vulkan GPU (returns ``(real, imag)``)."""
    re_in = x if isinstance(x, vnp.ndarray) and x.dtype == np.float32 else vnp.asarray(_to_np_f32(x).ravel(), dtype=np.float32)
    re_in = re_in.ravel().contiguous()
    n = re_in.size
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"vktime.fft requires power-of-2 length >= 1, got n={n}")

    has_im = imag is not None
    if has_im:
        im_in = imag if isinstance(imag, vnp.ndarray) and imag.dtype == np.float32 else vnp.asarray(_to_np_f32(imag).ravel(), dtype=np.float32)
        im_in = im_in.ravel().contiguous()
        if im_in.size != n:
            raise ValueError(f"imag length {im_in.size} does not match real length {n}")
    else:
        im_in = re_in

    if n == 1:
        out_r = re_in.copy()
        out_i = im_in.copy() if has_im else vnp.zeros((1,), dtype=np.float32)
        return out_r, out_i

    log_n = int(math.log2(n))
    use_rot = fft_uses_subgroup_rotate()
    if use_rot:
        from vknumbers._backend import spv_runtime_info

        min_sg = int(spv_runtime_info()["min_subgroup_size"])
        max_cluster = min(n, min_sg)
        if max_cluster < 2:
            use_rot = False
            max_cluster = 1
    else:
        max_cluster = 1

    out_re = vnp.ndarray._empty_uninit((n,), np.float32)
    out_im = vnp.ndarray._empty_uninit((n,), np.float32)

    sign_f = 1.0 if inverse else -1.0
    only_stage1 = (max_cluster >= n) if use_rot else False
    stage1_scale = (1.0 / float(n)) if (inverse and only_stage1) else 1.0

    spv1 = _get_fft_spv(
        ("bitrev_rot" if use_rot else "bitrev", str(log_n), str(max_cluster)),
        lambda: _fft_bitrev_and_intra_src(log_n, max_cluster, use_rot),
    )
    spv_stage = None if only_stage1 else _get_fft_spv(("global_stage",), lambda: _FFT_GLOBAL_STAGE_GLSL)

    gx1 = (n + 63) // 64
    half_n = n // 2
    gx_s = (half_n + 63) // 64

    with vnp.batch():
        dispatch_spv_gpu(
            spv1,
            [re_in, im_in, out_re, out_im],
            struct.pack("<IIff", n, 1 if has_im else 0, sign_f, stage1_scale),
            (gx1, 1, 1),
            offsets=[re_in._offset, im_in._offset, out_re._offset, out_im._offset],
        )
        if not only_stage1:
            assert spv_stage is not None
            half_span = max_cluster if use_rot else 1
            while half_span <= half_n:
                is_last = (half_span == half_n)
                sc = (1.0 / float(n)) if (inverse and is_last) else 1.0
                dispatch_spv_gpu(
                    spv_stage,
                    [out_re, out_im],
                    struct.pack("<IIff", half_n, half_span, sign_f, sc),
                    (gx_s, 1, 1),
                    offsets=[out_re._offset, out_im._offset],
                )
                half_span <<= 1

    return out_re, out_im


def ifft(re: Any, im: Optional[Any] = None) -> Tuple[vnp.ndarray, vnp.ndarray]:
    """Compute 1D inverse Radix-2 FFT on Vulkan GPU (returns ``(real, imag)``)."""
    return fft(re, im, inverse=True)


def rfft(x: Any) -> Tuple[vnp.ndarray, vnp.ndarray]:
    """Compute positive-frequency bins ``0..N//2`` of a real power-of-2 GPU 1D FFT."""
    re, im = fft(x, None, inverse=False)
    half = (re.size // 2) + 1
    return re[:half].contiguous(), im[:half].contiguous()


def autocorrelation(x: Any, max_lag: int = 50) -> vnp.ndarray:
    """Compute the Autocorrelation Function (ACF) for lags ``0..max_lag`` on Vulkan GPU."""
    arr = _to_np_f32(x).ravel()
    n = len(arr)
    ml = min(int(max_lag), n - 1)
    if ml < 0:
        raise ValueError("max_lag must be >= 0")

    centered = arr - float(np.mean(arr))
    denom = float(np.dot(centered, centered))
    if denom <= 1e-12:
        out = np.zeros(ml + 1, dtype=np.float32)
        out[0] = 1.0
        return vnp.array(out, dtype=np.float32)

    # Build lagged matrix (ml+1, n) and compute all lags in ONE Vulkan GPU matvec!
    lag_mat = np.zeros((ml + 1, n), dtype=np.float32)
    for lag in range(ml + 1):
        lag_mat[lag, : n - lag] = centered[lag:]

    acf_gpu = (vnp.array(lag_mat, dtype=np.float32) @ vnp.array(centered[:, None], dtype=np.float32)).reshape(-1)
    return acf_gpu / np.float32(denom)


def periodogram(x: Any, *, sample_rate: float = 1.0, detrend: bool = True) -> Tuple[np.ndarray, vnp.ndarray]:
    """Compute the one-sided Power Spectral Density ``(frequencies, power)`` of a 1D signal.

    Peaks in ``power`` reveal hidden periodicities (e.g. 11-year solar cycle,
    24-hour daily demand cycle, or an exoplanet's orbital period).
    """
    arr_np = _to_np_f32(x).ravel()
    n = len(arr_np)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate)).astype(np.float32)

    if n >= 16 and (n & (n - 1)) == 0 and vnp.is_vulkan_available():
        sig_gpu = vnp.array(arr_np, dtype=np.float32)
        if detrend:
            sig_gpu = sig_gpu - vnp.mean(sig_gpu)
        re_g, im_g = rfft(sig_gpu)
        with vnp.fuse():
            power_g = (re_g * re_g + im_g * im_g) / np.float32(max(n, 1))
        return freqs, power_g

    arr = arr_np.astype(np.float64)
    if detrend:
        arr = arr - np.mean(arr)
    spec = np.fft.rfft(arr)
    power = (np.abs(spec) ** 2) / max(n, 1)
    return freqs, vnp.array(power.astype(np.float32), dtype=np.float32)


def detect_anomalies(
    x: Any,
    *,
    window: int = 25,
    threshold: float = 3.0,
    direction: str = "both",
    robust: bool = True,
) -> Tuple[vnp.ndarray, np.ndarray, np.ndarray]:
    """Detect spikes or transit dips using local rolling Z-scores (robust MAD or mean/std).

    Parameters
    ----------
    x : array-like
        1D time series.
    window : int
        Causal rolling window size for local baseline & spread.
    threshold : float
        Z-score magnitude threshold (default ``3.0`` sigma).
    direction : {'both', 'high', 'low'}
        ``'both'`` flags spikes and dips; ``'low'`` flags downward dips (e.g. exoplanet transits!);
        ``'high'`` flags upward spikes.
    robust : bool
        If True (default), uses rolling median & MAD (``1.4826 * median(|x - med|)``) so
        multi-point spikes/dips cannot inflate their own standard deviation and mask themselves.

    Returns
    -------
    z_scores_gpu : vnp.ndarray
        Local rolling Z-score at every timestep.
    indices : np.ndarray
        Integer indices where anomalies were detected.
    mask : np.ndarray
        Boolean mask of detected anomalies.
    """
    arr_np = _to_np_f32(x).ravel()
    arr_gpu = vnp.array(arr_np, dtype=np.float32)
    if robust:
        from .features import _window_view_1d

        win = _window_view_1d(arr_np, window)
        med = np.median(win, axis=1).astype(np.float32)
        mad = np.median(np.abs(win - med[:, None]), axis=1).astype(np.float32)
        scale = np.maximum(1.4826 * mad, 1e-6).astype(np.float32)
        z_gpu = (arr_gpu - vnp.array(med, dtype=np.float32)) / vnp.array(scale, dtype=np.float32)
    else:
        mu = rolling_mean(arr_gpu, window)
        sd = rolling_std(arr_gpu, window, eps=1e-6)
        z_gpu = (arr_gpu - mu) / sd
    z_np = z_gpu.to_numpy()

    d = direction.lower()
    t = float(threshold)
    if d == "both":
        mask = np.abs(z_np) >= t
    elif d == "high":
        mask = z_np >= t
    elif d == "low":
        mask = z_np <= -t
    else:
        raise ValueError(f"direction must be 'both', 'high', or 'low', got {direction!r}")

    indices = np.nonzero(mask)[0].astype(np.int32)
    return z_gpu, indices, mask


def seasonal_decompose(x: Any, period: int) -> Tuple[vnp.ndarray, vnp.ndarray, vnp.ndarray]:
    """Additive seasonal decomposition into ``(trend, seasonal, residual)`` on Vulkan GPU."""
    p = int(period)
    if p < 2:
        raise ValueError(f"period must be >= 2, got {period}")
    arr = _to_np_f32(x).ravel()
    n = len(arr)
    if n < 2 * p:
        raise ValueError(f"Series length {n} must be >= 2 * period ({2 * p})")

    # Centered moving average for smooth trend
    half = p // 2
    kernel = np.ones(p, dtype=np.float32) / float(p)
    pad = np.pad(arr, (half, p - 1 - half), mode="edge")
    trend = np.convolve(pad, kernel, mode="valid").astype(np.float32)

    detrended = arr - trend
    seasonal_pattern = np.array([np.mean(detrended[i::p]) for i in range(p)], dtype=np.float32)
    seasonal_pattern -= float(np.mean(seasonal_pattern))
    seasonal = np.resize(seasonal_pattern, n).astype(np.float32)
    residual = (arr - trend - seasonal).astype(np.float32)

    return (
        vnp.array(trend, dtype=np.float32),
        vnp.array(seasonal, dtype=np.float32),
        vnp.array(residual, dtype=np.float32),
    )


def phase_fold(
    times: Any,
    values: Any,
    period: float,
    *,
    t0: float = 0.0,
) -> Tuple[np.ndarray, vnp.ndarray]:
    """Fold a periodic signal (e.g. a star's light curve) onto phase ``[-0.5, 0.5)``.

    Repeating dips (like an exoplanet transiting every ``period`` days) align at
    ``phase = 0.0`` so even faint signals stand out unmistakably.
    """
    p = float(period)
    if p <= 0.0:
        raise ValueError(f"period must be > 0, got {period}")
    t_np = np.asarray(times, dtype=np.float64).ravel()
    v_np = _to_np_f32(values).ravel()
    if len(t_np) != len(v_np):
        raise ValueError("times and values must have the same length")

    phase = ((t_np - float(t0) + 0.5 * p) % p) / p - 0.5
    order = np.argsort(phase)
    return phase[order].astype(np.float32), v_np[order].astype(np.float32)

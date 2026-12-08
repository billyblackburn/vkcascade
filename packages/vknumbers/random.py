"""vknumbers.random: Pure-Vulkan SPIR-V Philox-4x32-10 counter-based GPU PRNG.

Generates uniform, normal (Box-Muller), integer (Lemire fast-range), Bernoulli,
and exponential random arrays directly in Vulkan VRAM with zero CPU generation
and zero host-to-device transfers.
"""

from __future__ import annotations

import math
import os
import struct
from typing import Any, Dict, Optional, Tuple, Union

import numpy as _np

from ._backend import dispatch_spv_gpu
from .device import is_vulkan_available
from .kernel import _compile_glsl_to_spirv
from .ndarray import ndarray


# =====================================================================
# Philox-4x32-10 SPIR-V Kernels (Salmon et al., SC'11; same PRNG as cuRAND/PyTorch/JAX)
# =====================================================================

_PHILOX_FUNC = """
uvec4 philox4x32_10(uvec4 ctr, uvec2 key) {
    const uint M0 = 0xD2511F53u;
    const uint M1 = 0xCD9E8D57u;
    const uint W0 = 0x9E3779B9u;
    const uint W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; ++r) {
        uint hi0, lo0, hi1, lo1;
        umulExtended(M0, ctr.x, hi0, lo0);
        umulExtended(M1, ctr.z, hi1, lo1);
        ctr = uvec4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}
"""

_GLSL_PHILOX_UNIFORM_F32 = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer Out {{ float dst[]; }};
layout(push_constant) uniform PC {{
    uint n;
    uint key0;
    uint key1;
    uint off_lo;
    uint off_hi;
    float low;
    float span;
}};
{_PHILOX_FUNC}
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    uint base = gid * 4u;
    if (base >= n) return;
    uvec4 r = philox4x32_10(uvec4(gid, 0u, off_lo, off_hi), uvec2(key0, key1));
    const float INV = 1.0 / 16777216.0; // 2^-24 exact uniform in [0, 1)
    dst[base] = low + span * (float(r.x >> 8u) * INV);
    if (base + 1u < n) dst[base + 1u] = low + span * (float(r.y >> 8u) * INV);
    if (base + 2u < n) dst[base + 2u] = low + span * (float(r.z >> 8u) * INV);
    if (base + 3u < n) dst[base + 3u] = low + span * (float(r.w >> 8u) * INV);
}}
"""

_GLSL_PHILOX_NORMAL_F32 = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer Out {{ float dst[]; }};
layout(push_constant) uniform PC {{
    uint n;
    uint key0;
    uint key1;
    uint off_lo;
    uint off_hi;
    float loc;
    float scale;
}};
{_PHILOX_FUNC}
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    uint base = gid * 4u;
    if (base >= n) return;
    uvec4 r = philox4x32_10(uvec4(gid, 1u, off_lo, off_hi), uvec2(key0, key1));
    const float INV = 1.0 / 16777216.0;
    const float TWO_PI = 6.28318530717958647692;
    // Shift by +0.5/2^24 so u1, u3 are strictly in (0, 1) -> finite log
    float u1 = (float(r.x >> 8u) + 0.5) * INV;
    float u2 = float(r.y >> 8u) * INV;
    float u3 = (float(r.z >> 8u) + 0.5) * INV;
    float u4 = float(r.w >> 8u) * INV;

    float rad0 = sqrt(-2.0 * log(u1));
    float ang0 = TWO_PI * u2;
    float rad1 = sqrt(-2.0 * log(u3));
    float ang1 = TWO_PI * u4;

    dst[base] = loc + scale * (rad0 * cos(ang0));
    if (base + 1u < n) dst[base + 1u] = loc + scale * (rad0 * sin(ang0));
    if (base + 2u < n) dst[base + 2u] = loc + scale * (rad1 * cos(ang1));
    if (base + 3u < n) dst[base + 3u] = loc + scale * (rad1 * sin(ang1));
}}
"""

_GLSL_PHILOX_RANDINT_I32 = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer Out {{ int dst[]; }};
layout(push_constant) uniform PC {{
    uint n;
    uint key0;
    uint key1;
    uint off_lo;
    uint off_hi;
    int low;
    uint span;
}};
{_PHILOX_FUNC}
int map_u32(uint u, int lo, uint sp) {{
    uint hi, lo_p;
    umulExtended(u, sp, hi, lo_p);
    return int(uint(lo) + hi);
}}
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    uint base = gid * 4u;
    if (base >= n) return;
    uvec4 r = philox4x32_10(uvec4(gid, 2u, off_lo, off_hi), uvec2(key0, key1));
    dst[base] = map_u32(r.x, low, span);
    if (base + 1u < n) dst[base + 1u] = map_u32(r.y, low, span);
    if (base + 2u < n) dst[base + 2u] = map_u32(r.z, low, span);
    if (base + 3u < n) dst[base + 3u] = map_u32(r.w, low, span);
}}
"""

_GLSL_PHILOX_BERNOULLI_F32 = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer Out {{ float dst[]; }};
layout(push_constant) uniform PC {{
    uint n;
    uint key0;
    uint key1;
    uint off_lo;
    uint off_hi;
    float prob;
}};
{_PHILOX_FUNC}
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    uint base = gid * 4u;
    if (base >= n) return;
    uvec4 r = philox4x32_10(uvec4(gid, 3u, off_lo, off_hi), uvec2(key0, key1));
    const float INV = 1.0 / 16777216.0;
    dst[base] = (float(r.x >> 8u) * INV < prob) ? 1.0 : 0.0;
    if (base + 1u < n) dst[base + 1u] = (float(r.y >> 8u) * INV < prob) ? 1.0 : 0.0;
    if (base + 2u < n) dst[base + 2u] = (float(r.z >> 8u) * INV < prob) ? 1.0 : 0.0;
    if (base + 3u < n) dst[base + 3u] = (float(r.w >> 8u) * INV < prob) ? 1.0 : 0.0;
}}
"""

_GLSL_PHILOX_EXPONENTIAL_F32 = f"""#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer Out {{ float dst[]; }};
layout(push_constant) uniform PC {{
    uint n;
    uint key0;
    uint key1;
    uint off_lo;
    uint off_hi;
    float scale;
}};
{_PHILOX_FUNC}
void main() {{
    uint gid = gl_GlobalInvocationID.x;
    uint base = gid * 4u;
    if (base >= n) return;
    uvec4 r = philox4x32_10(uvec4(gid, 4u, off_lo, off_hi), uvec2(key0, key1));
    const float INV = 1.0 / 16777216.0;
    dst[base] = -scale * log((float(r.x >> 8u) + 0.5) * INV);
    if (base + 1u < n) dst[base + 1u] = -scale * log((float(r.y >> 8u) + 0.5) * INV);
    if (base + 2u < n) dst[base + 2u] = -scale * log((float(r.z >> 8u) + 0.5) * INV);
    if (base + 3u < n) dst[base + 3u] = -scale * log((float(r.w >> 8u) + 0.5) * INV);
}}
"""


_SPV_CACHE: Dict[str, bytes] = {}


def _get_spv(name: str, glsl: str) -> bytes:
    spv = _SPV_CACHE.get(name)
    if spv is None:
        spv = _compile_glsl_to_spirv(glsl)
        _SPV_CACHE[name] = spv
    return spv


def _normalize_size(size: Any) -> Tuple[int, ...]:
    if size is None:
        return ()
    if isinstance(size, (int, _np.integer)):
        return (int(size),)
    return tuple(int(s) for s in size)


def _seed_to_u64(seed: Any) -> int:
    if seed is None:
        return int.from_bytes(os.urandom(8), "little")
    if isinstance(seed, (int, _np.integer)):
        # SplitMix64 hash so small seeds (0, 1, 42) have full 64-bit entropy
        z = (int(seed) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    arr = _np.asarray(seed, dtype=_np.uint64).ravel()
    acc = 0x243F6A8885A308D3
    for v in arr:
        acc = _seed_to_u64(acc ^ int(v))
    return acc


class Generator:
    """Counter-based Philox-4x32-10 Vulkan GPU Random Number Generator.

    Mirrors ``numpy.random.Generator`` while generating float32 / int32 arrays
    directly in Vulkan VRAM with zero CPU generation or PCIe uploads.
    """

    def __init__(self, seed: Any = None) -> None:
        self._key_u64: int = _seed_to_u64(seed)
        self._stream: int = 0
        self._cpu_fallback = _np.random.default_rng(self._key_u64)

    def _next_stream(self) -> Tuple[int, int, int, int]:
        s = self._stream
        self._stream = (s + 1) & 0xFFFFFFFFFFFFFFFF
        key0 = self._key_u64 & 0xFFFFFFFF
        key1 = (self._key_u64 >> 32) & 0xFFFFFFFF
        off_lo = s & 0xFFFFFFFF
        off_hi = (s >> 32) & 0xFFFFFFFF
        return key0, key1, off_lo, off_hi

    def _dispatch_4x(self, spv_name: str, glsl: str, shape: Tuple[int, ...], dt: Any, pc: bytes) -> ndarray:
        out = ndarray._empty_uninit(shape, dt)
        n = int(out.size)
        if n > 0:
            n_threads = (n + 3) // 4
            n_groups = (n_threads + 255) // 256
            spv = _get_spv(spv_name, glsl)
            dispatch_spv_gpu(spv, [out], pc, (n_groups, 1, 1))
        return out

    def random(self, size: Any = None, dtype: Any = _np.float32) -> ndarray:
        """Return random floats in the half-open interval ``[0.0, 1.0)`` on GPU."""
        return self.uniform(0.0, 1.0, size=size, dtype=dtype)

    def uniform(
        self, low: float = 0.0, high: float = 1.0, size: Any = None, dtype: Any = _np.float32
    ) -> ndarray:
        """Draw samples from a uniform distribution ``[low, high)`` directly on Vulkan GPU."""
        shape = _normalize_size(size)
        dt = _np.dtype(dtype)
        n = math.prod(shape) if shape else 1
        if is_vulkan_available() and dt in (_np.float32, _np.float16, _np.float64):
            key0, key1, off_lo, off_hi = self._next_stream()
            lo = float(low)
            span = float(high) - lo
            pc = struct.pack("<IIIIIff", n, key0, key1, off_lo, off_hi, lo, span)
            out = self._dispatch_4x("philox_uniform_f32", _GLSL_PHILOX_UNIFORM_F32, shape, _np.float32, pc)
            return out if dt == _np.float32 else out.astype(dt)
        arr = self._cpu_fallback.uniform(low, high, size=shape if shape else None)
        return ndarray._from_numpy(_np.asarray(arr, dtype=dt))

    def standard_normal(self, size: Any = None, dtype: Any = _np.float32) -> ndarray:
        """Draw samples from a standard Normal distribution ``N(0, 1)`` on Vulkan GPU."""
        return self.normal(0.0, 1.0, size=size, dtype=dtype)

    def normal(
        self, loc: float = 0.0, scale: float = 1.0, size: Any = None, dtype: Any = _np.float32
    ) -> ndarray:
        """Draw samples from a Normal distribution ``N(loc, scale^2)`` directly on Vulkan GPU."""
        shape = _normalize_size(size)
        dt = _np.dtype(dtype)
        n = math.prod(shape) if shape else 1
        if is_vulkan_available() and dt in (_np.float32, _np.float16, _np.float64):
            key0, key1, off_lo, off_hi = self._next_stream()
            pc = struct.pack("<IIIIIff", n, key0, key1, off_lo, off_hi, float(loc), float(scale))
            out = self._dispatch_4x("philox_normal_f32", _GLSL_PHILOX_NORMAL_F32, shape, _np.float32, pc)
            return out if dt == _np.float32 else out.astype(dt)
        arr = self._cpu_fallback.normal(loc, scale, size=shape if shape else None)
        return ndarray._from_numpy(_np.asarray(arr, dtype=dt))

    def integers(
        self,
        low: int,
        high: Optional[int] = None,
        size: Any = None,
        dtype: Any = _np.int32,
        endpoint: bool = False,
    ) -> ndarray:
        """Return random integers from ``low`` (inclusive) to ``high`` (exclusive) on GPU."""
        if high is None:
            lo, hi = 0, int(low)
        else:
            lo, hi = int(low), int(high)
        if endpoint:
            hi += 1
        if hi <= lo:
            raise ValueError(f"low ({lo}) >= high ({hi})")
        span = hi - lo
        shape = _normalize_size(size)
        dt = _np.dtype(dtype)
        n = math.prod(shape) if shape else 1
        if (
            is_vulkan_available()
            and dt in (_np.int32, _np.int64, _np.uint8, _np.int16, _np.int8)
            and -2147483648 <= lo <= 2147483647
            and 1 <= span <= 0xFFFFFFFF
        ):
            key0, key1, off_lo, off_hi = self._next_stream()
            pc = struct.pack("<IIIIIiI", n, key0, key1, off_lo, off_hi, lo, span)
            out = self._dispatch_4x("philox_randint_i32", _GLSL_PHILOX_RANDINT_I32, shape, _np.int32, pc)
            return out if dt == _np.int32 else out.astype(dt)
        arr = self._cpu_fallback.integers(lo, hi, size=shape if shape else None, dtype=dt)
        return ndarray._from_numpy(_np.asarray(arr, dtype=dt))

    def randint(
        self, low: int, high: Optional[int] = None, size: Any = None, dtype: Any = _np.int32
    ) -> ndarray:
        """Alias for ``integers(low, high, size, dtype)`` matching ``numpy.random.randint``."""
        return self.integers(low, high=high, size=size, dtype=dtype)

    def bernoulli(self, p: float = 0.5, size: Any = None, dtype: Any = _np.float32) -> ndarray:
        """Draw ``{0.0, 1.0}`` Bernoulli samples with probability ``p`` directly on Vulkan GPU."""
        shape = _normalize_size(size)
        dt = _np.dtype(dtype)
        n = math.prod(shape) if shape else 1
        if is_vulkan_available():
            key0, key1, off_lo, off_hi = self._next_stream()
            pc = struct.pack("<IIIIIf", n, key0, key1, off_lo, off_hi, float(p))
            out = self._dispatch_4x("philox_bernoulli_f32", _GLSL_PHILOX_BERNOULLI_F32, shape, _np.float32, pc)
            return out if dt == _np.float32 else out.astype(dt)
        arr = (self._cpu_fallback.random(size=shape if shape else None) < float(p)).astype(dt)
        return ndarray._from_numpy(arr)

    def exponential(self, scale: float = 1.0, size: Any = None, dtype: Any = _np.float32) -> ndarray:
        """Draw samples from an exponential distribution directly on Vulkan GPU."""
        shape = _normalize_size(size)
        dt = _np.dtype(dtype)
        n = math.prod(shape) if shape else 1
        if is_vulkan_available() and dt in (_np.float32, _np.float16, _np.float64):
            key0, key1, off_lo, off_hi = self._next_stream()
            pc = struct.pack("<IIIIIf", n, key0, key1, off_lo, off_hi, float(scale))
            out = self._dispatch_4x("philox_exp_f32", _GLSL_PHILOX_EXPONENTIAL_F32, shape, _np.float32, pc)
            return out if dt == _np.float32 else out.astype(dt)
        arr = self._cpu_fallback.exponential(scale=scale, size=shape if shape else None)
        return ndarray._from_numpy(_np.asarray(arr, dtype=dt))

    def permutation(self, x: Union[int, ndarray, _np.ndarray]) -> ndarray:
        """Randomly permute an integer range ``0..x-1`` or the first axis of an array on GPU."""
        from .ops import argsort, take

        if isinstance(x, (int, _np.integer)):
            n = int(x)
            keys = self.random((n,), dtype=_np.float32)
            return argsort(keys).astype(_np.int32)
        arr = x if isinstance(x, ndarray) else ndarray._from_numpy(_np.asarray(x))
        idx = self.permutation(arr.shape[0])
        return take(arr, idx, axis=0)

    def choice(
        self,
        a: Union[int, ndarray, _np.ndarray],
        size: Any = None,
        replace: bool = True,
    ) -> ndarray:
        """Generate a random sample from ``0..a-1`` or a 1-D array on Vulkan GPU."""
        from .ops import take

        if isinstance(a, (int, _np.integer)):
            n = int(a)
            if replace:
                return self.integers(0, n, size=size, dtype=_np.int32)
            shape = _normalize_size(size)
            k = math.prod(shape) if shape else 1
            if k > n:
                raise ValueError("Cannot take a larger sample than population when replace=False")
            perm = self.permutation(n)
            out = perm[:k]
            return out.reshape(shape)
        arr = a if isinstance(a, ndarray) else ndarray._from_numpy(_np.asarray(a))
        idx = self.choice(arr.shape[0], size=size, replace=replace)
        return take(arr, idx, axis=0)


# Default module-level Philox GPU generator
_DEFAULT_GEN = Generator(seed=None)


def seed(s: Optional[int] = None) -> None:
    """Seed the module-level Philox-4x32-10 GPU generator (and NumPy for compatibility)."""
    global _DEFAULT_GEN
    _DEFAULT_GEN = Generator(seed=s)
    if s is not None:
        _np.random.seed(int(s) & 0xFFFFFFFF)


def default_rng(s: Any = None) -> Generator:
    """Create a new Philox-4x32-10 Vulkan GPU ``Generator``."""
    return Generator(seed=s)


def rand(*d: int, dtype: Any = _np.float32) -> ndarray:
    """Random values in ``[0, 1)`` of shape ``d`` directly on Vulkan GPU."""
    return _DEFAULT_GEN.uniform(0.0, 1.0, size=d if d else None, dtype=dtype)


def randn(*d: int, dtype: Any = _np.float32) -> ndarray:
    """Standard normal ``N(0, 1)`` values of shape ``d`` directly on Vulkan GPU."""
    return _DEFAULT_GEN.normal(0.0, 1.0, size=d if d else None, dtype=dtype)


def random(size: Any = None, dtype: Any = _np.float32) -> ndarray:
    """Return random floats in ``[0.0, 1.0)`` directly on Vulkan GPU."""
    return _DEFAULT_GEN.random(size=size, dtype=dtype)


def uniform(low: float = 0.0, high: float = 1.0, size: Any = None, dtype: Any = _np.float32) -> ndarray:
    """Draw uniform ``[low, high)`` samples directly on Vulkan GPU."""
    return _DEFAULT_GEN.uniform(low=low, high=high, size=size, dtype=dtype)


def normal(loc: float = 0.0, scale: float = 1.0, size: Any = None, dtype: Any = _np.float32) -> ndarray:
    """Draw Normal ``N(loc, scale^2)`` samples directly on Vulkan GPU."""
    return _DEFAULT_GEN.normal(loc=loc, scale=scale, size=size, dtype=dtype)


def standard_normal(size: Any = None, dtype: Any = _np.float32) -> ndarray:
    """Draw standard Normal ``N(0, 1)`` samples directly on Vulkan GPU."""
    return _DEFAULT_GEN.standard_normal(size=size, dtype=dtype)


def randint(low: int, high: Optional[int] = None, size: Any = None, dtype: Any = _np.int32) -> ndarray:
    """Return random integers in ``[low, high)`` directly on Vulkan GPU."""
    return _DEFAULT_GEN.randint(low, high=high, size=size, dtype=dtype)


def integers(
    low: int, high: Optional[int] = None, size: Any = None, dtype: Any = _np.int32, endpoint: bool = False
) -> ndarray:
    """Return random integers directly on Vulkan GPU."""
    return _DEFAULT_GEN.integers(low, high=high, size=size, dtype=dtype, endpoint=endpoint)


def bernoulli(p: float = 0.5, size: Any = None, dtype: Any = _np.float32) -> ndarray:
    """Draw ``{0.0, 1.0}`` Bernoulli samples directly on Vulkan GPU."""
    return _DEFAULT_GEN.bernoulli(p=p, size=size, dtype=dtype)


def exponential(scale: float = 1.0, size: Any = None, dtype: Any = _np.float32) -> ndarray:
    """Draw exponential samples directly on Vulkan GPU."""
    return _DEFAULT_GEN.exponential(scale=scale, size=size, dtype=dtype)


def permutation(x: Union[int, ndarray, _np.ndarray]) -> ndarray:
    """Randomly permute ``0..x-1`` or an array along axis 0 on Vulkan GPU."""
    return _DEFAULT_GEN.permutation(x)


def choice(a: Union[int, ndarray, _np.ndarray], size: Any = None, replace: bool = True) -> ndarray:
    """Randomly sample elements from ``0..a-1`` or a 1-D array on Vulkan GPU."""
    return _DEFAULT_GEN.choice(a, size=size, replace=replace)


__all__ = [
    "Generator",
    "bernoulli",
    "choice",
    "default_rng",
    "exponential",
    "integers",
    "normal",
    "permutation",
    "rand",
    "randint",
    "randn",
    "random",
    "seed",
    "standard_normal",
    "uniform",
]

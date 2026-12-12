"""Full reductions on the direct SPIR-V path.

`ggml_sum` reduces in a single workgroup, which measures ~0.5 GB/s regardless of
size. This is the two-pass alternative: one workgroup per 2048 elements writes a
partial sum, then the partials are reduced until one value remains.

Only the whole-array float32 case is handled; axis reductions stay on the
existing path.
"""
from __future__ import annotations

import struct
import time

import numpy as _np

from .ndarray import ndarray

_ITEMS = 8
_THREADS = 256

_PARTIAL_SRC = r"""
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer A { float a[]; };
layout(set = 0, binding = 1) writeonly buffer P { float p[]; };
layout(push_constant) uniform PC { uint n; uint items; } pc;
shared float sh[256];
void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint base = gid * pc.items;
    float acc = 0.0;
    for (uint k = 0u; k < pc.items; ++k) {
        uint i = base + k;
        if (i < pc.n) acc += a[i];
    }
    sh[gl_LocalInvocationID.x] = acc;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (gl_LocalInvocationID.x < s) {
            sh[gl_LocalInvocationID.x] += sh[gl_LocalInvocationID.x + s];
        }
        barrier();
    }
    if (gl_LocalInvocationID.x == 0u) p[gl_WorkGroupID.x] = sh[0];
}
"""

_FINAL_SRC = r"""
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer P { float p[]; };
layout(set = 0, binding = 1) writeonly buffer O { float o[]; };
layout(push_constant) uniform PC { uint count; } pc;
shared float sh[256];
void main() {
    uint i = gl_LocalInvocationID.x;
    float acc = 0.0;
    for (uint k = i; k < pc.count; k += 256u) acc += p[k];
    sh[i] = acc;
    barrier();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (i < s) sh[i] += sh[i + s];
        barrier();
    }
    if (i == 0u) o[0] = sh[0];
}
"""

_SPV = {}


def _spirv(name: str, src: str) -> bytes:
    if name not in _SPV:
        from .kernel import _compile_glsl_to_spirv
        _SPV[name] = _compile_glsl_to_spirv(src)
    return _SPV[name]


def _partials(a: ndarray, items: int) -> ndarray:
    from ._backend import dispatch_spv_gpu

    n = int(a.size)
    groups = (n + _THREADS * items - 1) // (_THREADS * items)
    out = ndarray._empty_uninit((groups,), _np.float32)
    dispatch_spv_gpu(
        _spirv("reduce_partial", _PARTIAL_SRC),
        [a, out],
        struct.pack("<II", n, items),
        (groups, 1, 1),
        offsets=[a._offset, out._offset],
    )
    return out


def _finish(buf: ndarray) -> ndarray:
    from ._backend import dispatch_spv_gpu

    out = ndarray._empty_uninit((1,), _np.float32)
    dispatch_spv_gpu(
        _spirv("reduce_final", _FINAL_SRC),
        [buf, out],
        struct.pack("<I", int(buf.size)),
        (1, 1, 1),
        offsets=[buf._offset, out._offset],
    )
    return out


def sum_all(a: ndarray) -> ndarray:
    """Whole-array sum of a contiguous float32 array, two passes (or more)."""
    from .advisor import note_op

    t0 = time.perf_counter()
    buf = a if a._offset == 0 else a.contiguous()
    while int(buf.size) > _THREADS:
        buf = _partials(buf, _ITEMS)
    out = _finish(buf)
    note_op("sum", int(a.size), time.perf_counter() - t0)
    return out

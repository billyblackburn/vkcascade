"""Elementwise kernels on the batched direct SPIR-V path.

The ggml path submits and waits for every operation, which costs ~114 us of CPU
time per call regardless of size. These kernels go through the dispatcher that
`vnp.batch()` records into, so a run of elementwise ops costs one submit
instead of one each.

Only the simple case is handled here -- same-shape, contiguous, offset-0
float32 -- and everything else stays on ggml, which can broadcast.
"""
from __future__ import annotations

import struct
import time

import numpy as _np

from .ndarray import ndarray

ADD, SUB, MUL, DIV = 0, 1, 2, 3
EQ, NE, LT, GT, LE, GE = 4, 5, 6, 7, 8, 9

_SRC = r"""
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer A { float a[]; };
layout(set = 0, binding = 1) readonly buffer B { float b[]; };
layout(set = 0, binding = 2) writeonly buffer O { float o[]; };
layout(push_constant) uniform PC { uint n; uint op; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.n) {
        float x = a[i];
        float y = b[i];
        if (pc.op == 0u) o[i] = x + y;
        else if (pc.op == 1u) o[i] = x - y;
        else if (pc.op == 2u) o[i] = x * y;
        else if (pc.op == 3u) o[i] = x / y;
        else if (pc.op == 4u) o[i] = (x == y) ? 1.0 : 0.0;
        else if (pc.op == 5u) o[i] = (x != y) ? 1.0 : 0.0;
        else if (pc.op == 6u) o[i] = (x <  y) ? 1.0 : 0.0;
        else if (pc.op == 7u) o[i] = (x >  y) ? 1.0 : 0.0;
        else if (pc.op == 8u) o[i] = (x <= y) ? 1.0 : 0.0;
        else o[i] = (x >= y) ? 1.0 : 0.0;
    }
}
"""

_SPV = None


def _spirv() -> bytes:
    global _SPV
    if _SPV is None:
        from .kernel import _compile_glsl_to_spirv
        _SPV = _compile_glsl_to_spirv(_SRC)
    return _SPV


def capable(a, b) -> bool:
    """Whether the direct kernel can handle this pair at all."""
    if not (isinstance(a, ndarray) and isinstance(b, ndarray)):
        return False
    if a.dtype != _np.dtype(_np.float32) or b.dtype != _np.dtype(_np.float32):
        return False
    if a.shape != b.shape:
        return False
    if getattr(a, "_transposed_last2", False) or getattr(b, "_transposed_last2", False):
        return False
    return a.size > 0


def binary(op: int, a: ndarray, b: ndarray) -> ndarray:
    """out = a <op> b on the batched direct path."""
    from ._backend import dispatch_spv_gpu

    from .advisor import note_op

    n = int(a.size)
    out = ndarray._empty_uninit(a.shape, a.dtype)
    t0 = time.perf_counter()
    dispatch_spv_gpu(
        _spirv(),
        [a, b, out],
        struct.pack("<II", n, int(op)),
        ((n + 255) // 256, 1, 1),
        offsets=[a._offset, b._offset, out._offset],
    )
    names = ("add", "sub", "mul", "div", "eq", "ne", "lt", "gt", "le", "ge")
    note_op(names[int(op)], n, time.perf_counter() - t0)
    return out

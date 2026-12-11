"""NumPy-compatible spellings that are missing from the main namespace.

``vknumbers`` is a NumPy drop-in, but a drop-in is judged by the names people
actually type. These are the ones that were absent even though every primitive
they need already existed, so each function here is a thin composition of an
existing kernel rather than a new one.

Nothing in this module changes semantics: where NumPy has a corner case that
cannot be reproduced with the available primitives (``copysign`` on signed
zeros, ``hypot`` on values near overflow), the function is left out rather than
shipped subtly wrong.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as _np

from .creation import arange, asarray, linspace
from .ops import (
    abs as _abs,
    broadcast_to as _broadcast_to,
    concatenate as _concatenate,
    max as _max,
    mean as _mean,
    min as _min,
    moveaxis as _moveaxis,
    power as _power,
    round as _round,
    sort as _sort,
    stack as _stack,
    sum as _sum,
    take as _take,
    trunc as _trunc,
)

__all__ = [
    "amax",
    "block",
    "broadcast_arrays",
    "cross",
    "diagonal",
    "kron",
    "meshgrid",
    "trace",
    "amin",
    "around",
    "atleast_1d",
    "atleast_2d",
    "atleast_3d",
    "average",
    "degrees",
    "deg2rad",
    "fabs",
    "fix",
    "logspace",
    "ptp",
    "median",
    "percentile",
    "quantile",
    "rad2deg",
    "radians",
]

_DEG_PER_RAD = 180.0 / _np.pi
_RAD_PER_DEG = _np.pi / 180.0


def amax(a: Any, axis: Any = None, keepdims: bool = False):
    """Alias of :func:`vknumbers.max`, as in NumPy."""
    return _max(a, axis=axis, keepdims=keepdims)


def amin(a: Any, axis: Any = None, keepdims: bool = False):
    """Alias of :func:`vknumbers.min`, as in NumPy."""
    return _min(a, axis=axis, keepdims=keepdims)


def ptp(a: Any, axis: Any = None, keepdims: bool = False):
    """Range of values (``max - min``), as in NumPy."""
    return _max(a, axis=axis, keepdims=keepdims) - _min(a, axis=axis, keepdims=keepdims)


def fabs(x: Any):
    """Absolute value for floats; alias of :func:`vknumbers.abs`."""
    return _abs(x)


def around(a: Any, decimals: int = 0):
    """Round to the given number of decimals; alias of :func:`vknumbers.round`."""
    return _round(a, decimals)


def fix(x: Any):
    """Round toward zero; alias of :func:`vknumbers.trunc`."""
    return _trunc(x)


def deg2rad(x: Any):
    """Degrees to radians."""
    return asarray(x) * _RAD_PER_DEG


def radians(x: Any):
    """Degrees to radians; alias of :func:`deg2rad`."""
    return deg2rad(x)


def rad2deg(x: Any):
    """Radians to degrees."""
    return asarray(x) * _DEG_PER_RAD


def degrees(x: Any):
    """Radians to degrees; alias of :func:`rad2deg`."""
    return rad2deg(x)


def logspace(start: Any, stop: Any, num: int = 50, base: float = 10.0):
    """Numbers spaced evenly on a log scale.

    ``base ** linspace(start, stop, num)``, matching NumPy's defaults.
    """
    return _power(base, linspace(start, stop, num))


def average(a: Any, axis: Any = None, weights: Optional[Any] = None):
    """Weighted average; falls back to the plain mean when ``weights`` is None."""
    if weights is None:
        return _mean(a, axis=axis)
    values = asarray(a)
    w = asarray(weights)
    return _sum(values * w, axis=axis) / _sum(w, axis=axis)


def _atleast(arys: Sequence[Any], shape_of):
    out = []
    for a in arys:
        a = asarray(a)
        target = shape_of(a)
        out.append(a if tuple(a.shape) == target else a.reshape(target))
    return out[0] if len(out) == 1 else out


def atleast_1d(*arys: Any):
    """View inputs as arrays with at least one dimension.

    ``vknumbers`` has no zero-dimensional arrays — a scalar becomes a
    one-element array — so every input already has at least one dimension and
    this is a pass-through.
    """
    return _atleast(arys, lambda a: tuple(a.shape))


def atleast_2d(*arys: Any):
    """View inputs as arrays with at least two dimensions."""
    def shape_of(a):
        n = int(_np.prod(a.shape)) or 1
        return (1, n) if len(a.shape) < 2 else tuple(a.shape)

    return _atleast(arys, shape_of)


def atleast_3d(*arys: Any):
    """View inputs as arrays with at least three dimensions."""
    def shape_of(a):
        shape = tuple(int(d) for d in a.shape)
        if len(shape) == 3:
            return shape
        if len(shape) == 2:
            return shape + (1,)
        if len(shape) == 1:
            return (1, shape[0], 1)
        return (1, 1, 1)

    return _atleast(arys, shape_of)


def diagonal(a: Any, offset: int = 0):
    """Extract a diagonal from a 2-D array.

    The general NumPy signature takes ``axis1``/``axis2`` and supports any
    dimensionality; this covers the 2-D case, which is the one that shows up in
    ordinary code.
    """
    a = asarray(a)
    if a.ndim != 2:
        raise NotImplementedError("diagonal() currently supports 2-D arrays")
    rows, cols = int(a.shape[0]), int(a.shape[1])
    if offset >= 0:
        start = offset
        length = min(rows, cols - offset)
    else:
        start = -offset * cols
        length = min(rows + offset, cols)
    if length <= 0:
        raise ValueError("offset out of range")
    indices = arange(start, start + length * (cols + 1), cols + 1, dtype="int32")
    return _take(a.reshape(-1), indices)


def trace(a: Any, offset: int = 0):
    """Sum along the diagonal of a 2-D array."""
    return _sum(diagonal(a, offset))


def broadcast_arrays(*args: Any):
    """Broadcast any number of arrays against each other."""
    arrays = [asarray(a) for a in args]
    shape = _np.broadcast_shapes(*[tuple(a.shape) for a in arrays])
    return [_broadcast_to(a, shape) for a in arrays]


def meshgrid(*xi: Any, indexing: str = "xy", sparse: bool = False):
    """Coordinate matrices from coordinate vectors."""
    if sparse:
        raise NotImplementedError("meshgrid(sparse=True) is not implemented")
    if indexing not in ("xy", "ij"):
        raise ValueError("indexing must be 'xy' or 'ij'")
    n = len(xi)
    if n == 0:
        return []
    arrays = [asarray(x).reshape(-1) for x in xi]
    dims = [int(a.shape[0]) for a in arrays]
    if indexing == "xy" and n > 1:
        dims[0], dims[1] = dims[1], dims[0]
    shape = tuple(dims)
    out = []
    for i, a in enumerate(arrays):
        axis = 1 - i if (indexing == "xy" and n > 1 and i < 2) else i
        target = [1] * n
        target[axis] = int(a.shape[0])
        out.append(_broadcast_to(a.reshape(tuple(target)), shape))
    return out


def cross(a: Any, b: Any):
    """Cross product of two 3-vectors (or stacks of them along the last axis)."""
    a, b = asarray(a), asarray(b)
    if int(a.shape[-1]) != 3 or int(b.shape[-1]) != 3:
        raise ValueError("cross() requires vectors of length 3")
    vector = a.ndim == 1
    if vector:
        a = a.reshape(1, 3)
        b = b.reshape(1, 3)
    av = _moveaxis(a, -1, 0)
    bv = _moveaxis(b, -1, 0)
    result = _stack([
        av[1] * bv[2] - av[2] * bv[1],
        av[2] * bv[0] - av[0] * bv[2],
        av[0] * bv[1] - av[1] * bv[0],
    ], axis=0)
    result = _moveaxis(result, 0, -1)
    return result.reshape(3) if vector else result


def kron(a: Any, b: Any):
    """Kronecker product of two arrays."""
    a, b = asarray(a), asarray(b)
    ndim = max(a.ndim, b.ndim)
    sa = (1,) * (ndim - a.ndim) + tuple(int(d) for d in a.shape)
    sb = (1,) * (ndim - b.ndim) + tuple(int(d) for d in b.shape)
    interleaved_a, interleaved_b, out_shape = [], [], []
    for da, db in zip(sa, sb):
        interleaved_a += [da, 1]
        interleaved_b += [1, db]
        out_shape.append(da * db)
    product = a.reshape(tuple(interleaved_a)) * b.reshape(tuple(interleaved_b))
    return product.reshape(tuple(out_shape))


def _nesting_depth(x: Any) -> int:
    if isinstance(x, (list, tuple)):
        return 1 + max((_nesting_depth(y) for y in x), default=0)
    return 0


def _assemble(x: Any, depth: int):
    if not isinstance(x, (list, tuple)):
        a = asarray(x)
        while a.ndim < depth:
            a = a.reshape((1,) + tuple(a.shape))
        return a
    parts = [_assemble(y, depth - 1) for y in x]
    return _concatenate(parts, axis=-depth)


def block(arrays: Any):
    """Assemble a block matrix from nested lists of arrays.

    Nesting depth picks the concatenation axis, as in NumPy: the innermost
    lists join along the last axis, the next level along the second-to-last,
    and so on. Arrays shallower than the nesting are promoted with leading
    axes of length 1.
    """
    return _assemble(arrays, _nesting_depth(arrays))


def _at(sorted_arr: Any, index: int, axis: Any):
    if axis is None or getattr(sorted_arr, "ndim", 1) <= 1:
        return sorted_arr[index]
    if axis in (-1, 1):
        return sorted_arr[:, index]
    return sorted_arr[index, :]


def _sorted_along(a: Any, axis: Any):
    s = _sort(a, axis=-1 if axis is None else axis)
    n = int(s.size) if axis is None else int(s.shape[axis])
    return s, n


def median(a: Any, axis: Any = None):
    """Median along an axis, averaging the two middle values for even counts."""
    s, n = _sorted_along(a, axis)
    if n == 0:
        raise ValueError("median of an empty array")
    mid = n // 2
    if n % 2:
        return _at(s, mid, axis)
    return (_at(s, mid - 1, axis) + _at(s, mid, axis)) * 0.5


def percentile(a: Any, q: float, axis: Any = None):
    """The ``q``-th percentile with NumPy's default linear interpolation."""
    if q < 0.0 or q > 100.0:
        raise ValueError("percentile must be between 0 and 100")
    s, n = _sorted_along(a, axis)
    if n == 0:
        raise ValueError("percentile of an empty array")
    position = (n - 1) * (float(q) / 100.0)
    lower = int(_np.floor(position))
    upper = int(_np.ceil(position))
    fraction = position - lower
    lo = _at(s, lower, axis)
    if upper == lower:
        return lo
    hi = _at(s, upper, axis)
    return lo + (hi - lo) * fraction


def quantile(a: Any, q: float, axis: Any = None):
    """The ``q``-th quantile (``percentile`` with q in [0, 1])."""
    if q < 0.0 or q > 1.0:
        raise ValueError("quantile must be between 0 and 1")
    return percentile(a, float(q) * 100.0, axis=axis)

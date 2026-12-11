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

from .creation import asarray, linspace
from .ops import (
    abs as _abs,
    max as _max,
    mean as _mean,
    min as _min,
    power as _power,
    round as _round,
    sum as _sum,
    trunc as _trunc,
)

__all__ = [
    "amax",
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

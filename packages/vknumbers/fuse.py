"""vknumbers.fuse: Lazy elementwise & reduction kernel fusion compiler (GLSL 450 -> SPIR-V).

Records elementwise and reduction ops inside ``with vnp.fuse():`` or ``@vnp.fuse`` into a
lightweight expression DAG, then lowers the fused subgraph into a single Vulkan SPIR-V
compute shader with:

- Automatic common subexpression elimination (CSE)
- Structural pipeline caching (runtime sizes, strides, offsets & scalars via push constants)
- Zero-copy sliced views and broadcasting (scalar, flat, row, col, and up-to-4D general)
- Multi-output fusion for same-shape sinks
- Fused elementwise-prologue + shared-memory tree reductions (``sum``, ``mean``, ``max``, ``min``, ``prod``)
- Transparent auto-realization on ``ndarray._buf`` access and exact CPU fallback
"""

from __future__ import annotations

import ctypes
import functools
import math
import os
import struct
import threading
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as _np

from ._backend import (
    DeviceBuffer,
    VknDeviceCapabilitiesC,
    lib,
    register_device_reset_hook,
)
from .device import is_vulkan_available
from .kernel import _compile_glsl_to_spirv
from .ndarray import ndarray

_TLS = threading.local()

_MAX_PC_SLOTS = 32  # Vulkan guaranteed minimum maxPushConstantsSize = 128 bytes (32 x 4B)
_MIN_PC_SLOTS = 32
_MAX_PC_SLOTS_CAP = 256
_RESOLVED_MAX_PC_SLOTS: Optional[int] = None
_PC_RESET_HOOK_REGISTERED = False


_FUSE_FP_SPV_CACHE: Dict[Tuple[str, str], bytes] = {}


def _reset_max_pc_slots() -> None:
    global _RESOLVED_MAX_PC_SLOTS
    _RESOLVED_MAX_PC_SLOTS = None
    _FUSE_FP_SPV_CACHE.clear()


def max_push_constant_slots() -> int:
    """Return the active 4-byte push-constant slot budget for fused shaders."""
    override = (
        os.environ.get("VKCASCADE_MAX_PUSH_CONSTANT_BYTES")
        or os.environ.get("VKDATA_MAX_PUSH_CONSTANT_BYTES")
        or ""
    ).strip()
    if override:
        try:
            byte_limit = int(override)
        except ValueError as exc:
            raise ValueError(
                f"Invalid VKCASCADE_MAX_PUSH_CONSTANT_BYTES={override!r}; expected integer bytes"
            ) from exc
        return max(_MIN_PC_SLOTS, min(byte_limit // 4, _MAX_PC_SLOTS_CAP))

    global _RESOLVED_MAX_PC_SLOTS, _PC_RESET_HOOK_REGISTERED
    if _RESOLVED_MAX_PC_SLOTS is not None:
        return _RESOLVED_MAX_PC_SLOTS

    try:
        if not _PC_RESET_HOOK_REGISTERED:
            register_device_reset_hook(_reset_max_pc_slots)
            _PC_RESET_HOOK_REGISTERED = True

        caps = VknDeviceCapabilitiesC()
        rc = int(lib().vkn_device_capabilities(ctypes.byref(caps)))
        if rc == 0 and caps.max_push_constants_size >= 128:
            slots = max(
                _MIN_PC_SLOTS,
                min(int(caps.max_push_constants_size) // 4, _MAX_PC_SLOTS_CAP),
            )
            _RESOLVED_MAX_PC_SLOTS = slots
            return slots
    except Exception:
        pass
    return _MIN_PC_SLOTS
_REDUCE_WG = 256

_REDUCE_OPS = {"reduce_sum", "reduce_mean", "reduce_max", "reduce_min", "reduce_prod"}

_CMP_OPS = {"gt", "lt", "ge", "le", "eq", "ne"}
_LOGIC_OPS = {"logical_not", "logical_and", "logical_or", "logical_xor"}


class _LazyNode:
    """Lightweight IR node representing an unrealized elementwise or reduction op."""

    __slots__ = ("op", "args", "shape", "dtype", "attrs", "realized_buf")

    def __init__(
        self,
        op: str,
        args: Tuple[Any, ...],
        shape: Tuple[int, ...],
        dtype: _np.dtype,
        attrs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.op = op
        self.args = args
        self.shape = tuple(int(d) for d in shape)
        self.dtype = _np.dtype(dtype)
        self.attrs = attrs or {}
        self.realized_buf: Optional[DeviceBuffer] = None


def _stack() -> List["fuse"]:
    st = getattr(_TLS, "fuse_stack", None)
    if st is None:
        st = []
        _TLS.fuse_stack = st
    return st


def is_fusing() -> bool:
    """Return True if currently inside an active ``with vnp.fuse():`` or ``@vnp.fuse`` block."""
    return len(_stack()) > 0


def _active_ctx() -> Optional["fuse"]:
    st = _stack()
    return st[-1] if st else None


def _is_scalar(x: Any) -> bool:
    return isinstance(x, (int, float, bool, _np.number, _np.bool_))


def _broadcast_shapes(*shapes: Tuple[int, ...]) -> Tuple[int, ...]:
    ndim = max((len(s) for s in shapes), default=0)
    out: List[int] = []
    for i in range(1, ndim + 1):
        dim = 1
        for s in shapes:
            d = s[-i] if i <= len(s) else 1
            if d != 1:
                if dim == 1:
                    dim = d
                elif dim != d:
                    raise ValueError(f"Cannot broadcast shapes {shapes}")
        out.append(dim)
    return tuple(reversed(out))


def _can_fuse_inputs(args: Sequence[Any]) -> bool:
    """Check if all array inputs are float32 (or bool_) and non-transposed."""
    for a in args:
        if isinstance(a, ndarray):
            if a._transposed_last2:
                return False
            if a._dtype not in (_np.dtype(_np.float32), _np.dtype(_np.bool_)):
                return False
        elif not _is_scalar(a):
            return False
    return True


def _make_lazy(
    op: str,
    args: Tuple[Any, ...],
    shape: Tuple[int, ...],
    dtype: _np.dtype,
    attrs: Optional[Dict[str, Any]] = None,
) -> ndarray:
    node = _LazyNode(op, args, shape, dtype, attrs)
    arr = ndarray._from_lazy(node)
    ctx = _active_ctx()
    if ctx is not None:
        ctx._register(arr)
    return arr


def record_elementwise(
    op: str,
    args: Tuple[Any, ...],
    out_dtype: Optional[_np.dtype] = None,
) -> Optional[ndarray]:
    """Record an elementwise op if fusing (or if any input is already lazy). Returns None to fall back to eager."""
    has_lazy = any(isinstance(a, ndarray) and a._lazy is not None for a in args)
    if not is_fusing() and not has_lazy:
        return None
    if not _can_fuse_inputs(args):
        return None

    shapes = [a._shape for a in args if isinstance(a, ndarray)]
    if not shapes:
        return None
    out_shape = _broadcast_shapes(*shapes)
    if out_dtype is None:
        if op in _CMP_OPS or op in _LOGIC_OPS:
            out_dtype = _np.dtype(_np.bool_)
        else:
            out_dtype = _np.dtype(_np.float32)
    return _make_lazy(op, args, out_shape, out_dtype)


def record_reduction(
    op: str,
    a: Any,
    axis: Any = None,
    keepdims: bool = False,
) -> Optional[ndarray]:
    """Record a reduction op (sum/mean/max/min/prod) for fused shared-memory lowering."""
    has_lazy = isinstance(a, ndarray) and a._lazy is not None
    if not is_fusing() and not has_lazy:
        return None
    if not isinstance(a, ndarray) or not _can_fuse_inputs((a,)):
        return None
    if a.size == 0:
        return None

    ndim = a.ndim
    norm_axis: Optional[int]
    if axis is None:
        norm_axis = None
        out_shape = tuple(1 for _ in range(ndim)) if keepdims else ()
    elif isinstance(axis, int):
        ax = axis if axis >= 0 else ndim + axis
        if ax < 0 or ax >= ndim:
            return None
        # Only fuse axis == None or last-axis (contiguous inner dim) on GPU
        if ax != ndim - 1:
            return None
        norm_axis = ax
        if keepdims:
            out_shape = a._shape[:ax] + (1,) + a._shape[ax + 1:]
        else:
            out_shape = a._shape[:ax] + a._shape[ax + 1:]
    else:
        return None

    return _make_lazy(
        op,
        (a,),
        out_shape,
        _np.dtype(_np.float32),
        attrs={"axis": norm_axis, "keepdims": bool(keepdims)},
    )


# ----------------------------------------------------------------------
# CPU Reference Evaluator (exact fallback when Vulkan unavailable or bool)
# ----------------------------------------------------------------------

def _eval_cpu(node: _LazyNode, memo: Dict[int, _np.ndarray]) -> _np.ndarray:
    nid = id(node)
    if nid in memo:
        return memo[nid]

    def _val(x: Any) -> Any:
        if isinstance(x, ndarray):
            if x._lazy is not None:
                return _eval_cpu(x._lazy, memo)
            return x.to_numpy()
        return x

    vals = [_val(a) for a in node.args]
    op = node.op

    if op == "add": res = _np.add(vals[0], vals[1])
    elif op == "sub": res = _np.subtract(vals[0], vals[1])
    elif op == "mul": res = _np.multiply(vals[0], vals[1])
    elif op == "div": res = _np.divide(vals[0], vals[1])
    elif op == "pow": res = _np.power(vals[0], vals[1])
    elif op == "atan2": res = _np.arctan2(vals[0], vals[1])
    elif op == "fmod": res = _np.fmod(vals[0], vals[1])
    elif op == "remainder": res = _np.remainder(vals[0], vals[1])
    elif op == "floor_divide": res = _np.floor_divide(vals[0], vals[1])
    elif op == "logaddexp": res = _np.logaddexp(vals[0], vals[1])
    elif op == "maximum": res = _np.maximum(vals[0], vals[1])
    elif op == "minimum": res = _np.minimum(vals[0], vals[1])
    elif op == "neg": res = _np.negative(vals[0])
    elif op == "abs": res = _np.abs(vals[0])
    elif op == "square": res = _np.square(vals[0])
    elif op == "sqrt": res = _np.sqrt(vals[0])
    elif op == "exp": res = _np.exp(vals[0])
    elif op == "exp2": res = _np.exp2(vals[0])
    elif op == "log": res = _np.log(vals[0])
    elif op == "log2": res = _np.log2(vals[0])
    elif op == "log10": res = _np.log10(vals[0])
    elif op == "sin": res = _np.sin(vals[0])
    elif op == "cos": res = _np.cos(vals[0])
    elif op == "tan": res = _np.tan(vals[0])
    elif op == "tanh": res = _np.tanh(vals[0])
    elif op == "sinh": res = _np.sinh(vals[0])
    elif op == "cosh": res = _np.cosh(vals[0])
    elif op == "arcsin": res = _np.arcsin(vals[0])
    elif op == "arccos": res = _np.arccos(vals[0])
    elif op == "arctan": res = _np.arctan(vals[0])
    elif op == "arcsinh": res = _np.arcsinh(vals[0])
    elif op == "arccosh": res = _np.arccosh(vals[0])
    elif op == "arctanh": res = _np.arctanh(vals[0])
    elif op == "relu": res = _np.maximum(vals[0], _np.float32(0.0))
    elif op == "sigmoid": res = _np.float32(1.0) / (_np.float32(1.0) + _np.exp(-vals[0]))
    elif op == "silu": res = vals[0] / (_np.float32(1.0) + _np.exp(-vals[0]))
    elif op == "gelu":
        x = vals[0]
        res = _np.float32(0.5) * x * (_np.float32(1.0) + _np.tanh(_np.float32(0.7978845608) * (x + _np.float32(0.044715) * x * x * x)))
    elif op == "floor": res = _np.floor(vals[0])
    elif op == "ceil": res = _np.ceil(vals[0])
    elif op == "round": res = _np.round(vals[0])
    elif op == "trunc": res = _np.trunc(vals[0])
    elif op == "sign": res = _np.sign(vals[0])
    elif op == "expm1": res = _np.expm1(vals[0])
    elif op == "log1p": res = _np.log1p(vals[0])
    elif op == "reciprocal": res = _np.reciprocal(vals[0])
    elif op == "cbrt": res = _np.cbrt(vals[0])
    elif op == "clip": res = _np.clip(vals[0], vals[1], vals[2])
    elif op == "gt": res = _np.greater(vals[0], vals[1])
    elif op == "lt": res = _np.less(vals[0], vals[1])
    elif op == "ge": res = _np.greater_equal(vals[0], vals[1])
    elif op == "le": res = _np.less_equal(vals[0], vals[1])
    elif op == "eq": res = _np.equal(vals[0], vals[1])
    elif op == "ne": res = _np.not_equal(vals[0], vals[1])
    elif op == "logical_not": res = _np.logical_not(vals[0])
    elif op == "logical_and": res = _np.logical_and(vals[0], vals[1])
    elif op == "logical_or": res = _np.logical_or(vals[0], vals[1])
    elif op == "logical_xor": res = _np.logical_xor(vals[0], vals[1])
    elif op == "where": res = _np.where(vals[0], vals[1], vals[2])
    elif op == "reduce_sum":
        res = _np.sum(vals[0], axis=node.attrs["axis"], keepdims=node.attrs["keepdims"])
    elif op == "reduce_mean":
        res = _np.mean(vals[0], axis=node.attrs["axis"], keepdims=node.attrs["keepdims"])
    elif op == "reduce_max":
        res = _np.max(vals[0], axis=node.attrs["axis"], keepdims=node.attrs["keepdims"])
    elif op == "reduce_min":
        res = _np.min(vals[0], axis=node.attrs["axis"], keepdims=node.attrs["keepdims"])
    elif op == "reduce_prod":
        res = _np.prod(vals[0], axis=node.attrs["axis"], keepdims=node.attrs["keepdims"])
    else:
        raise ValueError(f"Unsupported fused op: {op}")

    arr_np = _np.ascontiguousarray(_np.asarray(res, dtype=node.dtype))
    memo[nid] = arr_np
    return arr_np


# ----------------------------------------------------------------------
# GLSL 450 -> SPIR-V Fused Shader Builder
# ----------------------------------------------------------------------

def _classify_broadcast(in_shape: Tuple[int, ...], out_shape: Tuple[int, ...]) -> Tuple[str, Tuple[int, ...]]:
    """Classify how ``in_shape`` broadcasts to ``out_shape``.

    Returns ``(mode, params)`` where ``mode`` is one of:
    - ``"scalar"``: 1 element (index 0)
    - ``"flat"``: identical shape (index ``idx``)
    - ``"row"``: broadcasts over outer dims, contiguous last dim ``C`` (index ``idx % C``)
    - ``"col"``: broadcasts over inner dim ``C``, contiguous outer ``R`` (index ``idx / C``)
    - ``"nd4"``: general up-to-4D strides
    """
    in_size = math.prod(in_shape) if in_shape else 1
    out_size = math.prod(out_shape) if out_shape else 1
    if in_size == 1:
        return "scalar", ()
    if in_shape == out_shape or (len(in_shape) == len(out_shape) and in_size == out_size):
        return "flat", ()

    ndim = len(out_shape)
    padded = (1,) * (ndim - len(in_shape)) + in_shape

    # Row broadcast: (1, ..., 1, C) -> (..., C)
    if ndim >= 2 and all(d == 1 for d in padded[:-1]) and padded[-1] == out_shape[-1]:
        return "row", (out_shape[-1],)

    # Col broadcast: (R, 1) -> (R, C) or (..., R, 1) where all leading match
    if ndim >= 2 and padded[:-1] == out_shape[:-1] and padded[-1] == 1:
        return "col", (out_shape[-1],)

    if ndim <= 4:
        # Compute element strides for padded input shape (0 where broadcast dim == 1)
        in_strides = [0] * ndim
        stride = 1
        for d in range(ndim - 1, -1, -1):
            if padded[d] > 1:
                in_strides[d] = stride
                stride *= padded[d]
            else:
                in_strides[d] = 0
        out_strides = [0] * ndim
        ost = 1
        for d in range(ndim - 1, -1, -1):
            out_strides[d] = ost
            ost *= out_shape[d]
        return "nd4", tuple(out_strides + list(out_shape) + in_strides)

    raise NotImplementedError(f"Broadcasting >4D shapes ({in_shape} -> {out_shape}) uses CPU fallback")


def _fmt_float(val: float) -> str:
    if math.isnan(val):
        return "(0.0 / 0.0)"
    if math.isinf(val):
        return "(1.0 / 0.0)" if val > 0 else "(-1.0 / 0.0)"
    s = f"{float(val):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


class _ShaderBuilder:
    """Lowers an elementwise or reduction subgraph into GLSL 450 + runtime push constants."""

    def __init__(
        self,
        out_shape: Tuple[int, ...],
        index_expr: str = "idx",
        *,
        max_pc_slots: Optional[int] = None,
        precise_floats: bool = False,
    ) -> None:
        self.out_shape = out_shape
        self.index_expr = index_expr
        self.max_pc_slots = int(max_pc_slots) if max_pc_slots is not None else max_push_constant_slots()
        self._float_kw = "precise float" if precise_floats else "float"
        self.inputs: List[ndarray] = []
        self._input_map: Dict[Tuple[int, int, Tuple[int, ...], str], int] = {}
        self.pc_fields: List[Tuple[str, str, Any]] = []  # (name, "int"|"float", runtime_val)
        self.lines: List[str] = []
        self._cse: Dict[int, str] = {}
        self._var_counter = 0
        self.nodes_fused = 0
        self._inline_scalars = False

    def _new_var(self) -> str:
        self._var_counter += 1
        return f"v{self._var_counter}"

    def add_pc(self, name: str, glsl_type: str, val: Any) -> str:
        if len(self.pc_fields) < self.max_pc_slots:
            self.pc_fields.append((name, glsl_type, val))
            return f"pc.{name}"
        if glsl_type == "int":
            return str(int(val))
        return _fmt_float(float(val))

    def bind_input(self, arr: ndarray) -> str:
        """Bind a materialized float32/bool_ GPU ndarray and emit an indexed load expression."""
        key = (id(arr._buf_storage), arr._offset, arr._shape, arr._dtype.str)
        bidx = self._input_map.get(key)
        if bidx is None:
            bidx = len(self.inputs)
            self._input_map[key] = bidx
            self.inputs.append(arr)

        mode, params = _classify_broadcast(arr._shape, self.out_shape)
        elem_off = arr._offset // arr._dtype.itemsize
        off_expr = ""
        if elem_off != 0:
            off_pc = self.add_pc(f"off{bidx}", "int", elem_off)
            off_expr = f"{off_pc} + "

        idx = self.index_expr
        if mode == "scalar":
            pos = f"{off_expr}0"
        elif mode == "flat":
            pos = f"{off_expr}{idx}"
        elif mode == "row":
            c_pc = self.add_pc(f"rc{bidx}_{self._var_counter}", "int", params[0])
            pos = f"{off_expr}({idx} % {c_pc})"
        elif mode == "col":
            c_pc = self.add_pc(f"cc{bidx}_{self._var_counter}", "int", params[0])
            pos = f"{off_expr}({idx} / {c_pc})"
        else:  # nd4
            ndim = len(self.out_shape)
            out_strides = params[:ndim]
            out_dims = params[ndim:2 * ndim]
            in_strides = params[2 * ndim:3 * ndim]
            terms: List[str] = []
            for d in range(ndim):
                if in_strides[d] == 0:
                    continue
                os_pc = self.add_pc(f"os{bidx}_{d}_{self._var_counter}", "int", out_strides[d])
                od_pc = self.add_pc(f"od{bidx}_{d}_{self._var_counter}", "int", out_dims[d])
                is_pc = self.add_pc(f"is{bidx}_{d}_{self._var_counter}", "int", in_strides[d])
                coord = f"(({idx} / {os_pc}) % {od_pc})"
                terms.append(f"{coord} * {is_pc}")
            pos = f"{off_expr}(" + (" + ".join(terms) if terms else "0") + ")"

        return f"in{bidx}[{pos}]"

    def emit_value(self, x: Any) -> str:
        if _is_scalar(x):
            if self._inline_scalars or len(self.pc_fields) >= self.max_pc_slots - 2:
                return _fmt_float(float(x))
            return self.add_pc(f"s{len(self.pc_fields)}", "float", float(x))

        assert isinstance(x, ndarray)
        if x._lazy is None:
            v = self._new_var()
            expr = self.bind_input(x)
            self.lines.append(f"    {self._float_kw} {v} = {expr};")
            return v

        node = x._lazy
        nid = id(node)
        if nid in self._cse:
            return self._cse[nid]

        if node.op in _REDUCE_OPS:
            # Realize nested reduction first and treat as materialized input
            realize(x)
            v = self._new_var()
            expr = self.bind_input(x)
            self.lines.append(f"    {self._float_kw} {v} = {expr};")
            return v

        self.nodes_fused += 1
        a_vars = [self.emit_value(arg) for arg in node.args]
        v = self._new_var()
        expr = self._op_expr(node.op, a_vars)
        self.lines.append(f"    {self._float_kw} {v} = {expr};")
        self._cse[nid] = v
        return v

    @staticmethod
    def _op_expr(op: str, a: List[str]) -> str:
        if op == "add": return f"({a[0]} + {a[1]})"
        if op == "sub": return f"({a[0]} - {a[1]})"
        if op == "mul": return f"({a[0]} * {a[1]})"
        if op == "div": return f"({a[0]} / {a[1]})"
        if op == "pow":
            return f"((({a[0]} < 0.0) && (fract({a[1]}) == 0.0)) ? (((mod(abs({a[1]}), 2.0) == 1.0) ? -1.0 : 1.0) * pow(abs({a[0]}), {a[1]})) : pow({a[0]}, {a[1]}))"
        if op == "atan2": return f"atan({a[0]}, {a[1]})"
        if op == "fmod": return f"({a[0]} - {a[1]} * trunc({a[0]} / {a[1]}))"
        if op == "remainder": return f"mod({a[0]}, {a[1]})"
        if op == "floor_divide": return f"floor({a[0]} / {a[1]})"
        if op == "logaddexp":
            return f"(max({a[0]}, {a[1]}) + log(1.0 + exp(-abs({a[0]} - {a[1]}))))"
        if op == "maximum": return f"max({a[0]}, {a[1]})"
        if op == "minimum": return f"min({a[0]}, {a[1]})"
        if op == "neg": return f"(-{a[0]})"
        if op == "abs": return f"abs({a[0]})"
        if op == "square": return f"({a[0]} * {a[0]})"
        if op == "sqrt": return f"sqrt({a[0]})"
        if op == "exp": return f"exp({a[0]})"
        if op == "exp2": return f"exp2({a[0]})"
        if op == "log": return f"log({a[0]})"
        if op == "log2": return f"log2({a[0]})"
        if op == "log10": return f"(log({a[0]}) * 0.4342944819032518)"
        if op == "sin": return f"sin({a[0]})"
        if op == "cos": return f"cos({a[0]})"
        if op == "tan": return f"tan({a[0]})"
        if op == "tanh": return f"tanh({a[0]})"
        if op == "sinh": return f"sinh({a[0]})"
        if op == "cosh": return f"cosh({a[0]})"
        if op == "arcsin": return f"asin({a[0]})"
        if op == "arccos": return f"acos({a[0]})"
        if op == "arctan": return f"atan({a[0]})"
        if op == "arcsinh": return f"asinh({a[0]})"
        if op == "arccosh": return f"acosh({a[0]})"
        if op == "arctanh": return f"atanh({a[0]})"
        if op == "relu": return f"max({a[0]}, 0.0)"
        if op == "sigmoid": return f"(1.0 / (1.0 + exp(-{a[0]})))"
        if op == "silu": return f"({a[0]} / (1.0 + exp(-{a[0]})))"
        if op == "gelu":
            return f"(0.5 * {a[0]} * (1.0 + tanh(0.7978845608 * ({a[0]} + 0.044715 * {a[0]} * {a[0]} * {a[0]}))))"
        if op == "floor": return f"floor({a[0]})"
        if op == "ceil": return f"ceil({a[0]})"
        if op == "round": return f"roundEven({a[0]})"
        if op == "trunc": return f"trunc({a[0]})"
        if op == "sign": return f"sign({a[0]})"
        if op == "expm1": return f"(exp({a[0]}) - 1.0)"
        if op == "log1p": return f"log(1.0 + {a[0]})"
        if op == "reciprocal": return f"(1.0 / {a[0]})"
        if op == "cbrt": return f"(sign({a[0]}) * pow(abs({a[0]}), 0.3333333432674408))"
        if op == "clip": return f"clamp({a[0]}, {a[1]}, {a[2]})"
        if op == "gt": return f"(({a[0]} > {a[1]}) ? 1.0 : 0.0)"
        if op == "lt": return f"(({a[0]} < {a[1]}) ? 1.0 : 0.0)"
        if op == "ge": return f"(({a[0]} >= {a[1]}) ? 1.0 : 0.0)"
        if op == "le": return f"(({a[0]} <= {a[1]}) ? 1.0 : 0.0)"
        if op == "eq": return f"(({a[0]} == {a[1]}) ? 1.0 : 0.0)"
        if op == "ne": return f"(({a[0]} != {a[1]}) ? 1.0 : 0.0)"
        if op == "logical_not": return f"(({a[0]} == 0.0) ? 1.0 : 0.0)"
        if op == "logical_and": return f"((({a[0]} != 0.0) && ({a[1]} != 0.0)) ? 1.0 : 0.0)"
        if op == "logical_or": return f"((({a[0]} != 0.0) || ({a[1]} != 0.0)) ? 1.0 : 0.0)"
        if op == "logical_xor": return f"((({a[0]} != 0.0) != ({a[1]} != 0.0)) ? 1.0 : 0.0)"
        if op == "where": return f"(({a[0]} != 0.0) ? {a[1]} : {a[2]})"
        raise ValueError(f"Unsupported GLSL op: {op}")

    def pack_push_constants(self) -> bytes:
        if not self.pc_fields:
            return b""
        fmt = "<" + "".join("i" if t == "int" else "f" for _, t, _ in self.pc_fields)
        vals = [int(v) if t == "int" else float(v) for _, t, v in self.pc_fields]
        return struct.pack(fmt, *vals)

    def pc_block(self) -> List[str]:
        if not self.pc_fields:
            return []
        out = ["layout(push_constant) uniform PC {"]
        for name, t, _ in self.pc_fields:
            out.append(f"    {t} {name};")
        out.append("} pc;")
        return out


def _record_shader_stats(glsl: str, nodes_fused: int, n_outputs: int, was_cached: bool) -> None:
    ctx = _active_ctx()
    if ctx is None:
        return
    ctx.last_glsl = glsl
    ctx.generated_shaders.append(glsl)
    ctx.stats["dispatches"] += 1
    ctx.stats["nodes_fused"] += nodes_fused
    ctx.stats["outputs_realized"] += n_outputs
    if was_cached:
        ctx.stats["shaders_cached"] += 1
    else:
        ctx.stats["shaders_compiled"] += 1


def _active_fuse_options() -> Tuple[str, bool, object]:
    ctx = _active_ctx()
    if ctx is None:
        return "default", False, "default"
    return ctx.fp_mode, ctx.expect_assume, ctx.robustness


def _compile_cached(glsl: str, fp_mode: str = "default") -> Tuple[bytes, bool]:
    from ._spirv_rewrite import is_float_controls2_active, maybe_apply_float_controls2, normalize_fp_mode
    from .kernel import _SPV_MEM_CACHE, _spv_cache_key, resolve_spirv_target_env

    mode = normalize_fp_mode(fp_mode)
    target_env = resolve_spirv_target_env()
    key = _spv_cache_key(glsl, target_env)
    if mode != "default" and is_float_controls2_active():
        fp_key = (key, mode)
        cached_fp = _FUSE_FP_SPV_CACHE.get(fp_key)
        if cached_fp is not None:
            return cached_fp, True
        raw_spv = _compile_glsl_to_spirv(glsl, target_env=target_env)
        rewritten = maybe_apply_float_controls2(raw_spv, mode)
        _FUSE_FP_SPV_CACHE[fp_key] = rewritten
        return rewritten, False

    was_cached = key in _SPV_MEM_CACHE
    spv = _compile_glsl_to_spirv(glsl, target_env=target_env)
    return spv, was_cached


def _realize_elementwise_group(targets: List[ndarray]) -> None:
    """Fuse a group of same-shape elementwise lazy ndarrays into a single Vulkan SPIR-V dispatch."""
    out_shape = targets[0]._shape
    n_elems = math.prod(out_shape) if out_shape else 1

    # Fallback to CPU if Vulkan unavailable, zero-sized, or bool_ direct output
    if (
        not is_vulkan_available()
        or n_elems == 0
        or any(t._dtype != _np.dtype(_np.float32) for t in targets)
    ):
        memo: Dict[int, _np.ndarray] = {}
        for t in targets:
            if t._lazy is None:
                continue
            arr_np = _eval_cpu(t._lazy, memo)
            buf = DeviceBuffer(arr_np.nbytes)
            buf.upload(arr_np)
            t._lazy.realized_buf = buf
            t._buf_storage = buf
            t._lazy = None
        return

    from ._spirv_rewrite import is_expect_assume_active, is_float_controls2_active

    fp_mode, req_ea, robustness = _active_fuse_options()
    use_ea = bool(req_ea and is_expect_assume_active())
    use_precise = (fp_mode == "strict" and not is_float_controls2_active())

    try:
        builder = _ShaderBuilder(out_shape, index_expr="idx", precise_floats=use_precise)
        builder.add_pc("n", "int", n_elems)
        out_vars = [builder.emit_value(t) for t in targets]
    except NotImplementedError:
        memo = {}
        for t in targets:
            if t._lazy is None:
                continue
            arr_np = _eval_cpu(t._lazy, memo)
            buf = DeviceBuffer(arr_np.nbytes)
            buf.upload(arr_np)
            t._lazy.realized_buf = buf
            t._buf_storage = buf
            t._lazy = None
        return

    n_in = len(builder.inputs)
    pc_lines = builder.pc_block()
    lines = [
        *(["#version 450", "#extension GL_EXT_expect_assume : require"] if use_ea else ["#version 450"]),
        "layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;",
        "",
        *[f"layout(set = 0, binding = {i}) readonly buffer In{i} {{ float in{i}[]; }};" for i in range(n_in)],
        *[f"layout(set = 0, binding = {n_in + j}) writeonly buffer Out{j} {{ float out{j}[]; }};" for j in range(len(targets))],
        *(["", *pc_lines] if pc_lines else []),
        "",
        "void main() {",
        "    int idx = int(gl_GlobalInvocationID.x);",
        *(["    assumeEXT(pc.n > 0);", "    if (!expectEXT(idx < pc.n, true)) return;"] if use_ea else ["    if (idx >= pc.n) return;"]),
    ]
    lines.extend(builder.lines)
    for j, ov in enumerate(out_vars):
        lines.append(f"    out{j}[idx] = {ov};")
    lines.append("}")
    glsl = "\n".join(lines) + "\n"

    spv, was_cached = _compile_cached(glsl, fp_mode=fp_mode)
    out_arrs = [ndarray._empty_uninit(out_shape, _np.float32) for _ in targets]
    buf_args = list(builder.inputs) + out_arrs
    push_data = builder.pack_push_constants()
    gx = (n_elems + 255) // 256

    from ._backend import dispatch_spv_gpu
    dispatch_spv_gpu(spv, buf_args, push_data, (gx, 1, 1), robustness=robustness)

    for t, out_a in zip(targets, out_arrs):
        if t._lazy is not None:
            t._lazy.realized_buf = out_a._buf_storage
        t._buf_storage = out_a._buf_storage
        t._lazy = None

    _record_shader_stats(glsl, builder.nodes_fused, len(targets), was_cached)


def _reduce_identity_and_combine(op: str) -> Tuple[str, str]:
    if op in ("reduce_sum", "reduce_mean"):
        return "0.0", "({a} + {b})"
    if op == "reduce_max":
        return "-3.402823466e+38", "max({a}, {b})"
    if op == "reduce_min":
        return "3.402823466e+38", "min({a}, {b})"
    if op == "reduce_prod":
        return "1.0", "({a} * {b})"
    raise ValueError(f"Unknown reduction op: {op}")


def _realize_reduction(target: ndarray) -> None:
    """Fuse an elementwise prologue straight into a shared-memory tree reduction on Vulkan GPU."""
    node = target._lazy
    assert node is not None
    src: ndarray = node.args[0]
    axis: Optional[int] = node.attrs["axis"]
    op = node.op

    if not is_vulkan_available() or src.size == 0:
        memo: Dict[int, _np.ndarray] = {}
        arr_np = _eval_cpu(node, memo)
        buf = DeviceBuffer(arr_np.nbytes)
        buf.upload(arr_np)
        node.realized_buf = buf
        target._buf_storage = buf
        target._lazy = None
        return

    ident, comb = _reduce_identity_and_combine(op)
    is_mean = op == "reduce_mean"

    from ._backend import dispatch_spv_gpu
    from ._spirv_rewrite import is_float_controls2_active

    fp_mode, _, robustness = _active_fuse_options()
    use_precise = (fp_mode == "strict" and not is_float_controls2_active())

    if axis is not None:
        # Last-axis row reduction: 1 workgroup of 256 threads per row
        cols = src._shape[-1]
        rows = src.size // cols
        try:
            builder = _ShaderBuilder(src._shape, index_expr="idx", precise_floats=use_precise)
            builder.add_pc("rows", "int", rows)
            builder.add_pc("cols", "int", cols)
            val_var = builder.emit_value(src)
        except NotImplementedError:
            memo = {}
            arr_np = _eval_cpu(node, memo)
            buf = DeviceBuffer(arr_np.nbytes)
            buf.upload(arr_np)
            node.realized_buf = buf
            target._buf_storage = buf
            target._lazy = None
            return

        lines = [
            "#version 450",
            f"layout(local_size_x = {_REDUCE_WG}, local_size_y = 1, local_size_z = 1) in;",
            "",
        ]
        n_in = len(builder.inputs)
        for i in range(n_in):
            lines.append(f"layout(set = 0, binding = {i}) readonly buffer In{i} {{ float in{i}[]; }};")
        lines.append(f"layout(set = 0, binding = {n_in}) writeonly buffer Out0 {{ float out0[]; }};")
        lines.append("")
        lines.extend(builder.pc_block())
        lines.extend([
            "",
            f"shared float sdata[{_REDUCE_WG}];",
            "",
            "void main() {",
            "    int row = int(gl_WorkGroupID.x);",
            "    if (row >= pc.rows) return;",
            "    int lid = int(gl_LocalInvocationID.x);",
            f"    float acc = {ident};",
            f"    for (int c = lid; c < pc.cols; c += {_REDUCE_WG}) {{",
            "        int idx = row * pc.cols + c;",
        ])
        for ln in builder.lines:
            lines.append("    " + ln)
        lines.extend([
            f"        acc = {comb.format(a='acc', b=val_var)};",
            "    }",
            "    sdata[lid] = acc;",
            "    barrier();",
            f"    for (int s = {_REDUCE_WG // 2}; s > 0; s >>= 1) {{",
            "        if (lid < s) {",
            f"            sdata[lid] = {comb.format(a='sdata[lid]', b='sdata[lid + s]')};",
            "        }",
            "        barrier();",
            "    }",
            "    if (lid == 0) {",
            f"        out0[row] = {'sdata[0] / float(pc.cols)' if is_mean else 'sdata[0]'};",
            "    }",
            "}",
        ])
        glsl = "\n".join(lines) + "\n"
        spv, was_cached = _compile_cached(glsl, fp_mode=fp_mode)
        out_arr = ndarray._empty_uninit(target._shape, _np.float32)
        dispatch_spv_gpu(spv, list(builder.inputs) + [out_arr], builder.pack_push_constants(), (rows, 1, 1), robustness=robustness)
        node.realized_buf = out_arr._buf_storage
        target._buf_storage = out_arr._buf_storage
        target._lazy = None
        _record_shader_stats(glsl, builder.nodes_fused + 1, 1, was_cached)
        return

    # Full-array reduction (axis=None): 1-stage for <= 65,536 elements, 2-stage for larger arrays
    n_elems = src.size
    two_stage = n_elems > 65536
    num_groups = min(256, (n_elems + _REDUCE_WG - 1) // _REDUCE_WG) if two_stage else 1

    try:
        builder = _ShaderBuilder(src._shape, index_expr="idx", precise_floats=use_precise)
        builder.add_pc("n", "int", n_elems)
        val_var = builder.emit_value(src)
    except NotImplementedError:
        memo = {}
        arr_np = _eval_cpu(node, memo)
        buf = DeviceBuffer(arr_np.nbytes)
        buf.upload(arr_np)
        node.realized_buf = buf
        target._buf_storage = buf
        target._lazy = None
        return

    lines = [
        "#version 450",
        f"layout(local_size_x = {_REDUCE_WG}, local_size_y = 1, local_size_z = 1) in;",
        "",
    ]
    n_in = len(builder.inputs)
    for i in range(n_in):
        lines.append(f"layout(set = 0, binding = {i}) readonly buffer In{i} {{ float in{i}[]; }};")
    lines.append(f"layout(set = 0, binding = {n_in}) writeonly buffer Out0 {{ float out0[]; }};")
    lines.append("")
    lines.extend(builder.pc_block())
    lines.extend([
        "",
        f"shared float sdata[{_REDUCE_WG}];",
        "",
        "void main() {",
        "    int lid = int(gl_LocalInvocationID.x);",
        "    int gid = int(gl_GlobalInvocationID.x);",
        "    int stride = int(gl_NumWorkGroups.x * gl_WorkGroupSize.x);",
        f"    float acc = {ident};",
        "    for (int idx = gid; idx < pc.n; idx += stride) {",
    ])
    for ln in builder.lines:
        lines.append("    " + ln)
    lines.extend([
        f"        acc = {comb.format(a='acc', b=val_var)};",
        "    }",
        "    sdata[lid] = acc;",
        "    barrier();",
        f"    for (int s = {_REDUCE_WG // 2}; s > 0; s >>= 1) {{",
        "        if (lid < s) {",
        f"            sdata[lid] = {comb.format(a='sdata[lid]', b='sdata[lid + s]')};",
        "        }",
        "        barrier();",
        "    }",
        "    if (lid == 0) {",
    ])
    if two_stage:
        lines.append("        out0[gl_WorkGroupID.x] = sdata[0];")
    else:
        lines.append(f"        out0[0] = {'sdata[0] / float(pc.n)' if is_mean else 'sdata[0]'};")
    lines.extend(["    }", "}"])
    glsl = "\n".join(lines) + "\n"
    spv, was_cached = _compile_cached(glsl, fp_mode=fp_mode)

    if not two_stage:
        out_arr = ndarray._empty_uninit(target._shape, _np.float32)
        dispatch_spv_gpu(spv, list(builder.inputs) + [out_arr], builder.pack_push_constants(), (1, 1, 1), robustness=robustness)
        node.realized_buf = out_arr._buf_storage
        target._buf_storage = out_arr._buf_storage
        target._lazy = None
        _record_shader_stats(glsl, builder.nodes_fused + 1, 1, was_cached)
        return

    # Stage 1 -> tiny ~1 KB partial buffer
    partials = ndarray._empty_uninit((num_groups,), _np.float32)
    dispatch_spv_gpu(spv, list(builder.inputs) + [partials], builder.pack_push_constants(), (num_groups, 1, 1), robustness=robustness)
    _record_shader_stats(glsl, builder.nodes_fused + 1, 0, was_cached)

    # Stage 2 -> reduce <= 256 partials into final scalar
    s2_lines = [
        "#version 450",
        f"layout(local_size_x = {_REDUCE_WG}, local_size_y = 1, local_size_z = 1) in;",
        "",
        "layout(set = 0, binding = 0) readonly buffer In0 { float in0[]; };",
        "layout(set = 0, binding = 1) writeonly buffer Out0 { float out0[]; };",
        "",
        "layout(push_constant) uniform PC {",
        "    int k;",
        "    int total_n;",
        "} pc;",
        "",
        f"shared float sdata[{_REDUCE_WG}];",
        "",
        "void main() {",
        "    int lid = int(gl_LocalInvocationID.x);",
        f"    sdata[lid] = (lid < pc.k) ? in0[lid] : {ident};",
        "    barrier();",
        f"    for (int s = {_REDUCE_WG // 2}; s > 0; s >>= 1) {{",
        "        if (lid < s) {",
        f"            sdata[lid] = {comb.format(a='sdata[lid]', b='sdata[lid + s]')};",
        "        }",
        "        barrier();",
        "    }",
        "    if (lid == 0) {",
        f"        out0[0] = {'sdata[0] / float(pc.total_n)' if is_mean else 'sdata[0]'};",
        "    }",
        "}",
    ]
    s2_glsl = "\n".join(s2_lines) + "\n"
    s2_spv, s2_cached = _compile_cached(s2_glsl, fp_mode=fp_mode)
    out_arr = ndarray._empty_uninit(target._shape, _np.float32)
    dispatch_spv_gpu(s2_spv, [partials, out_arr], struct.pack("<ii", num_groups, n_elems), (1, 1, 1), robustness=robustness)
    node.realized_buf = out_arr._buf_storage
    target._buf_storage = out_arr._buf_storage
    target._lazy = None
    _record_shader_stats(s2_glsl, 1, 1, s2_cached)


def realize(*arrays: ndarray) -> Union[ndarray, Tuple[ndarray, ...], None]:
    """Force realization of one or more lazy ``ndarray``s (fusing same-shape elementwise sinks)."""
    pending = [a for a in arrays if isinstance(a, ndarray) and a._lazy is not None]
    if not pending:
        if len(arrays) == 1:
            return arrays[0]
        return arrays if arrays else None

    # Deduplicate while preserving order
    seen: set = set()
    uniq: List[ndarray] = []
    for a in pending:
        if id(a) not in seen:
            seen.add(id(a))
            uniq.append(a)

    # Separate reductions from elementwise sinks; group same-shape elementwise sinks for multi-output fusion
    ew_groups: Dict[Tuple[Tuple[int, ...], str], List[ndarray]] = {}
    reduces: List[ndarray] = []
    for a in uniq:
        if a._lazy is None:
            continue
        if a._lazy.op in _REDUCE_OPS:
            reduces.append(a)
        else:
            key = (a._shape, a._dtype.str)
            ew_groups.setdefault(key, []).append(a)

    for grp in ew_groups.values():
        still = [a for a in grp if a._lazy is not None]
        if still:
            _realize_elementwise_group(still)

    for r in reduces:
        if r._lazy is not None:
            _realize_reduction(r)

    if len(arrays) == 1:
        return arrays[0]
    return arrays


class fuse:
    """Context manager & decorator for lazy Vulkan SPIR-V elementwise + reduction kernel fusion.

    Usage::

        with vnp.fuse() as f:
            y = vnp.exp(-((x - mu) ** 2) / (2.0 * s ** 2))
        print(f.last_glsl)

        @vnp.fuse
        def gaussian(x, mu, s):
            return vnp.exp(-((x - mu) ** 2) / (2.0 * s ** 2))
    """

    def __init__(
        self,
        fn: Optional[Any] = None,
        *,
        fp_mode: str = "default",
        expect_assume: bool = False,
        robustness: object = "default",
    ) -> None:
        from ._backend import _parse_robustness
        from ._spirv_rewrite import normalize_fp_mode

        self._fn = fn
        self.fp_mode = normalize_fp_mode(fp_mode)
        self.expect_assume = bool(expect_assume)
        _parse_robustness(robustness)
        self.robustness = robustness
        self._tracked: List[weakref.ref] = []
        self.last_glsl: Optional[str] = None
        self.generated_shaders: List[str] = []
        self.stats: Dict[str, int] = {
            "shaders_compiled": 0,
            "shaders_cached": 0,
            "dispatches": 0,
            "nodes_fused": 0,
            "outputs_realized": 0,
        }
        if fn is not None:
            functools.update_wrapper(self, fn)

    def _register(self, arr: ndarray) -> None:
        self._tracked.append(weakref.ref(arr))

    def __enter__(self) -> "fuse":
        self._tracked = []
        _stack().append(self)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        st = _stack()
        try:
            if exc_type is None:
                # Find live unrealized arrays that are NOT purely internal intermediates of another live sink
                live = [r() for r in self._tracked]
                live = [a for a in live if a is not None and a._lazy is not None]
                if live:
                    referenced: set = set()
                    for a in live:
                        assert a._lazy is not None
                        for arg in a._lazy.args:
                            if isinstance(arg, ndarray) and arg._lazy is not None:
                                referenced.add(id(arg))
                    sinks = [a for a in live if id(a) not in referenced]
                    if not sinks:
                        sinks = [live[-1]]
                    realize(*sinks)
        finally:
            if st and st[-1] is self:
                st.pop()
            self._tracked = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._fn is None:
            # Used as @vnp.fuse(...)
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return fuse(
                    args[0],
                    fp_mode=self.fp_mode,
                    expect_assume=self.expect_assume,
                    robustness=self.robustness,
                )
            raise TypeError("fuse() expects a callable when used as a decorator")
        with fuse(
            fp_mode=self.fp_mode,
            expect_assume=self.expect_assume,
            robustness=self.robustness,
        ) as ctx:
            res = self._fn(*args, **kwargs)
            if isinstance(res, ndarray):
                realize(res)
            elif isinstance(res, (tuple, list)):
                lazies = [x for x in res if isinstance(x, ndarray) and x._lazy is not None]
                if lazies:
                    realize(*lazies)
        self.last_glsl = ctx.last_glsl
        self.generated_shaders.extend(ctx.generated_shaders)
        for k, v in ctx.stats.items():
            self.stats[k] += v
        return res


__all__ = ["fuse", "realize", "is_fusing"]

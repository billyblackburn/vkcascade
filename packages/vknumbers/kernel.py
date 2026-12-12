"""vknumbers.kernel: Python-syntax Vulkan GPU compute kernels via AST -> GLSL 450 -> SPIR-V."""

from __future__ import annotations

import ast
import atexit
import ctypes
import ctypes.util
import hashlib
import inspect
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as _np

# --- Built-in kernel intrinsics (recognized by the AST transpiler) ---
_INTRINSICS: Dict[str, Tuple[str, str]] = {
    "global_id_x":            ("int(gl_GlobalInvocationID.x)", "int"),
    "global_id_y":            ("int(gl_GlobalInvocationID.y)", "int"),
    "global_id_z":            ("int(gl_GlobalInvocationID.z)", "int"),
    "local_id_x":             ("int(gl_LocalInvocationID.x)",  "int"),
    "local_id_y":             ("int(gl_LocalInvocationID.y)",  "int"),
    "local_id_z":             ("int(gl_LocalInvocationID.z)",  "int"),
    "group_id_x":             ("int(gl_WorkGroupID.x)",        "int"),
    "group_id_y":             ("int(gl_WorkGroupID.y)",        "int"),
    "group_id_z":             ("int(gl_WorkGroupID.z)",        "int"),
    "group_size_x":           ("int(gl_WorkGroupSize.x)",      "int"),
    "group_size_y":           ("int(gl_WorkGroupSize.y)",      "int"),
    "group_size_z":           ("int(gl_WorkGroupSize.z)",      "int"),
}

_SUBGROUP_NULLARY: Dict[str, Tuple[str, str, str]] = {
    "subgroup_id":            ("int(gl_SubgroupID)",           "int", "basic"),
    "subgroup_size":          ("int(gl_SubgroupSize)",         "int", "basic"),
    "subgroup_lane_id":       ("int(gl_SubgroupInvocationID)", "int", "basic"),
    "subgroup_invocation_id": ("int(gl_SubgroupInvocationID)", "int", "basic"),
    "num_subgroups":          ("int(gl_NumSubgroups)",         "int", "basic"),
}

_SUBGROUP_UNARY_SAME: Dict[str, Tuple[str, str]] = {
    "subgroup_add":                  ("subgroupAdd",                "arithmetic"),
    "subgroupAdd":                   ("subgroupAdd",                "arithmetic"),
    "subgroup_min":                  ("subgroupMin",                "arithmetic"),
    "subgroupMin":                   ("subgroupMin",                "arithmetic"),
    "subgroup_max":                  ("subgroupMax",                "arithmetic"),
    "subgroupMax":                   ("subgroupMax",                "arithmetic"),
    "subgroup_mul":                  ("subgroupMul",                "arithmetic"),
    "subgroupMul":                   ("subgroupMul",                "arithmetic"),
    "subgroup_inclusive_add":        ("subgroupInclusiveAdd",       "arithmetic"),
    "subgroupInclusiveAdd":          ("subgroupInclusiveAdd",       "arithmetic"),
    "subgroup_exclusive_add":        ("subgroupExclusiveAdd",       "arithmetic"),
    "subgroupExclusiveAdd":          ("subgroupExclusiveAdd",       "arithmetic"),
    "subgroup_quad_swap_horizontal": ("subgroupQuadSwapHorizontal", "quad"),
    "subgroupQuadSwapHorizontal":    ("subgroupQuadSwapHorizontal", "quad"),
    "subgroup_quad_swap_vertical":   ("subgroupQuadSwapVertical",   "quad"),
    "subgroupQuadSwapVertical":      ("subgroupQuadSwapVertical",   "quad"),
    "subgroup_quad_swap_diagonal":   ("subgroupQuadSwapDiagonal",   "quad"),
    "subgroupQuadSwapDiagonal":      ("subgroupQuadSwapDiagonal",   "quad"),
}

_SUBGROUP_UNARY_BOOL: Dict[str, Tuple[str, str, bool]] = {
    "subgroup_all":       ("subgroupAll",      "vote",         True),
    "subgroupAll":        ("subgroupAll",      "vote",         True),
    "subgroup_any":       ("subgroupAny",      "vote",         True),
    "subgroupAny":        ("subgroupAny",      "vote",         True),
    "subgroup_all_equal": ("subgroupAllEqual", "vote",         False),
    "subgroupAllEqual":   ("subgroupAllEqual", "vote",         False),
    "subgroup_quad_all":  ("subgroupQuadAll",  "quad_control", True),
    "subgroupQuadAll":    ("subgroupQuadAll",  "quad_control", True),
    "subgroup_quad_any":  ("subgroupQuadAny",  "quad_control", True),
    "subgroupQuadAny":    ("subgroupQuadAny",  "quad_control", True),
}

_SUBGROUP_BINARY_UINT: Dict[str, Tuple[str, str]] = {
    "subgroup_shuffle":      ("subgroupShuffle",      "shuffle"),
    "subgroupShuffle":       ("subgroupShuffle",      "shuffle"),
    "subgroup_shuffle_xor":  ("subgroupShuffleXor",   "shuffle"),
    "subgroupShuffleXor":    ("subgroupShuffleXor",   "shuffle"),
    "subgroup_shuffle_up":   ("subgroupShuffleUp",    "shuffle_rel"),
    "subgroupShuffleUp":     ("subgroupShuffleUp",    "shuffle_rel"),
    "subgroup_shuffle_down": ("subgroupShuffleDown",  "shuffle_rel"),
    "subgroupShuffleDown":   ("subgroupShuffleDown",  "shuffle_rel"),
    "subgroup_quad_broadcast": ("subgroupQuadBroadcast", "quad"),
    "subgroupQuadBroadcast":   ("subgroupQuadBroadcast", "quad"),
    "subgroup_rotate":       ("subgroupRotate",       "rotate"),
    "subgroupRotate":        ("subgroupRotate",       "rotate"),
}

_DERIV_FUNCS: Dict[str, str] = {
    "dfdx": "dFdx", "dFdx": "dFdx",
    "dfdy": "dFdy", "dFdy": "dFdy",
    "dfdx_fine": "dFdxFine", "dFdxFine": "dFdxFine",
    "dfdy_fine": "dFdyFine", "dFdyFine": "dFdyFine",
    "fwidth": "fwidth",
}

_ATOMIC_FUNCS: Dict[str, Tuple[str, str, int]] = {
    "atomic_add":       ("atomicAdd",      "add",      2),
    "atomicAdd":        ("atomicAdd",      "add",      2),
    "atomic_min":       ("atomicMin",      "min",      2),
    "atomicMin":        ("atomicMin",      "min",      2),
    "atomic_max":       ("atomicMax",      "max",      2),
    "atomicMax":        ("atomicMax",      "max",      2),
    "atomic_exchange":  ("atomicExchange", "exchange", 2),
    "atomicExchange":   ("atomicExchange", "exchange", 2),
    "atomic_comp_swap": ("atomicCompSwap", "cas",      3),
    "atomicCompSwap":   ("atomicCompSwap", "cas",      3),
}

_CAST_TYPES: Dict[str, str] = {
    "bool":    "bool",
    "float":   "float",
    "float32": "float",
    "float64": "double",
    "double":  "double",
    "float16": "float16_t",
    "int":     "int",
    "int32":   "int",
    "uint":    "uint",
    "uint32":  "uint",
    "int64":   "int64_t",
    "uint64":  "uint64_t",
    "int8":    "int8_t",
    "uint8":   "uint8_t",
}

_SHARED_ELEM_TYPES: Dict[str, str] = {
    "float":     "float",
    "float32":   "float",
    "f32":       "float",
    "double":    "double",
    "float64":   "double",
    "f64":       "double",
    "float16":   "float16_t",
    "float16_t": "float16_t",
    "f16":       "float16_t",
    "int":       "int",
    "int32":     "int",
    "i32":       "int",
    "uint":      "uint",
    "uint32":    "uint",
    "u32":       "uint",
    "int64":     "int64_t",
    "int64_t":   "int64_t",
    "i64":       "int64_t",
    "uint64":    "uint64_t",
    "uint64_t":  "uint64_t",
    "u64":       "uint64_t",
    "int8":      "int8_t",
    "int8_t":    "int8_t",
    "i8":        "int8_t",
    "uint8":     "uint8_t",
    "uint8_t":   "uint8_t",
    "u8":        "uint8_t",
}

# scalar_ann -> (logical_glsl_type, pc_glsl_type, pc_bytes, struct_char)
_SCALAR_ANN: Dict[str, Tuple[str, str, int, str]] = {
    "int":     ("int",       "int",      4, "i"),
    "int32":   ("int",       "int",      4, "i"),
    "uint":    ("uint",      "uint",     4, "I"),
    "uint32":  ("uint",      "uint",     4, "I"),
    "float":   ("float",     "float",    4, "f"),
    "float32": ("float",     "float",    4, "f"),
    "float64": ("double",    "double",   8, "d"),
    "double":  ("double",    "double",   8, "d"),
    "int64":   ("int64_t",   "int64_t",  8, "q"),
    "uint64":  ("uint64_t",  "uint64_t", 8, "Q"),
    "float16": ("float16_t", "float",    4, "f"),
    "int8":    ("int8_t",    "int",      4, "i"),
    "uint8":   ("uint8_t",   "uint",     4, "I"),
}

_BUF_ANN: Dict[Optional[str], str] = {
    None:          "float",
    "float_buf":   "float",
    "f32":         "float",
    "f32_buf":     "float",
    "float32_buf": "float",
    "int_buf":     "int",
    "i32":         "int",
    "i32_buf":     "int",
    "int32_buf":   "int",
    "uint_buf":    "uint",
    "u32":         "uint",
    "u32_buf":     "uint",
    "uint32_buf":  "uint",
    "f16":         "float16_t",
    "f16_buf":     "float16_t",
    "float16_buf": "float16_t",
    "i8":          "int8_t",
    "i8_buf":      "int8_t",
    "int8_buf":    "int8_t",
    "u8":          "uint8_t",
    "u8_buf":      "uint8_t",
    "uint8_buf":   "uint8_t",
    "f64":         "double",
    "f64_buf":     "double",
    "float64_buf": "double",
    "i64":         "int64_t",
    "i64_buf":     "int64_t",
    "int64_buf":   "int64_t",
    "u64":         "uint64_t",
    "u64_buf":     "uint64_t",
    "uint64_buf":  "uint64_t",
}

_PTR_ANN: Dict[str, Tuple[str, int]] = {
    "f32_ptr": "float",     "ptr_f32": "float",     "float_ptr": "float",    "float32_ptr": "float",
    "f64_ptr": "double",    "ptr_f64": "double",    "double_ptr": "double",  "float64_ptr": "double",
    "f16_ptr": "float16_t", "ptr_f16": "float16_t", "float16_ptr": "float16_t",
    "i32_ptr": "int",       "ptr_i32": "int",       "int_ptr": "int",        "int32_ptr": "int",
    "u32_ptr": "uint",      "ptr_u32": "uint",      "uint_ptr": "uint",      "uint32_ptr": "uint",
    "i64_ptr": "int64_t",   "ptr_i64": "int64_t",   "int64_ptr": "int64_t",
    "u64_ptr": "uint64_t",  "ptr_u64": "uint64_t",  "uint64_ptr": "uint64_t",
    "i8_ptr":  "int8_t",    "ptr_i8":  "int8_t",    "int8_ptr":  "int8_t",
    "u8_ptr":  "uint8_t",   "ptr_u8":  "uint8_t",   "uint8_ptr": "uint8_t",
}
_PTR_ALIGN: Dict[str, int] = {
    "float": 4, "int": 4, "uint": 4,
    "double": 8, "int64_t": 8, "uint64_t": 8,
    "float16_t": 2, "int8_t": 1, "uint8_t": 1,
}

_MATH_FUNCS = {"exp", "log", "sqrt", "sin", "cos", "tan", "tanh", "abs", "min", "max", "floor", "ceil", "pow", "clamp"}

_GLSL_RESERVED = {
    "in", "out", "inout", "uniform", "buffer", "shared", "layout", "main",
    "input", "output", "sample", "patch", "centroid", "flat", "smooth", "noperspective",
    "vec2", "vec3", "vec4", "mat2", "mat3", "mat4", "uint", "bool", "void",
}


def _safe_id(name: str) -> str:
    return f"_{name}" if name in _GLSL_RESERVED else name


def _stub_err() -> RuntimeError:
    return RuntimeError("Call inside a @vnp.kernel function")


def global_id_x() -> int: raise _stub_err()
def global_id_y() -> int: raise _stub_err()
def global_id_z() -> int: raise _stub_err()
def local_id_x() -> int: raise _stub_err()
def local_id_y() -> int: raise _stub_err()
def local_id_z() -> int: raise _stub_err()
def group_id_x() -> int: raise _stub_err()
def group_id_y() -> int: raise _stub_err()
def group_id_z() -> int: raise _stub_err()
def group_size_x() -> int: raise _stub_err()
def group_size_y() -> int: raise _stub_err()
def group_size_z() -> int: raise _stub_err()
def barrier() -> None: raise _stub_err()
def shared_array(size: int, dtype: str = "float"): raise _stub_err()
def assume(cond: bool) -> None: raise _stub_err()
def expect(val: Any, expected: Any): raise _stub_err()

# Subgroup intrinsics (snake_case & camelCase aliases)
def subgroup_id() -> int: raise _stub_err()
def subgroup_size() -> int: raise _stub_err()
def subgroup_lane_id() -> int: raise _stub_err()
def subgroup_invocation_id() -> int: raise _stub_err()
def num_subgroups() -> int: raise _stub_err()
def subgroup_barrier() -> None: raise _stub_err()
def subgroupBarrier() -> None: raise _stub_err()
def subgroup_add(x): raise _stub_err()
def subgroupAdd(x): raise _stub_err()
def subgroup_min(x): raise _stub_err()
def subgroupMin(x): raise _stub_err()
def subgroup_max(x): raise _stub_err()
def subgroupMax(x): raise _stub_err()
def subgroup_mul(x): raise _stub_err()
def subgroupMul(x): raise _stub_err()
def subgroup_inclusive_add(x): raise _stub_err()
def subgroupInclusiveAdd(x): raise _stub_err()
def subgroup_exclusive_add(x): raise _stub_err()
def subgroupExclusiveAdd(x): raise _stub_err()
def subgroup_shuffle(x, id_): raise _stub_err()
def subgroupShuffle(x, id_): raise _stub_err()
def subgroup_shuffle_xor(x, mask): raise _stub_err()
def subgroupShuffleXor(x, mask): raise _stub_err()
def subgroup_shuffle_up(x, delta): raise _stub_err()
def subgroupShuffleUp(x, delta): raise _stub_err()
def subgroup_shuffle_down(x, delta): raise _stub_err()
def subgroupShuffleDown(x, delta): raise _stub_err()
def subgroup_all(cond: bool) -> bool: raise _stub_err()
def subgroupAll(cond: bool) -> bool: raise _stub_err()
def subgroup_any(cond: bool) -> bool: raise _stub_err()
def subgroupAny(cond: bool) -> bool: raise _stub_err()
def subgroup_all_equal(x) -> bool: raise _stub_err()
def subgroupAllEqual(x) -> bool: raise _stub_err()
def subgroup_rotate(x, delta): raise _stub_err()
def subgroupRotate(x, delta): raise _stub_err()
def subgroup_clustered_rotate(x, delta, cluster_size): raise _stub_err()
def subgroupClusteredRotate(x, delta, cluster_size): raise _stub_err()
def subgroup_quad_broadcast(x, id_): raise _stub_err()
def subgroupQuadBroadcast(x, id_): raise _stub_err()
def subgroup_quad_swap_horizontal(x): raise _stub_err()
def subgroupQuadSwapHorizontal(x): raise _stub_err()
def subgroup_quad_swap_vertical(x): raise _stub_err()
def subgroupQuadSwapVertical(x): raise _stub_err()
def subgroup_quad_swap_diagonal(x): raise _stub_err()
def subgroupQuadSwapDiagonal(x): raise _stub_err()
def subgroup_quad_all(cond: bool) -> bool: raise _stub_err()
def subgroupQuadAll(cond: bool) -> bool: raise _stub_err()
def subgroup_quad_any(cond: bool) -> bool: raise _stub_err()
def subgroupQuadAny(cond: bool) -> bool: raise _stub_err()

# Atomics (snake_case & camelCase aliases)
def atomic_add(target, val): raise _stub_err()
def atomicAdd(target, val): raise _stub_err()
def atomic_min(target, val): raise _stub_err()
def atomicMin(target, val): raise _stub_err()
def atomic_max(target, val): raise _stub_err()
def atomicMax(target, val): raise _stub_err()
def atomic_exchange(target, val): raise _stub_err()
def atomicExchange(target, val): raise _stub_err()
def atomic_comp_swap(target, compare, val): raise _stub_err()
def atomicCompSwap(target, compare, val): raise _stub_err()

# Clock & compute shader derivative intrinsics
def shader_clock() -> int: raise _stub_err()
def clock_subgroup() -> int: raise _stub_err()
def shader_clock_device() -> int: raise _stub_err()
def clock_device() -> int: raise _stub_err()
def dfdx(x) -> float: raise _stub_err()
def dFdx(x) -> float: raise _stub_err()
def dfdy(x) -> float: raise _stub_err()
def dFdy(x) -> float: raise _stub_err()
def dfdx_fine(x) -> float: raise _stub_err()
def dFdxFine(x) -> float: raise _stub_err()
def dfdy_fine(x) -> float: raise _stub_err()
def dFdyFine(x) -> float: raise _stub_err()
def fwidth(x) -> float: raise _stub_err()


def _binop_str(op: ast.AST) -> str:
    return {
        ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
        ast.FloorDiv: "/", ast.Mod: "%", ast.BitAnd: "&", ast.BitOr: "|",
        ast.BitXor: "^", ast.LShift: "<<", ast.RShift: ">>",
    }[type(op)]


def _cmpop_str(op: ast.AST) -> str:
    return {
        ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<",
        ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
    }[type(op)]


def _common_numeric_type(lt: str, rt: str, op: Optional[ast.AST] = None) -> str:
    """Resolve promoted GLSL scalar type for binary/ternary expressions."""
    if isinstance(op, (ast.LShift, ast.RShift)):
        return lt
    if "double" in (lt, rt):
        return "double"
    if isinstance(op, ast.Div) or "float" in (lt, rt):
        return "float"
    if "float16_t" in (lt, rt):
        if any(t in ("int", "uint", "int64_t", "uint64_t") for t in (lt, rt)):
            return "float"
        return "float16_t"
    if "uint64_t" in (lt, rt):
        return "uint64_t"
    if "int64_t" in (lt, rt):
        return "int64_t"
    if "uint" in (lt, rt):
        return "uint"
    if "int" in (lt, rt):
        return "int"
    if "uint8_t" in (lt, rt) and "int8_t" in (lt, rt):
        return "int"
    if "uint8_t" in (lt, rt):
        return "uint8_t"
    if "int8_t" in (lt, rt):
        return "int8_t"
    return "int"


def _cast_expr(expr_c: str, cur_t: str, dst_t: str) -> str:
    if cur_t == dst_t:
        return expr_c
    return f"{dst_t}({expr_c})"


def _runtime_caps() -> Dict[str, Any]:
    try:
        from ._backend import spv_runtime_info
        from .device import is_vulkan_available

        if not is_vulkan_available():
            return {}
        return spv_runtime_info()
    except Exception:
        return {}


class _GLSLTranspiler:
    """Translates a restricted Python AST function into a Vulkan GLSL 450 compute shader."""

    def __init__(
        self,
        func_def: ast.FunctionDef,
        local_size: Tuple[int, int, int],
        *,
        fp_mode: str = "default",
        expect_assume: bool = False,
        maximal_reconvergence: bool = False,
        derivative_group: Optional[str] = None,
    ) -> None:
        from ._spirv_rewrite import normalize_fp_mode

        self.func_def = func_def
        self.local_size = local_size
        self.fp_mode = normalize_fp_mode(fp_mode)
        self.expect_assume = bool(expect_assume)
        self._rt = _runtime_caps()
        self._use_expect_assume = bool(self.expect_assume and self._rt.get("expect_assume_active", False))
        self._use_precise = (self.fp_mode == "strict" and not self._rt.get("float_controls2_active", False))

        self.maximal_reconvergence = bool(maximal_reconvergence)
        self.derivative_group: Optional[str] = None
        if derivative_group is not None:
            dg = str(derivative_group).strip().lower()
            if dg not in ("quads", "linear"):
                raise ValueError(f"Unsupported derivative_group={derivative_group!r}; expected None, 'quads', or 'linear'")
            lx, ly, lz = self.local_size
            if dg == "quads" and (lx % 2 != 0 or ly % 2 != 0):
                raise ValueError(f"derivative_group='quads' requires local_size_x and local_size_y multiples of 2, got {self.local_size}")
            if dg == "linear" and ((lx * ly * lz) % 4 != 0):
                raise ValueError(f"derivative_group='linear' requires total local_size multiple of 4, got {self.local_size}")
            self.derivative_group = dg

        # Parameter tables
        self.args_spec: List[Tuple[int, str, str, str]] = []  # (arg_idx, kind, name, elem_type)
        self.buf_params: List[Tuple[str, str]] = []          # [(name, elem_type)]
        self.ptr_params: List[Tuple[str, str, int]] = []     # [(name, elem_type, align)]
        self.scalar_params: List[Tuple[str, str]] = []       # [(name, logical_glsl_type)]
        # (kind, name, logical_t, pc_t, size_bytes, struct_ch, align)
        self.pc_fields: List[Tuple[str, str, str, str, int, str, int]] = []
        self.pc_map: Dict[str, Tuple[str, str]] = {}         # name -> (pc_access_expr, logical_t)
        self.shared_decls: List[str] = []
        self.var_types: Dict[str, str] = {}
        self.body_lines: List[str] = []
        self._ptr_info: Dict[str, Tuple[str, int]] = {}
        self._shared_names: Set[str] = set()

        # Feature / extension tracking flags
        self._uses_fp64 = False
        self._uses_int64 = False
        self._uses_fp16 = False
        self._uses_int8 = False
        self._uses_bda = False
        self._uses_int64_atomics = False
        self._uses_native_atomic_float = False
        self._uses_native_atomic_float_add = False
        self._uses_native_atomic_float_minmax = False
        self._uses_subgroup_basic = False
        self._uses_subgroup_arith = False
        self._uses_subgroup_shuffle = False
        self._uses_subgroup_shuffle_rel = False
        self._uses_subgroup_vote = False
        self._uses_subgroup_quad = False
        self._uses_subgroup_rotate = False
        self._uses_subgroup_rotate_clustered = False
        self._uses_quad_control = False
        self._uses_shader_clock_sg = False
        self._uses_shader_clock_dev = False
        self._uses_compute_derivs = False

        for idx, arg in enumerate(func_def.args.args):
            ann = self._ann_name(arg.annotation)
            if ann in _SCALAR_ANN:
                lt, pc_t, sz, sch = _SCALAR_ANN[ann]
                self.scalar_params.append((arg.arg, lt))
                self.args_spec.append((idx, "scalar", arg.arg, lt))
                self.pc_fields.append(("scalar", arg.arg, lt, pc_t, sz, sch, sz))
                acc = f"pc.{_safe_id(arg.arg)}" if lt == pc_t else f"{lt}(pc.{_safe_id(arg.arg)})"
                self.pc_map[arg.arg] = (acc, lt)
                self._mark_type(lt)
            elif isinstance(ann, str) and ann in _PTR_ANN:
                et = _PTR_ANN[ann]
                align = _PTR_ALIGN[et]
                self.ptr_params.append((arg.arg, et, align))
                self.args_spec.append((idx, "ptr", arg.arg, et))
                self.pc_fields.append(("ptr", arg.arg, "uint64_t", "uint64_t", 8, "Q", 8))
                self.pc_map[arg.arg] = (f"pc.{_safe_id(arg.arg)}", et)
                self._ptr_info[arg.arg] = (et, align)
                self._uses_bda = True
                self._uses_int64 = True
                self._mark_type(et)
            elif ann in _BUF_ANN:
                et = _BUF_ANN[ann]
                self.buf_params.append((arg.arg, et))
                self.args_spec.append((idx, "buf", arg.arg, et))
                self._mark_type(et)
            else:
                raise SyntaxError(f"Unsupported parameter annotation {ann!r} on '{arg.arg}' in @vnp.kernel")

        self.buf_types = {name: et for name, et in self.buf_params}
        for name, (et, _) in self._ptr_info.items():
            self.buf_types[name] = et

        self._cas_f32_targets: Set[str] = set()
        self._cas_helpers: Dict[str, str] = {}

    @staticmethod
    def _ann_name(ann: Optional[ast.AST]) -> Optional[str]:
        if ann is None:
            return None
        if isinstance(ann, ast.Name):
            return ann.id
        if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
            return ann.value
        if isinstance(ann, ast.Attribute):
            return ann.attr
        return None

    def _mark_type(self, glsl_t: str) -> None:
        if glsl_t == "double":
            self._uses_fp64 = True
        elif glsl_t in ("int64_t", "uint64_t"):
            self._uses_int64 = True
        elif glsl_t == "float16_t":
            self._uses_fp16 = True
        elif glsl_t in ("int8_t", "uint8_t"):
            self._uses_int8 = True

    def _pre_scan_statements(self) -> None:
        """Collect shared array declarations & identify float arrays needing atomicCompSwap CAS wrapping."""
        shared_types: Dict[str, str] = {}
        for node in ast.walk(self.func_def):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "shared_array"
            ):
                raw_et = "float"
                if len(node.value.args) > 1:
                    raw_et = str(ast.literal_eval(node.value.args[1]))
                et = _SHARED_ELEM_TYPES.get(raw_et, raw_et)
                shared_types[node.targets[0].id] = et

        all_arr_types = dict(self.buf_types)
        all_arr_types.update(shared_types)

        for node in ast.walk(self.func_def):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ATOMIC_FUNCS:
                _, kind, _ = _ATOMIC_FUNCS[node.func.id]
                if not node.args or not isinstance(node.args[0], ast.Subscript):
                    continue
                tgt_arr = node.args[0].value
                if not isinstance(tgt_arr, ast.Name):
                    continue
                tname = tgt_arr.id
                et = all_arr_types.get(tname, "float")
                is_shared = tname in shared_types
                if et == "float":
                    if kind == "add":
                        key = "atomic_shared_float32_add_active" if is_shared else "atomic_float32_add_active"
                        if not self._rt.get(key, False):
                            self._cas_f32_targets.add(tname)
                    elif kind in ("min", "max"):
                        key = "atomic_shared_float32_minmax_active" if is_shared else "atomic_float32_minmax_active"
                        if not self._rt.get(key, False):
                            self._cas_f32_targets.add(tname)
                    else:
                        self._cas_f32_targets.add(tname)

    def _emit_cas_helper(self, tname: str, kind: str) -> str:
        is_ptr = tname in self._ptr_info
        safe = _safe_id(tname)
        key = f"{tname}__{kind}"
        fn_name = f"_vkn_cas_{kind}_{safe}"
        if key in self._cas_helpers:
            return fn_name

        if is_ptr:
            ref_name = f"VknRefCas_{safe}"
            target_expr = f"{ref_name}(addr).data[idx]"
            sig_args = "uint64_t addr, int idx"
        elif tname in self._shared_names:
            target_expr = f"_raw_{safe}[idx]"
            sig_args = "int idx"
        else:
            target_expr = f"_raw_{safe}[idx]"
            sig_args = "int idx"

        if kind == "add":
            fn = (
                f"float {fn_name}({sig_args}, float val) {{\n"
                f"    uint old_u = {target_expr};\n"
                f"    if (val == 0.0) return uintBitsToFloat(old_u);\n"
                f"    for (;;) {{\n"
                f"        uint next_u = floatBitsToUint(uintBitsToFloat(old_u) + val);\n"
                f"        uint prev = atomicCompSwap({target_expr}, old_u, next_u);\n"
                f"        if (prev == old_u) return uintBitsToFloat(old_u);\n"
                f"        old_u = prev;\n"
                f"    }}\n"
                f"}}"
            )
        elif kind in ("min", "max"):
            cmp_op = "min" if kind == "min" else "max"
            fn = (
                f"float {fn_name}({sig_args}, float val) {{\n"
                f"    uint old_u = {target_expr};\n"
                f"    for (;;) {{\n"
                f"        float cur_f = uintBitsToFloat(old_u);\n"
                f"        uint next_u = floatBitsToUint({cmp_op}(cur_f, val));\n"
                f"        uint prev = atomicCompSwap({target_expr}, old_u, next_u);\n"
                f"        if (prev == old_u) return cur_f;\n"
                f"        old_u = prev;\n"
                f"    }}\n"
                f"}}"
            )
        elif kind == "exchange":
            fn = (
                f"float {fn_name}({sig_args}, float val) {{\n"
                f"    return uintBitsToFloat(atomicExchange({target_expr}, floatBitsToUint(val)));\n"
                f"}}"
            )
        else:  # cas
            fn = (
                f"float {fn_name}({sig_args}, float cmp_v, float val) {{\n"
                f"    return uintBitsToFloat(atomicCompSwap({target_expr}, floatBitsToUint(cmp_v), floatBitsToUint(val)));\n"
                f"}}"
            )
        self._cas_helpers[key] = fn
        return fn_name

    def transpile(self) -> str:
        self._pre_scan_statements()
        for stmt in self.func_def.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue  # skip docstring
            self._emit_stmt(stmt, indent=1)

        if self._uses_shader_clock_sg and not self._rt.get("shader_subgroup_clock_active", False):
            raise RuntimeError("shader_clock() requires Vulkan VK_KHR_shader_clock (shaderSubgroupClock)")
        if self._uses_shader_clock_dev and not self._rt.get("shader_device_clock_active", False):
            raise RuntimeError("shader_clock_device() requires Vulkan VK_KHR_shader_clock (shaderDeviceClock)")
        if self._uses_subgroup_rotate and not self._rt.get("subgroup_rotate_active", False):
            raise RuntimeError("subgroup_rotate() requires Vulkan 1.4 shaderSubgroupRotate")
        if self._uses_subgroup_rotate_clustered and not self._rt.get("subgroup_rotate_clustered_active", False):
            raise RuntimeError("subgroup_clustered_rotate() requires Vulkan 1.4 shaderSubgroupRotateClustered")
        if self._uses_quad_control:
            if not self._rt.get("quad_control_active", False):
                raise RuntimeError("subgroup_quad_all/any require Vulkan VK_KHR_shader_quad_control")
            self.maximal_reconvergence = True
        if self.maximal_reconvergence and not self._rt.get("maximal_reconvergence_active", False):
            raise RuntimeError("maximal_reconvergence=True requires Vulkan VK_KHR_shader_maximal_reconvergence")
        if self.derivative_group or self._uses_compute_derivs:
            if self.derivative_group == "linear":
                if not self._rt.get("compute_derivatives_linear_active", False):
                    raise RuntimeError("derivative_group='linear' requires VK_KHR_compute_shader_derivatives")
            else:
                if not self._rt.get("compute_derivatives_quads_active", False):
                    raise RuntimeError("Compute derivatives require derivative_group='quads' or 'linear' with VK_KHR_compute_shader_derivatives")
            if self.derivative_group is None:
                self.derivative_group = "quads"

        lx, ly, lz = self.local_size
        lines = ["#version 450"]
        if self._use_expect_assume:
            lines.append("#extension GL_EXT_expect_assume : require")
        if self._uses_fp64:
            lines.append("#extension GL_ARB_gpu_shader_fp64 : require")
        if self._uses_fp16:
            lines.append("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require")
            lines.append("#extension GL_EXT_shader_16bit_storage : require")
        if self._uses_int8:
            lines.append("#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require")
            lines.append("#extension GL_EXT_shader_8bit_storage : require")
        if self._uses_int64:
            lines.append("#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require")
        if self._uses_int64_atomics:
            lines.append("#extension GL_EXT_shader_atomic_int64 : require")
        if self._uses_native_atomic_float_add or self._uses_native_atomic_float_minmax:
            lines.append("#extension GL_EXT_shader_atomic_float : require")
        if self._uses_native_atomic_float_minmax:
            lines.append("#extension GL_EXT_shader_atomic_float2 : require")
        if self._uses_bda:
            lines.append("#extension GL_EXT_buffer_reference : require")
        if self._uses_subgroup_basic or self._uses_quad_control:
            lines.append("#extension GL_KHR_shader_subgroup_basic : require")
        if self._uses_subgroup_arith:
            lines.append("#extension GL_KHR_shader_subgroup_arithmetic : require")
        if self._uses_subgroup_shuffle:
            lines.append("#extension GL_KHR_shader_subgroup_shuffle : require")
        if self._uses_subgroup_shuffle_rel:
            lines.append("#extension GL_KHR_shader_subgroup_shuffle_relative : require")
        if self._uses_subgroup_vote:
            lines.append("#extension GL_KHR_shader_subgroup_vote : require")
        if self._uses_subgroup_quad:
            lines.append("#extension GL_KHR_shader_subgroup_quad : require")
        if self._uses_subgroup_rotate:
            lines.append("#extension GL_KHR_shader_subgroup_rotate : require")
        if self.maximal_reconvergence:
            lines.append("#extension GL_EXT_maximal_reconvergence : require")
        if self._uses_quad_control:
            lines.append("#extension GL_EXT_shader_quad_control : require")
        if self._uses_shader_clock_sg:
            lines.append("#extension GL_ARB_shader_clock : require")
        if self._uses_shader_clock_dev:
            lines.append("#extension GL_EXT_shader_realtime_clock : require")
        if self.derivative_group:
            lines.append("#extension GL_KHR_compute_shader_derivatives : require")

        lines.append(f"layout(local_size_x = {lx}, local_size_y = {ly}, local_size_z = {lz}) in;")
        if self.derivative_group == "quads":
            lines.append("layout(derivative_group_quadsKHR) in;")
        elif self.derivative_group == "linear":
            lines.append("layout(derivative_group_linearKHR) in;")
        lines.append("")

        for pname, etype, align in self.ptr_params:
            safe = _safe_id(pname)
            if pname in self._cas_f32_targets:
                lines.append(f"layout(buffer_reference, std430, buffer_reference_align = 4) buffer VknRefCas_{safe} {{ uint data[]; }};")
            else:
                lines.append(f"layout(buffer_reference, std430, buffer_reference_align = {align}) buffer VknRef_{safe} {{ {etype} data[]; }};")

        for idx, (bname, etype) in enumerate(self.buf_params):
            gb = _safe_id(bname)
            if bname in self._cas_f32_targets:
                lines.append(f"layout(set = 0, binding = {idx}) buffer Buf__raw_{gb} {{ uint _raw_{gb}[]; }};")
            else:
                lines.append(f"layout(set = 0, binding = {idx}) buffer Buf_{gb} {{ {etype} {gb}[]; }};")

        if self.pc_fields:
            lines.append("")
            lines.append("layout(std430, push_constant) uniform PC {")
            for _, fname, _, pc_t, _, _, _ in self.pc_fields:
                lines.append(f"    {pc_t} {_safe_id(fname)};")
            lines.append("} pc;")

        if self.shared_decls:
            lines.append("")
            lines.extend(self.shared_decls)

        if self._cas_helpers:
            lines.append("")
            lines.extend(self._cas_helpers.values())

        lines.append("")
        entry_hdr = "void main() [[maximally_reconverges]] {" if self.maximal_reconvergence else "void main() {"
        lines.append(entry_hdr)
        lines.extend(self.body_lines)
        lines.append("}")
        return "\n".join(lines) + "\n"

    def _emit_stmt(self, stmt: ast.AST, indent: int) -> None:
        pad = "    " * indent

        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "shared_array"
        ):
            name = stmt.targets[0].id
            safe = _safe_id(name)
            sz = int(ast.literal_eval(stmt.value.args[0]))
            raw_et = "float"
            if len(stmt.value.args) > 1:
                raw_et = str(ast.literal_eval(stmt.value.args[1]))
            etype = _SHARED_ELEM_TYPES.get(raw_et, raw_et)
            self._mark_type(etype)
            self._shared_names.add(name)
            self.buf_types[name] = etype
            if name in self._cas_f32_targets:
                self.shared_decls.append(f"shared uint _raw_{safe}[{sz}];")
            else:
                self.shared_decls.append(f"shared {etype} {safe}[{sz}];")
            return

        if isinstance(stmt, ast.Assign):
            assert len(stmt.targets) == 1, "Only single-target assignment is supported"
            tgt = stmt.targets[0]
            rhs_code, rhs_t = self._expr(stmt.value)
            if isinstance(tgt, ast.Name):
                vname = tgt.id
                sv = _safe_id(vname)
                if vname not in self.var_types:
                    self.var_types[vname] = rhs_t
                    qual = "precise " if (self._use_precise and rhs_t == "float") else ""
                    self.body_lines.append(f"{pad}{qual}{rhs_t} {sv} = {rhs_code};")
                else:
                    lhs_t = self.var_types[vname]
                    self.body_lines.append(f"{pad}{sv} = {_cast_expr(rhs_code, rhs_t, lhs_t)};")
            elif isinstance(tgt, ast.Subscript):
                raw_name = tgt.value.id if isinstance(tgt.value, ast.Name) else ""
                idx_code, _ = self._expr(tgt.slice)
                lhs_t = self.buf_types.get(raw_name, "float")
                val_c = _cast_expr(rhs_code, rhs_t, lhs_t)
                safe = _safe_id(raw_name)
                if raw_name in self._cas_f32_targets:
                    if raw_name in self._ptr_info:
                        self.body_lines.append(f"{pad}VknRefCas_{safe}(pc.{safe}).data[{idx_code}] = floatBitsToUint({val_c});")
                    else:
                        self.body_lines.append(f"{pad}_raw_{safe}[{idx_code}] = floatBitsToUint({val_c});")
                elif raw_name in self._ptr_info:
                    self.body_lines.append(f"{pad}VknRef_{safe}(pc.{safe}).data[{idx_code}] = {val_c};")
                else:
                    lhs_code, _ = self._expr(tgt)
                    self.body_lines.append(f"{pad}{lhs_code} = {val_c};")
            else:
                raise SyntaxError(f"Unsupported assignment target: {ast.dump(tgt)}")

        elif isinstance(stmt, ast.AugAssign):
            op = _binop_str(stmt.op)
            rhs_code, rhs_t = self._expr(stmt.value)
            if isinstance(stmt.target, ast.Subscript) and isinstance(stmt.target.value, ast.Name):
                raw_name = stmt.target.value.id
                idx_code, _ = self._expr(stmt.target.slice)
                lhs_t = self.buf_types.get(raw_name, "float")
                safe = _safe_id(raw_name)
                if raw_name in self._cas_f32_targets:
                    cur_val = self._read_subscript(raw_name, idx_code)
                    new_val = _cast_expr(f"({cur_val} {op} {_cast_expr(rhs_code, rhs_t, 'float')})", "float", "float")
                    if raw_name in self._ptr_info:
                        self.body_lines.append(f"{pad}VknRefCas_{safe}(pc.{safe}).data[{idx_code}] = floatBitsToUint({new_val});")
                    else:
                        self.body_lines.append(f"{pad}_raw_{safe}[{idx_code}] = floatBitsToUint({new_val});")
                    return
                lhs_code, _ = self._expr(stmt.target)
                if rhs_t != lhs_t:
                    ct = _common_numeric_type(lhs_t, rhs_t, stmt.op)
                    self.body_lines.append(
                        f"{pad}{lhs_code} = {_cast_expr(f'({_cast_expr(lhs_code, lhs_t, ct)} {op} {_cast_expr(rhs_code, rhs_t, ct)})', ct, lhs_t)};"
                    )
                else:
                    self.body_lines.append(f"{pad}{lhs_code} {op}= {rhs_code};")
            else:
                lhs_code, lhs_t = self._expr(stmt.target)
                if rhs_t != lhs_t:
                    ct = _common_numeric_type(lhs_t, rhs_t, stmt.op)
                    self.body_lines.append(
                        f"{pad}{lhs_code} = {_cast_expr(f'({_cast_expr(lhs_code, lhs_t, ct)} {op} {_cast_expr(rhs_code, rhs_t, ct)})', ct, lhs_t)};"
                    )
                else:
                    self.body_lines.append(f"{pad}{lhs_code} {op}= {rhs_code};")

        elif isinstance(stmt, ast.If):
            cond, _ = self._expr(stmt.test)
            self.body_lines.append(f"{pad}if ({cond}) {{")
            for s in stmt.body:
                self._emit_stmt(s, indent + 1)
            if stmt.orelse:
                self.body_lines.append(f"{pad}}} else {{")
                for s in stmt.orelse:
                    self._emit_stmt(s, indent + 1)
            self.body_lines.append(f"{pad}}}")

        elif isinstance(stmt, ast.For):
            if not (
                isinstance(stmt.target, ast.Name)
                and isinstance(stmt.iter, ast.Call)
                and isinstance(stmt.iter.func, ast.Name)
                and stmt.iter.func.id == "range"
            ):
                raise SyntaxError("Only `for i in range(...)` loops are supported in @vnp.kernel")
            ivar = stmt.target.id
            rargs = stmt.iter.args
            if len(rargs) == 1:
                start_c, stop_c, step_c = "0", _cast_expr(*self._expr(rargs[0]), "int"), "1"
            elif len(rargs) == 2:
                start_c, stop_c, step_c = _cast_expr(*self._expr(rargs[0]), "int"), _cast_expr(*self._expr(rargs[1]), "int"), "1"
            else:
                start_c = _cast_expr(*self._expr(rargs[0]), "int")
                stop_c = _cast_expr(*self._expr(rargs[1]), "int")
                step_c = _cast_expr(*self._expr(rargs[2]), "int")
            self.var_types[ivar] = "int"
            svar = _safe_id(ivar)
            self.body_lines.append(f"{pad}for (int {svar} = {start_c}; {svar} < {stop_c}; {svar} += {step_c}) {{")
            for s in stmt.body:
                self._emit_stmt(s, indent + 1)
            self.body_lines.append(f"{pad}}}")

        elif isinstance(stmt, ast.While):
            cond, _ = self._expr(stmt.test)
            self.body_lines.append(f"{pad}while ({cond}) {{")
            for s in stmt.body:
                self._emit_stmt(s, indent + 1)
            self.body_lines.append(f"{pad}}}")

        elif isinstance(stmt, ast.Return):
            self.body_lines.append(f"{pad}return;")

        elif isinstance(stmt, ast.Break):
            self.body_lines.append(f"{pad}break;")

        elif isinstance(stmt, ast.Continue):
            self.body_lines.append(f"{pad}continue;")

        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == "barrier":
                self.body_lines.append(f"{pad}barrier();")
            elif isinstance(stmt.value.func, ast.Name) and stmt.value.func.id in ("subgroup_barrier", "subgroupBarrier"):
                self._uses_subgroup_basic = True
                self.body_lines.append(f"{pad}subgroupBarrier();")
            elif isinstance(stmt.value.func, ast.Name) and stmt.value.func.id == "assume":
                if len(stmt.value.args) != 1:
                    raise SyntaxError("assume(cond) expects 1 argument")
                cond_c, _ = self._expr(stmt.value.args[0])
                if self._use_expect_assume:
                    self.body_lines.append(f"{pad}assumeEXT({cond_c});")
                else:
                    self.body_lines.append(f"{pad}/* assume({cond_c}); */")
            else:
                c, _ = self._expr(stmt.value)
                self.body_lines.append(f"{pad}{c};")
        else:
            raise SyntaxError(f"Unsupported statement in @vnp.kernel: {ast.dump(stmt)}")

    def _read_subscript(self, raw_name: str, idx_code: str) -> str:
        safe = _safe_id(raw_name)
        if raw_name in self._cas_f32_targets:
            if raw_name in self._ptr_info:
                return f"uintBitsToFloat(VknRefCas_{safe}(pc.{safe}).data[{idx_code}])"
            return f"uintBitsToFloat(_raw_{safe}[{idx_code}])"
        if raw_name in self._ptr_info:
            return f"VknRef_{safe}(pc.{safe}).data[{idx_code}]"
        return f"{safe}[{idx_code}]"

    def _emit_atomic_call(self, fname: str, args: List[ast.AST]) -> Tuple[str, str]:
        glsl_op, kind, nargs = _ATOMIC_FUNCS[fname]
        if len(args) != nargs:
            raise SyntaxError(f"{fname} expects {nargs} arguments, got {len(args)}")
        tgt = args[0]
        if not isinstance(tgt, ast.Subscript) or not isinstance(tgt.value, ast.Name):
            raise SyntaxError(f"{fname} target must be a buffer or shared_array subscript")
        tname = tgt.value.id
        idx_code, _ = self._expr(tgt.slice)
        et = self.buf_types.get(tname, "float")
        is_shared = tname in self._shared_names
        is_ptr = tname in self._ptr_info
        safe = _safe_id(tname)

        vals = []
        for a in args[1:]:
            ac, at = self._expr(a)
            vals.append(_cast_expr(ac, at, et))

        if et == "float":
            if tname in self._cas_f32_targets:
                fn = self._emit_cas_helper(tname, kind)
                if is_ptr:
                    return f"{fn}(pc.{safe}, int({idx_code}), {', '.join(vals)})", "float"
                return f"{fn}(int({idx_code}), {', '.join(vals)})", "float"
            self._uses_native_atomic_float = True
            if kind == "add":
                self._uses_native_atomic_float_add = True
            elif kind in ("min", "max"):
                self._uses_native_atomic_float_minmax = True
            ref = self._read_subscript(tname, idx_code)
            return f"{glsl_op}({ref}, {', '.join(vals)})", "float"

        if et in ("int64_t", "uint64_t"):
            req_key = "shared_int64_atomics_active" if is_shared else "int64_atomics_active"
            if not self._rt.get(req_key, False):
                raise RuntimeError(f"{fname} on {et} requires Vulkan shaderInt64Atomics ({req_key})")
            self._uses_int64 = True
            self._uses_int64_atomics = True
            ref = self._read_subscript(tname, idx_code)
            return f"{glsl_op}({ref}, {', '.join(vals)})", et

        if et in ("int", "uint"):
            ref = self._read_subscript(tname, idx_code)
            return f"{glsl_op}({ref}, {', '.join(vals)})", et

        raise SyntaxError(f"{fname} does not support buffer element type {et}")

    def _expr(self, node: ast.AST) -> Tuple[str, str]:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return ("true" if node.value else "false"), "bool"
            if isinstance(node.value, int):
                v = node.value
                if -(1 << 31) <= v <= (1 << 31) - 1:
                    return str(v), "int"
                if 0 <= v < (1 << 32):
                    return f"{v}u", "uint"
                if -(1 << 63) <= v <= (1 << 63) - 1:
                    self._uses_int64 = True
                    return f"{v}l", "int64_t"
                if 0 <= v < (1 << 64):
                    self._uses_int64 = True
                    return f"{v}ul", "uint64_t"
                raise SyntaxError(f"Integer literal {v} exceeds 64 bits")
            if isinstance(node.value, float):
                return repr(float(node.value)), "float"
            raise SyntaxError(f"Unsupported constant: {node.value!r}")

        if isinstance(node, ast.Name):
            if node.id in self.pc_map:
                return self.pc_map[node.id]
            return _safe_id(node.id), self.var_types.get(node.id, "float")

        if isinstance(node, ast.Subscript):
            raw_name = node.value.id if isinstance(node.value, ast.Name) else ""
            idx_code, _ = self._expr(node.slice)
            etype = self.buf_types.get(raw_name, "float")
            return self._read_subscript(raw_name, idx_code), etype

        if isinstance(node, ast.UnaryOp):
            val, vt = self._expr(node.operand)
            if isinstance(node.op, ast.USub):
                return f"(-{val})", vt
            if isinstance(node.op, ast.UAdd):
                return f"(+{val})", vt
            if isinstance(node.op, ast.Not):
                return f"(!({val}))", "bool"
            if isinstance(node.op, ast.Invert):
                return f"(~({val}))", vt
            raise SyntaxError(f"Unsupported unary op: {type(node.op)}")

        if isinstance(node, ast.BinOp):
            lc, lt = self._expr(node.left)
            rc, rt = self._expr(node.right)
            op = _binop_str(node.op)
            if isinstance(node.op, ast.FloorDiv):
                res_t = _common_numeric_type(lt, rt, ast.Add())
                if res_t in ("float", "double", "float16_t"):
                    res_t = "int"
                return f"({_cast_expr(lc, lt, res_t)} / {_cast_expr(rc, rt, res_t)})", res_t
            res_t = _common_numeric_type(lt, rt, node.op)
            self._mark_type(res_t)
            if isinstance(node.op, (ast.LShift, ast.RShift)):
                return f"({lc} {op} {_cast_expr(rc, rt, 'int')})", res_t
            return f"({_cast_expr(lc, lt, res_t)} {op} {_cast_expr(rc, rt, res_t)})", res_t

        if isinstance(node, ast.BoolOp):
            op = " && " if isinstance(node.op, ast.And) else " || "
            parts = [f"({self._expr(v)[0]})" for v in node.values]
            return f"({op.join(parts)})", "bool"

        if isinstance(node, ast.Compare):
            lc, lt = self._expr(node.left)
            comps = []
            cur_c, cur_t = lc, lt
            for op, comp in zip(node.ops, node.comparators):
                rc, rt = self._expr(comp)
                if cur_t != rt:
                    ct = _common_numeric_type(cur_t, rt)
                    c1, c2 = _cast_expr(cur_c, cur_t, ct), _cast_expr(rc, rt, ct)
                else:
                    c1, c2 = cur_c, rc
                comps.append(f"({c1} {_cmpop_str(op)} {c2})")
                cur_c, cur_t = rc, rt
            return f"({' && '.join(comps)})", "bool"

        if isinstance(node, ast.IfExp):
            cond, _ = self._expr(node.test)
            tc, tt = self._expr(node.body)
            fc, ft = self._expr(node.orelse)
            if tt == ft:
                return f"(({cond}) ? ({tc}) : ({fc}))", tt
            res_t = _common_numeric_type(tt, ft)
            return f"(({cond}) ? ({_cast_expr(tc, tt, res_t)}) : ({_cast_expr(fc, ft, res_t)}))", res_t

        if isinstance(node, ast.Call):
            fname: Optional[str] = None
            if isinstance(node.func, ast.Name):
                fname = node.func.id
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id in ("vnp", "np", "_np") and node.func.attr in _CAST_TYPES:
                    fname = node.func.attr

            if fname is not None:
                if fname in _INTRINSICS:
                    return _INTRINSICS[fname]
                if fname in _SUBGROUP_NULLARY:
                    code, rt, flag = _SUBGROUP_NULLARY[fname]
                    if flag == "basic":
                        self._uses_subgroup_basic = True
                    return code, rt
                if fname in ("shader_clock", "clock_subgroup"):
                    self._uses_int64 = True
                    self._uses_shader_clock_sg = True
                    return "clockARB()", "uint64_t"
                if fname in ("shader_clock_device", "clock_device"):
                    self._uses_int64 = True
                    self._uses_shader_clock_dev = True
                    return "clockRealtimeEXT()", "uint64_t"
                if fname in _SUBGROUP_UNARY_SAME:
                    if len(node.args) != 1:
                        raise SyntaxError(f"{fname} expects 1 argument")
                    fn_g, flag = _SUBGROUP_UNARY_SAME[fname]
                    if flag == "arithmetic":
                        self._uses_subgroup_arith = True
                    elif flag == "quad":
                        self._uses_subgroup_quad = True
                    ac, at = self._expr(node.args[0])
                    self._mark_type(at)
                    return f"{fn_g}({ac})", at
                if fname in _SUBGROUP_UNARY_BOOL:
                    if len(node.args) != 1:
                        raise SyntaxError(f"{fname} expects 1 argument")
                    fn_g, flag, force_bool = _SUBGROUP_UNARY_BOOL[fname]
                    if flag == "vote":
                        self._uses_subgroup_vote = True
                    elif flag == "quad_control":
                        self._uses_quad_control = True
                        self._uses_subgroup_quad = True
                        self._uses_subgroup_vote = True
                    ac, at = self._expr(node.args[0])
                    arg_s = _cast_expr(ac, at, "bool") if force_bool else ac
                    return f"{fn_g}({arg_s})", "bool"
                if fname in _SUBGROUP_BINARY_UINT:
                    if len(node.args) != 2:
                        raise SyntaxError(f"{fname} expects 2 arguments")
                    fn_g, flag = _SUBGROUP_BINARY_UINT[fname]
                    if flag == "shuffle":
                        self._uses_subgroup_shuffle = True
                    elif flag == "shuffle_rel":
                        self._uses_subgroup_shuffle_rel = True
                    elif flag == "quad":
                        self._uses_subgroup_quad = True
                    elif flag == "rotate":
                        self._uses_subgroup_rotate = True
                    vc, vt = self._expr(node.args[0])
                    ic, it = self._expr(node.args[1])
                    self._mark_type(vt)
                    return f"{fn_g}({vc}, {_cast_expr(ic, it, 'uint')})", vt
                if fname in ("subgroup_clustered_rotate", "subgroupClusteredRotate"):
                    if len(node.args) != 3:
                        raise SyntaxError(f"{fname} expects 3 arguments")
                    self._uses_subgroup_rotate = True
                    self._uses_subgroup_rotate_clustered = True
                    vc, vt = self._expr(node.args[0])
                    dc, dt = self._expr(node.args[1])
                    cc, ct = self._expr(node.args[2])
                    return f"subgroupClusteredRotate({vc}, {_cast_expr(dc, dt, 'uint')}, {_cast_expr(cc, ct, 'uint')})", vt
                if fname in _DERIV_FUNCS:
                    if len(node.args) != 1:
                        raise SyntaxError(f"{fname} expects 1 argument")
                    self._uses_compute_derivs = True
                    ac, at = self._expr(node.args[0])
                    return f"{_DERIV_FUNCS[fname]}({_cast_expr(ac, at, 'float')})", "float"
                if fname in _ATOMIC_FUNCS:
                    return self._emit_atomic_call(fname, node.args)
                if fname == "expect":
                    if len(node.args) != 2:
                        raise SyntaxError("expect(val, expected) expects 2 arguments")
                    vc, vt = self._expr(node.args[0])
                    ec, _ = self._expr(node.args[1])
                    if self._use_expect_assume:
                        return f"expectEXT({vc}, {ec})", vt
                    return f"({vc})", vt
                if fname in _CAST_TYPES:
                    if len(node.args) != 1:
                        raise SyntaxError(f"{fname}(x) expects 1 argument")
                    dst_t = _CAST_TYPES[fname]
                    self._mark_type(dst_t)
                    ac, at = self._expr(node.args[0])
                    return _cast_expr(ac, at, dst_t), dst_t
                if fname in _MATH_FUNCS:
                    evaluated = [self._expr(a) for a in node.args]
                    if fname in ("min", "max", "clamp", "abs", "sign") and evaluated:
                        res_t = evaluated[0][1]
                        for _, at in evaluated[1:]:
                            res_t = _common_numeric_type(res_t, at)
                        self._mark_type(res_t)
                        args_c = [_cast_expr(ac, at, res_t) if at != res_t else ac for ac, at in evaluated]
                        return f"{fname}({', '.join(args_c)})", res_t
                    res_t = "float"
                    for _, at in evaluated:
                        if at == "double":
                            res_t = "double"
                    args_c = [_cast_expr(ac, at, res_t) if res_t == "double" and at != "double" else ac for ac, at in evaluated]
                    return f"{fname}({', '.join(args_c)})", res_t
                raise SyntaxError(f"Unsupported function call '{fname}' in @vnp.kernel")

        raise SyntaxError(f"Unsupported expression in @vnp.kernel: {ast.dump(node)}")


_SPV_MEM_CACHE: Dict[str, bytes] = {}
_RESOLVED_TARGET_ENV: Optional[str] = None
_RESET_HOOK_REGISTERED: bool = False

# target_env -> (shaderc_env_version, shaderc_spirv_version, human_spirv_str)
_SPIRV_TARGET_SPECS: Dict[str, Tuple[int, int, str]] = {
    "vulkan1.4": ((1 << 22) | (4 << 12), 0x010600, "1.6"),
    "vulkan1.3": ((1 << 22) | (3 << 12), 0x010600, "1.6"),
    "vulkan1.2": ((1 << 22) | (2 << 12), 0x010500, "1.5"),
    "vulkan1.1": ((1 << 22) | (1 << 12), 0x010300, "1.3"),
}

_SHADERC_TARGET_ENV_VULKAN = 0
_SHADERC_GLSL_COMPUTE_SHADER = 2
_SHADERC_STATUS_SUCCESS = 0
_SHADERC_STATUS_CONFIG_ERROR = 8


def _reset_resolved_target_env() -> None:
    global _RESOLVED_TARGET_ENV
    _RESOLVED_TARGET_ENV = None


def resolve_spirv_target_env() -> str:
    """Return the active SPIR-V compiler target env (``vulkan1.4`` .. ``vulkan1.1``)."""
    override = (
        os.environ.get("VKOPS_SPIRV_TARGET_ENV")
        or ""
    ).strip().lower()
    if override:
        if override not in _SPIRV_TARGET_SPECS:
            raise ValueError(
                f"Unsupported VKOPS_SPIRV_TARGET_ENV={override!r}; "
                f"expected one of {tuple(_SPIRV_TARGET_SPECS)}"
            )
        return override

    global _RESOLVED_TARGET_ENV, _RESET_HOOK_REGISTERED
    if _RESOLVED_TARGET_ENV is not None:
        return _RESOLVED_TARGET_ENV

    try:
        from ._backend import VknDeviceCapabilitiesC, lib, register_device_reset_hook

        if not _RESET_HOOK_REGISTERED:
            register_device_reset_hook(_reset_resolved_target_env)
            _RESET_HOOK_REGISTERED = True

        caps = VknDeviceCapabilitiesC()
        rc = int(lib().vkn_device_capabilities(ctypes.byref(caps)))
        if rc == 0 and caps.effective_api_version:
            ver = int(caps.effective_api_version)
            major = (ver >> 22) & 0x7F
            minor = (ver >> 12) & 0x3FF
            if (major, minor) >= (1, 4):
                resolved = "vulkan1.4"
            elif (major, minor) >= (1, 3):
                resolved = "vulkan1.3"
            elif (major, minor) >= (1, 2):
                resolved = "vulkan1.2"
            else:
                resolved = "vulkan1.1"
            _RESOLVED_TARGET_ENV = resolved
            return resolved
    except Exception:
        pass
    return "vulkan1.1"


def _spv_cache_key(glsl_src: str, target_env: str) -> str:
    """Compute a memory/disk cache key partitioned by target environment."""
    digest = hashlib.sha256(f"{target_env}\0{glsl_src}".encode("utf-8")).hexdigest()
    return f"{target_env}_{digest}"


def _spv_cache_dir() -> Optional[Path]:
    env = os.environ.get("VKNUMPY_SPV_CACHE_DIR")
    if env == "":
        return None
    base = Path(env) if env else (Path.home() / ".cache" / "vknumbers" / "spv")
    try:
        base.mkdir(parents=True, exist_ok=True)
        return base
    except OSError:
        return None


class _ShadercBackend:
    """Thread-safe in-process libshaderc compiler loaded lazily via ctypes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._lib: Optional[ctypes.CDLL] = None
        self._compiler: Optional[int] = None
        self.library_path: Optional[str] = None

    @staticmethod
    def _candidate_paths() -> List[str]:
        cands: List[str] = []
        prefix = Path(sys.prefix)
        for rel in (
            prefix / "lib" / "libshaderc.so.1",
            prefix / "lib" / "libshaderc_shared.so.1",
            prefix / "lib" / "libshaderc.so",
            prefix / "lib" / "libshaderc_shared.so",
            prefix / "lib" / "libshaderc_shared.dylib",
            prefix / "lib" / "libshaderc.dylib",
            prefix / "Library" / "bin" / "shaderc_shared.dll",
        ):
            if rel.is_file():
                cands.append(str(rel))

        vk_sdk = os.environ.get("VULKAN_SDK")
        if vk_sdk:
            sdk_p = Path(vk_sdk)
            for rel in (
                sdk_p / "lib" / "libshaderc_shared.so.1",
                sdk_p / "lib" / "libshaderc_shared.so",
                sdk_p / "lib" / "libshaderc.so.1",
                sdk_p / "lib" / "libshaderc.so",
                sdk_p / "lib" / "libshaderc_shared.dylib",
                sdk_p / "Bin" / "shaderc_shared.dll",
            ):
                if rel.is_file():
                    cands.append(str(rel))

        for lib_name in ("shaderc_shared", "shaderc"):
            found = ctypes.util.find_library(lib_name)
            if found:
                cands.append(found)

        cands.extend(
            [
                "libshaderc.so.1",
                "libshaderc_shared.so.1",
                "libshaderc_shared.dylib",
                "shaderc_shared.dll",
            ]
        )
        # Preserve order while deduplicating
        deduped: List[str] = []
        seen = set()
        for item in cands:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped

    def _ensure_loaded_locked(self) -> bool:
        if self._loaded:
            return self._lib is not None and bool(self._compiler)
        self._loaded = True
        for path in self._candidate_paths():
            try:
                lib = ctypes.CDLL(path)
                if not hasattr(lib, "shaderc_compile_into_spv"):
                    continue
                lib.shaderc_compiler_initialize.argtypes = []
                lib.shaderc_compiler_initialize.restype = ctypes.c_void_p
                lib.shaderc_compiler_release.argtypes = [ctypes.c_void_p]
                lib.shaderc_compiler_release.restype = None

                lib.shaderc_compile_options_initialize.argtypes = []
                lib.shaderc_compile_options_initialize.restype = ctypes.c_void_p
                lib.shaderc_compile_options_release.argtypes = [ctypes.c_void_p]
                lib.shaderc_compile_options_release.restype = None
                lib.shaderc_compile_options_set_target_env.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_uint32,
                ]
                lib.shaderc_compile_options_set_target_env.restype = None
                lib.shaderc_compile_options_set_target_spirv.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                ]
                lib.shaderc_compile_options_set_target_spirv.restype = None

                lib.shaderc_compile_into_spv.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_void_p,
                ]
                lib.shaderc_compile_into_spv.restype = ctypes.c_void_p

                lib.shaderc_result_release.argtypes = [ctypes.c_void_p]
                lib.shaderc_result_release.restype = None
                lib.shaderc_result_get_compilation_status.argtypes = [ctypes.c_void_p]
                lib.shaderc_result_get_compilation_status.restype = ctypes.c_int
                lib.shaderc_result_get_length.argtypes = [ctypes.c_void_p]
                lib.shaderc_result_get_length.restype = ctypes.c_size_t
                lib.shaderc_result_get_bytes.argtypes = [ctypes.c_void_p]
                lib.shaderc_result_get_bytes.restype = ctypes.c_void_p
                lib.shaderc_result_get_error_message.argtypes = [ctypes.c_void_p]
                lib.shaderc_result_get_error_message.restype = ctypes.c_char_p

                compiler = lib.shaderc_compiler_initialize()
                if not compiler:
                    continue
                self._lib = lib
                self._compiler = compiler
                self.library_path = path
                atexit.register(self.close)
                return True
            except OSError:
                continue
        return False

    def available(self) -> bool:
        with self._lock:
            return self._ensure_loaded_locked()

    def close(self) -> None:
        with self._lock:
            if self._lib is not None and self._compiler:
                try:
                    self._lib.shaderc_compiler_release(self._compiler)
                except Exception:
                    pass
                self._compiler = None

    def compile(self, glsl_src: str, target_env: str) -> Optional[bytes]:
        vk_env_ver, spirv_ver, _ = _SPIRV_TARGET_SPECS[target_env]
        src_bytes = glsl_src.encode("utf-8")
        with self._lock:
            if not self._ensure_loaded_locked():
                return None
            assert self._lib is not None and self._compiler is not None
            lib = self._lib
            opts = lib.shaderc_compile_options_initialize()
            if not opts:
                return None
            res = None
            try:
                lib.shaderc_compile_options_set_target_env(
                    opts, _SHADERC_TARGET_ENV_VULKAN, vk_env_ver
                )
                lib.shaderc_compile_options_set_target_spirv(opts, spirv_ver)
                res = lib.shaderc_compile_into_spv(
                    self._compiler,
                    src_bytes,
                    len(src_bytes),
                    _SHADERC_GLSL_COMPUTE_SHADER,
                    b"kernel.comp",
                    b"main",
                    opts,
                )
                if not res:
                    return None
                status = int(lib.shaderc_result_get_compilation_status(res))
                if status == _SHADERC_STATUS_SUCCESS:
                    length = int(lib.shaderc_result_get_length(res))
                    ptr = lib.shaderc_result_get_bytes(res)
                    if not ptr or length < 20:
                        raise RuntimeError("shaderc returned empty SPIR-V output")
                    return ctypes.string_at(ptr, length)
                if status == _SHADERC_STATUS_CONFIG_ERROR:
                    # Older system libshaderc lacks support for newer Vulkan/SPIR-V target; allow fallback.
                    return None
                raw_err = lib.shaderc_result_get_error_message(res)
                err_msg = raw_err.decode("utf-8", errors="replace") if raw_err else ""
                raise RuntimeError(
                    f"GLSL -> SPIR-V compilation failed (shaderc status={status}):\n"
                    f"{err_msg}\n--- Generated GLSL ---\n{glsl_src}"
                )
            finally:
                if res:
                    lib.shaderc_result_release(res)
                lib.shaderc_compile_options_release(opts)


_SHADERC = _ShadercBackend()


def _compile_with_shaderc(glsl_src: str, target_env: str) -> Optional[bytes]:
    """Compile GLSL 450 compute shader source via in-process libshaderc if available."""
    return _SHADERC.compile(glsl_src, target_env)


def _find_glslang_compiler() -> str:
    """Locate glslangValidator / glslang executable on PATH or in VULKAN_SDK."""
    compiler = shutil.which("glslangValidator") or shutil.which("glslang")
    if compiler is None:
        vk_sdk = os.environ.get("VULKAN_SDK")
        if vk_sdk:
            for rel in (
                ("Bin", "glslangValidator.exe"),
                ("bin", "glslangValidator.exe"),
                ("bin", "glslangValidator"),
            ):
                cand = Path(vk_sdk).joinpath(*rel)
                if cand.is_file():
                    compiler = str(cand)
                    break
    if compiler is None:
        raise RuntimeError(
            "glslangValidator not found on PATH — install it with "
            "`sudo apt-get install glslang-tools` (Ubuntu/Debian/Colab), "
            "`winget install KhronosGroup.VulkanSDK` (Windows), or via `pixi install`."
        )
    return compiler


def _compile_with_glslang(glsl_src: str, target_env: str) -> bytes:
    """Compile GLSL 450 compute shader source via glslangValidator subprocess."""
    compiler = _find_glslang_compiler()
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "kernel.comp"
        spv_p = Path(td) / "kernel.spv"
        src_p.write_text(glsl_src, encoding="utf-8")
        proc = subprocess.run(
            [compiler, "-V", "--target-env", target_env, "-S", "comp", str(src_p), "-o", str(spv_p)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"GLSL -> SPIR-V compilation failed:\n{proc.stdout}\n{proc.stderr}\n--- Generated GLSL ---\n{glsl_src}"
            )
        return spv_p.read_bytes()


def shader_compiler_info() -> Dict[str, str]:
    """Return active GLSL -> SPIR-V compiler backend and capability-selected target."""
    env = resolve_spirv_target_env()
    _, _, spv_str = _SPIRV_TARGET_SPECS[env]
    mode = (
        os.environ.get("VKOPS_SHADER_COMPILER")
        or "auto"
    ).strip().lower()
    if mode != "glslang" and _SHADERC.available():
        return {
            "backend": "shaderc",
            "target_env": env,
            "spirv_version": spv_str,
            "library": _SHADERC.library_path or "",
        }
    try:
        compiler_path = _find_glslang_compiler()
    except RuntimeError:
        compiler_path = ""
    return {
        "backend": "glslang",
        "target_env": env,
        "spirv_version": spv_str,
        "library": compiler_path,
    }


def _compile_glsl_to_spirv(
    glsl_src: str,
    *,
    target_env: Optional[str] = None,
    use_cache: bool = True,
) -> bytes:
    """Compile GLSL 450 compute shader source to SPIR-V bytes (libshaderc or glslangValidator)."""
    env = target_env or resolve_spirv_target_env()
    if env not in _SPIRV_TARGET_SPECS:
        raise ValueError(f"Unsupported SPIR-V target_env={env!r}; expected one of {tuple(_SPIRV_TARGET_SPECS)}")

    key = _spv_cache_key(glsl_src, env)
    cpath: Optional[Path] = None
    if use_cache:
        cached = _SPV_MEM_CACHE.get(key)
        if cached is not None:
            return cached

        cdir = _spv_cache_dir()
        cpath = (cdir / f"{key}.spv") if cdir is not None else None
        if cpath is not None and cpath.is_file():
            try:
                data = cpath.read_bytes()
                if len(data) >= 20 and data[:4] in (b"\x03\x02\x23\x07", b"\x07\x23\x02\x03"):
                    _SPV_MEM_CACHE[key] = data
                    return data
            except OSError:
                pass

    mode = (
        os.environ.get("VKOPS_SHADER_COMPILER")
        or "auto"
    ).strip().lower()
    if mode == "auto":
        data = _compile_with_shaderc(glsl_src, env)
        if data is None:
            data = _compile_with_glslang(glsl_src, env)
    elif mode == "shaderc":
        data = _compile_with_shaderc(glsl_src, env)
        if data is None:
            raise RuntimeError(
                f"VKOPS_SHADER_COMPILER=shaderc requested, but libshaderc could not compile for {env}"
            )
    elif mode == "glslang":
        data = _compile_with_glslang(glsl_src, env)
    else:
        raise ValueError(
            f"Unsupported VKOPS_SHADER_COMPILER={mode!r}; expected 'auto', 'shaderc', or 'glslang'"
        )

    if len(data) < 20 or data[:4] not in (b"\x03\x02\x23\x07", b"\x07\x23\x02\x03"):
        raise RuntimeError("Shader compiler produced invalid SPIR-V header")

    if use_cache:
        _SPV_MEM_CACHE[key] = data
        if cpath is not None:
            try:
                tmp = cpath.with_suffix(f".tmp.{os.getpid()}")
                tmp.write_bytes(data)
                os.replace(tmp, cpath)
            except OSError:
                pass
    return data


class _AutodiffBackwardLauncher:
    """Subscriptable launcher ``kernel.backward[grid](*inputs, grad_out, *grad_inputs, *scalars, n)``."""

    def __init__(self, parent: "VulkanKernel") -> None:
        self._parent = parent

    def __getitem__(self, grid):
        if isinstance(grid, int):
            g = (grid, 1, 1)
        elif len(grid) == 2:
            g = (int(grid[0]), int(grid[1]), 1)
        elif len(grid) == 3:
            g = (int(grid[0]), int(grid[1]), int(grid[2]))
        else:
            raise ValueError(f"Grid must be int or 2/3-tuple, got {grid!r}")

        def _launch(*args, robustness: object = None):
            from ._backend import dispatch_spv_gpu
            from ._kernel_slang import pack_push_constants

            p = self._parent
            cur_env = resolve_spirv_target_env()
            if p._runtime_sig(cur_env) != p._compile_sig:
                p._compile_kernel()
            k_in = len(p._ad_diff_params)
            k_sc = len(p.scalar_params)
            expected = (2 * k_in + 1) + k_sc + 1
            if len(args) != expected:
                raise TypeError(f"{p.name}.backward expects {expected} arguments, got {len(args)}")
            bufs = list(args[: 2 * k_in + 1])
            scalars = args[2 * k_in + 1 : 2 * k_in + 1 + k_sc]
            n_val = int(args[-1])
            push_data = pack_push_constants(p._pc_fields, [*scalars, n_val])
            assert p.backward_spirv_bytes is not None
            dispatch_spv_gpu(
                p.backward_spirv_bytes,
                bufs,
                push_data,
                g,
                required_subgroup_size=p.required_subgroup_size,
                require_full_subgroups=p.require_full_subgroups,
                robustness=p.robustness if robustness is None else robustness,
            )

        return _launch


class VulkanKernel:
    """Compiled Python-syntax Vulkan compute kernel (inspectable AST, GLSL/Slang, & SPIR-V)."""

    def __init__(
        self,
        func,
        local_size: Tuple[int, int, int] = (64, 1, 1),
        *,
        required_subgroup_size: Optional[int] = None,
        require_full_subgroups: bool = False,
        fp_mode: str = "default",
        expect_assume: bool = False,
        robustness: object = "default",
        maximal_reconvergence: bool = False,
        derivative_group: Optional[str] = None,
        backend: str = "auto",
        autodiff: bool = False,
        structs: Optional[Sequence[type]] = None,
    ) -> None:
        from ._backend import _parse_robustness
        from ._spirv_rewrite import normalize_fp_mode

        self.func = func
        self.name = func.__name__
        self.local_size = tuple(int(x) for x in local_size)
        self.required_subgroup_size = (
            int(required_subgroup_size) if required_subgroup_size is not None else None
        )
        self.require_full_subgroups = bool(require_full_subgroups)
        self.fp_mode = normalize_fp_mode(fp_mode)
        self.expect_assume = bool(expect_assume)
        self.maximal_reconvergence = bool(maximal_reconvergence)
        self.derivative_group = derivative_group
        _parse_robustness(robustness)
        self.robustness = robustness
        self.backend = str(backend).strip().lower()
        if self.backend not in ("auto", "glsl", "slang"):
            raise ValueError(f"Unsupported backend={backend!r}; expected 'auto', 'glsl', or 'slang'")
        self.autodiff = bool(autodiff)
        self.structs = tuple(structs) if structs is not None else None

        self.python_source = textwrap.dedent(inspect.getsource(func))
        tree = ast.parse(self.python_source)
        func_def = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        self.ast_tree = func_def
        self.ast_dump = ast.dump(func_def, indent=2)
        self.active_backend = self._resolve_backend()
        self.glsl: Optional[str] = None
        self.slang: Optional[str] = None
        self.reflection: Optional[Dict[str, Any]] = None
        self.backward_spirv_bytes: Optional[bytes] = None
        self.backward: Optional[_AutodiffBackwardLauncher] = None
        self._ad_diff_params: List[Tuple[str, str]] = []
        self._ad_ret_type: str = "float"
        self._compile_sig: Optional[Tuple[Any, ...]] = None
        self._compile_kernel()

    def _resolve_backend(self) -> str:
        from ._kernel_slang import kernel_requires_slang

        needs_slang, reason = kernel_requires_slang(
            self.func,
            self.ast_tree,
            autodiff=self.autodiff,
            structs=self.structs,
        )
        if self.backend == "glsl":
            if needs_slang:
                raise ValueError(
                    f"@vnp.kernel {self.name!r} uses {reason}, which requires backend='slang' or backend='auto'"
                )
            return "glsl"
        if self.backend == "slang":
            return "slang"
        return "slang" if needs_slang else "glsl"

    def _runtime_sig(self, target_env: str) -> Tuple[Any, ...]:
        rt = _runtime_caps()
        return (
            self.active_backend,
            target_env,
            bool(rt.get("float_controls2_active", False)),
            bool(rt.get("expect_assume_active", False)),
            bool(rt.get("atomic_float32_add_active", False)),
            bool(rt.get("atomic_shared_float32_add_active", False)),
            bool(rt.get("atomic_float32_minmax_active", False)),
            bool(rt.get("atomic_shared_float32_minmax_active", False)),
            bool(rt.get("subgroup_rotate_active", False)),
            bool(rt.get("subgroup_rotate_clustered_active", False)),
            bool(rt.get("maximal_reconvergence_active", False)),
            bool(rt.get("quad_control_active", False)),
            bool(rt.get("compute_derivatives_quads_active", False)),
            bool(rt.get("compute_derivatives_linear_active", False)),
            bool(rt.get("shader_subgroup_clock_active", False)),
            bool(rt.get("shader_device_clock_active", False)),
        )

    def _compile_kernel(self) -> None:
        from ._spirv_rewrite import maybe_apply_float_controls2, strip_orphan_quad_derivatives

        cur_env = resolve_spirv_target_env()
        self.glsl = None
        self.slang = None
        self.reflection = None
        self.backward_spirv_bytes = None
        self.backward = None
        self._ad_diff_params = []

        if self.active_backend == "glsl":
            transpiler = _GLSLTranspiler(
                self.ast_tree,
                self.local_size,
                fp_mode=self.fp_mode,
                expect_assume=self.expect_assume,
                maximal_reconvergence=self.maximal_reconvergence,
                derivative_group=self.derivative_group,
            )
            self.glsl = transpiler.transpile()
            self.buf_params = transpiler.buf_params
            self.ptr_params = transpiler.ptr_params
            self.scalar_params = transpiler.scalar_params
            self._args_spec = transpiler.args_spec
            self._pc_fields = transpiler.pc_fields
            self.uses_bda = bool(transpiler._uses_bda)
            self.uses_native_atomic_float = bool(transpiler._uses_native_atomic_float)
            self.uses_subgroup_rotate = bool(transpiler._uses_subgroup_rotate)
            self.uses_maximal_reconvergence = bool(transpiler.maximal_reconvergence)
            self.uses_quad_control = bool(transpiler._uses_quad_control)
            self.uses_compute_derivatives = bool(transpiler.derivative_group)
            self.uses_shader_clock = bool(transpiler._uses_shader_clock_sg or transpiler._uses_shader_clock_dev)

            self._target_env = cur_env
            raw_spv = _compile_glsl_to_spirv(self.glsl, target_env=cur_env)
            self.spirv_bytes = maybe_apply_float_controls2(raw_spv, self.fp_mode)
            self._compile_sig = self._runtime_sig(cur_env)
            return

        from ._kernel_slang import _SlangAutodiffTranspiler, _SlangTranspiler, _collect_structs
        from .slang import compile_slang_with_reflection

        if self.autodiff:
            ad_t = _SlangAutodiffTranspiler(self.ast_tree, self.local_size)
            self.slang = ad_t.transpile()
            self.buf_params = ad_t.buf_params
            self.ptr_params = ad_t.ptr_params
            self.scalar_params = ad_t.scalar_params
            self._args_spec = ad_t.args_spec
            self._pc_fields = ad_t.pc_fields
            self._ad_diff_params = ad_t.diff_params
            self._ad_ret_type = ad_t.ret_type
            self.uses_bda = False
            self.uses_native_atomic_float = False
            self.uses_subgroup_rotate = False
            self.uses_maximal_reconvergence = False
            self.uses_quad_control = False
            self.uses_compute_derivatives = False
            self.uses_shader_clock = False

            self._target_env = cur_env
            fwd_spv, fwd_refl = compile_slang_with_reflection(
                self.slang, entry="fwd_main", target_env=cur_env, reflect=True
            )
            bwd_spv, bwd_refl = compile_slang_with_reflection(
                self.slang, entry="bwd_main", target_env=cur_env, reflect=True
            )
            self.spirv_bytes = maybe_apply_float_controls2(fwd_spv, self.fp_mode)
            self.backward_spirv_bytes = maybe_apply_float_controls2(bwd_spv, self.fp_mode)
            self.reflection = {"forward": fwd_refl, "backward": bwd_refl}
            self.backward = _AutodiffBackwardLauncher(self)
            self._compile_sig = self._runtime_sig(cur_env)
            return

        struct_defs = _collect_structs(self.func, self.ast_tree, self.structs)
        sl_t = _SlangTranspiler(
            self.ast_tree,
            self.local_size,
            fp_mode=self.fp_mode,
            expect_assume=self.expect_assume,
            maximal_reconvergence=self.maximal_reconvergence,
            derivative_group=self.derivative_group,
            struct_defs=struct_defs,
        )
        self.slang = sl_t.transpile()
        self.buf_params = sl_t.buf_params
        self.ptr_params = sl_t.ptr_params
        self.scalar_params = sl_t.scalar_params
        self._args_spec = sl_t.args_spec
        self._pc_fields = sl_t.pc_fields
        self.uses_bda = bool(sl_t._uses_bda)
        self.uses_native_atomic_float = bool(sl_t._uses_native_atomic_float)
        self.uses_subgroup_rotate = bool(sl_t._uses_subgroup_rotate)
        self.uses_maximal_reconvergence = bool(sl_t.maximal_reconvergence)
        self.uses_quad_control = bool(sl_t._uses_quad_control)
        self.uses_compute_derivatives = bool(sl_t.derivative_group)
        self.uses_shader_clock = bool(sl_t._uses_shader_clock_sg or sl_t._uses_shader_clock_dev)

        self._target_env = cur_env
        raw_spv, refl = compile_slang_with_reflection(
            self.slang, entry="main", target_env=cur_env, reflect=True
        )
        raw_spv = strip_orphan_quad_derivatives(raw_spv)
        self.spirv_bytes = maybe_apply_float_controls2(raw_spv, self.fp_mode)
        self.reflection = refl
        self._compile_sig = self._runtime_sig(cur_env)

    def _prepare_dispatch(self, args):
        cur_env = resolve_spirv_target_env()
        if self._runtime_sig(cur_env) != self._compile_sig:
            self._compile_kernel()

        expected = len(self._args_spec)
        if len(args) != expected:
            raise TypeError(f"{self.name} expects {expected} arguments, got {len(args)}")

        bufs = []
        pc_chunks: List[bytes] = []
        pc_pos = 0
        pc_idx = 0
        max_align = 1
        for arg_idx, kind, name, _ in self._args_spec:
            val = args[arg_idx]
            if kind == "buf":
                bufs.append(val)
                continue
            _, _, _, _, sz, sch, align = self._pc_fields[pc_idx]
            pc_idx += 1
            max_align = max(max_align, align)
            pad = (-pc_pos) & (align - 1)
            if pad:
                pc_chunks.append(b"\x00" * pad)
                pc_pos += pad
            if kind == "ptr":
                if isinstance(val, int):
                    addr = int(val)
                else:
                    addr = int(val.device_address)
                if addr == 0:
                    raise RuntimeError(f"Zero device_address for BDA pointer argument '{name}'")
                pc_chunks.append(struct.pack("<Q", addr))
            elif sch in ("f", "d"):
                pc_chunks.append(struct.pack(f"<{sch}", float(val)))
            else:
                pc_chunks.append(struct.pack(f"<{sch}", int(val)))
            pc_pos += sz
        tail = (-pc_pos) & (max_align - 1)
        if tail:
            pc_chunks.append(b"\x00" * tail)
        return bufs, b"".join(pc_chunks)

    def to_spirv(self, which: str = "forward") -> bytes:
        """Return this kernel's compiled SPIR-V module as bytes (recompiling if stale).

        Lets a kernel written in Python leave vkops: embed the module in a C++/Rust
        Vulkan application, or inspect it with ``vnp.describe_spirv`` / ``spirv-dis``.
        ``which="backward"`` returns the reverse-mode module of an ``autodiff=True`` kernel.
        """
        if which not in ("forward", "backward"):
            raise ValueError(f"which must be 'forward' or 'backward', got {which!r}")
        if self._runtime_sig(resolve_spirv_target_env()) != self._compile_sig:
            self._compile_kernel()
        data = self.spirv_bytes if which == "forward" else self.backward_spirv_bytes
        if data is None:
            raise RuntimeError(
                f"@vnp.kernel {self.name!r} has no {which} SPIR-V module"
                + (" (autodiff=True is required for 'backward')" if which == "backward" else "")
            )
        return bytes(data)

    @property
    def push_constant_size(self) -> int:
        """Bytes of push-constant data this kernel sends per dispatch."""
        pos = 0
        max_align = 1
        for _kind, _name, _typ, _logical, size, _fmt, align in self._pc_fields:
            max_align = max(max_align, int(align))
            pos += (-pos) & (int(align) - 1)
            pos += int(size)
        pos += (-pos) & (max_align - 1)
        return pos

    def stats(self) -> Dict[str, Any]:
        """Driver statistics for this kernel's compute pipeline.

        Requires ``VK_KHR_pipeline_executable_properties`` and one dispatch: the
        pipeline is created on first use. Returns a dict with one entry per
        executable (usually one) and a ``statistics`` list of name/description/value
        records such as registers, spills, LDS size and code size. Names are
        driver-specific.
        """
        from ._backend import pipeline_stats

        cur_env = resolve_spirv_target_env()
        if self._runtime_sig(cur_env) != self._compile_sig:
            self._compile_kernel()
        return pipeline_stats(self.spirv_bytes, len(self.buf_params), self.push_constant_size)

    def __getitem__(self, grid):
        """Return a launcher bound to workgroup grid ``gx`` or ``(gx, gy)`` or ``(gx, gy, gz)``."""
        if isinstance(grid, int):
            g = (grid, 1, 1)
        elif len(grid) == 2:
            g = (int(grid[0]), int(grid[1]), 1)
        elif len(grid) == 3:
            g = (int(grid[0]), int(grid[1]), int(grid[2]))
        else:
            raise ValueError(f"Grid must be int or 2/3-tuple, got {grid!r}")

        def _launch(*args, robustness: object = None):
            from ._backend import dispatch_spv_gpu
            from .advisor import record_op

            bufs, push_data = self._prepare_dispatch(args)
            n = int(bufs[0].size) if bufs else 0
            with record_op(self.name, n):
                dispatch_spv_gpu(
                    self.spirv_bytes,
                    bufs,
                    push_data,
                    g,
                    required_subgroup_size=self.required_subgroup_size,
                    require_full_subgroups=self.require_full_subgroups,
                    robustness=self.robustness if robustness is None else robustness,
                )

        return _launch

    def _resolve_ad_args(self, args: Tuple[Any, ...]):
        import vknumbers as _vnp

        if not self.autodiff:
            raise RuntimeError(f"@vnp.kernel {self.name!r} was not compiled with autodiff=True")
        k_in = len(self._ad_diff_params)
        k_sc = len(self.scalar_params)
        if len(args) != k_in + k_sc:
            raise TypeError(f"{self.name} expects {k_in + k_sc} arguments ({k_in} array + {k_sc} scalar), got {len(args)}")
        _np_map = {"float": _np.float32, "double": _np.float64, "float16_t": _np.float16}
        in_bufs = []
        for idx, (pname, et) in enumerate(self._ad_diff_params):
            dt = _np_map[et]
            arr = args[idx]
            g = arr if isinstance(arr, _vnp.ndarray) and arr.dtype == _np.dtype(dt) else _vnp.asarray(arr, dtype=dt)
            in_bufs.append(g.contiguous())
        out_shape = in_bufs[0].shape
        for g in in_bufs[1:]:
            if g.shape != out_shape:
                raise ValueError(f"Autodiff inputs must have matching shapes; got {out_shape} and {g.shape}")
        scalars = args[k_in:]
        out_dtype = _np_map[self._ad_ret_type]
        return in_bufs, scalars, out_shape, out_dtype, _np_map

    def forward(self, *args):
        """Allocate output and execute forward pass for an ``autodiff=True`` kernel."""
        import vknumbers as _vnp
        from ._backend import dispatch_spv_gpu
        from ._kernel_slang import pack_push_constants

        cur_env = resolve_spirv_target_env()
        if self._runtime_sig(cur_env) != self._compile_sig:
            self._compile_kernel()
        in_bufs, scalars, out_shape, out_dtype, _ = self._resolve_ad_args(args)
        out = _vnp.ndarray._empty_uninit(out_shape, out_dtype)
        n = int(in_bufs[0].size)
        if n > 0:
            gx = (n + self.local_size[0] - 1) // self.local_size[0]
            pc = pack_push_constants(self._pc_fields, [*scalars, n])
            dispatch_spv_gpu(
                self.spirv_bytes,
                [*in_bufs, out],
                pc,
                (gx, 1, 1),
                required_subgroup_size=self.required_subgroup_size,
                require_full_subgroups=self.require_full_subgroups,
                robustness=self.robustness,
            )
        return out

    def grad(self, *args, grad_out: Any = None):
        """Compute reverse-mode input gradients via Slang ``bwd_diff`` for ``autodiff=True``."""
        import vknumbers as _vnp
        from ._backend import dispatch_spv_gpu
        from ._kernel_slang import pack_push_constants

        cur_env = resolve_spirv_target_env()
        if self._runtime_sig(cur_env) != self._compile_sig:
            self._compile_kernel()
        in_bufs, scalars, out_shape, out_dtype, np_map = self._resolve_ad_args(args)
        if grad_out is None:
            gc = _vnp.ones(out_shape, dtype=out_dtype)
        else:
            g = grad_out if isinstance(grad_out, _vnp.ndarray) and grad_out.dtype == _np.dtype(out_dtype) else _vnp.asarray(grad_out, dtype=out_dtype)
            if g.shape != out_shape:
                raise ValueError(f"grad_out shape {g.shape} does not match output shape {out_shape}")
            gc = g.contiguous()
        grad_ins = [_vnp.ndarray._empty_uninit(out_shape, np_map[et]) for _, et in self._ad_diff_params]
        n = int(in_bufs[0].size)
        if n > 0:
            gx = (n + self.local_size[0] - 1) // self.local_size[0]
            pc = pack_push_constants(self._pc_fields, [*scalars, n])
            assert self.backward_spirv_bytes is not None
            dispatch_spv_gpu(
                self.backward_spirv_bytes,
                [*in_bufs, gc, *grad_ins],
                pc,
                (gx, 1, 1),
                required_subgroup_size=self.required_subgroup_size,
                require_full_subgroups=self.require_full_subgroups,
                robustness=self.robustness,
            )
        return grad_ins[0] if len(grad_ins) == 1 else tuple(grad_ins)

    def dispatch_indirect(
        self,
        indirect_buf,
        *args,
        indirect_offset: int = 0,
        robustness: object = None,
    ) -> None:
        """Dispatch this kernel using workgroup counts stored in ``indirect_buf`` (3x uint32)."""
        from ._backend import dispatch_spv_indirect_gpu

        bufs, push_data = self._prepare_dispatch(args)
        dispatch_spv_indirect_gpu(
            self.spirv_bytes,
            bufs,
            indirect_buf,
            indirect_offset=indirect_offset,
            push_data=push_data,
            required_subgroup_size=self.required_subgroup_size,
            require_full_subgroups=self.require_full_subgroups,
            robustness=self.robustness if robustness is None else robustness,
        )



def kernel_stats(kernel: "VulkanKernel") -> Dict[str, Any]:
    """Return driver pipeline statistics for a dispatched ``@vnp.kernel``."""
    if not isinstance(kernel, VulkanKernel):
        raise TypeError("kernel_stats() expects a @vnp.kernel object")
    return kernel.stats()


def kernel(
    local_size: Union[int, Tuple[int, ...], Any] = (64, 1, 1),
    *,
    required_subgroup_size: Optional[int] = None,
    require_full_subgroups: bool = False,
    fp_mode: str = "default",
    expect_assume: bool = False,
    robustness: object = "default",
    maximal_reconvergence: bool = False,
    derivative_group: Optional[str] = None,
    backend: str = "auto",
    autodiff: bool = False,
    structs: Optional[Sequence[type]] = None,
):
    """Decorator that compiles a Python function via GLSL 450 or Slang -> SPIR-V for zero-copy Vulkan execution."""
    if callable(local_size):
        # Used as @vnp.kernel without parentheses
        return VulkanKernel(local_size, local_size=(64, 1, 1))
    if isinstance(local_size, int):
        ls = (local_size, 1, 1)
    elif len(local_size) == 2:
        ls = (int(local_size[0]), int(local_size[1]), 1)
    else:
        ls = (int(local_size[0]), int(local_size[1]), int(local_size[2]))

    def _decorator(fn):
        return VulkanKernel(
            fn,
            local_size=ls,
            required_subgroup_size=required_subgroup_size,
            require_full_subgroups=require_full_subgroups,
            fp_mode=fp_mode,
            expect_assume=expect_assume,
            robustness=robustness,
            maximal_reconvergence=maximal_reconvergence,
            derivative_group=derivative_group,
            backend=backend,
            autodiff=autodiff,
            structs=structs,
        )

    return _decorator

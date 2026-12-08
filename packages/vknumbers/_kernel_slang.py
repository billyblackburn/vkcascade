"""vknumbers._kernel_slang: Python AST -> Slang -> SPIR-V transpilers for @vnp.kernel.

Supports all Vulkan compute features available in @vnp.kernel (zero-descriptor BDA
pointers, subgroup/wave ops & rotate, quad control, float/int64 atomics with CAS
fallback, compute derivatives, realtime clock, 8/16/64-bit dtypes) plus Slang-only
capabilities: Python @dataclass structs, bfloat16, and reverse-mode autodiff
(``@vnp.kernel(autodiff=True)`` via Slang ``[Differentiable]`` / ``bwd_diff``).
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import struct
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, get_type_hints

_SLANG_EXTRA_RESERVED = {
    "struct", "groupshared", "half", "matrix", "vector", "register",
    "namespace", "line", "point", "triangle", "sampler", "texture",
    "packoffset", "no_diff", "diffPair", "bwd_diff", "fwd_diff",
}

_SLANG_FIELD_TYPES: Dict[str, Tuple[str, int]] = {
    "float": ("float", 4),
    "float32": ("float", 4),
    "f32": ("float", 4),
    "double": ("double", 8),
    "float64": ("double", 8),
    "f64": ("double", 8),
    "float16": ("float16_t", 2),
    "float16_t": ("float16_t", 2),
    "f16": ("float16_t", 2),
    "bfloat16": ("bfloat16_t", 2),
    "bf16": ("bfloat16_t", 2),
    "int": ("int", 4),
    "int32": ("int", 4),
    "i32": ("int", 4),
    "uint": ("uint", 4),
    "uint32": ("uint", 4),
    "u32": ("uint", 4),
    "int64": ("int64_t", 8),
    "int64_t": ("int64_t", 8),
    "i64": ("int64_t", 8),
    "uint64": ("uint64_t", 8),
    "uint64_t": ("uint64_t", 8),
    "u64": ("uint64_t", 8),
    "int8": ("int8_t", 1),
    "int8_t": ("int8_t", 1),
    "i8": ("int8_t", 1),
    "uint8": ("uint8_t", 1),
    "uint8_t": ("uint8_t", 1),
    "u8": ("uint8_t", 1),
    "bool": ("bool", 4),
}

_SLANG_SUBGROUP_NULLARY: Dict[str, Tuple[str, str, str]] = {
    "subgroup_lane_id":       ("int(WaveGetLaneIndex())", "int", "basic"),
    "subgroup_invocation_id": ("int(WaveGetLaneIndex())", "int", "basic"),
    "subgroup_size":          ("int(WaveGetLaneCount())", "int", "basic"),
}

_SLANG_SUBGROUP_UNARY_SAME: Dict[str, Tuple[str, str]] = {
    "subgroup_add":                  ("WaveActiveSum",      "arithmetic"),
    "subgroupAdd":                   ("WaveActiveSum",      "arithmetic"),
    "subgroup_min":                  ("WaveActiveMin",      "arithmetic"),
    "subgroupMin":                   ("WaveActiveMin",      "arithmetic"),
    "subgroup_max":                  ("WaveActiveMax",      "arithmetic"),
    "subgroupMax":                   ("WaveActiveMax",      "arithmetic"),
    "subgroup_mul":                  ("WaveActiveProduct",  "arithmetic"),
    "subgroupMul":                   ("WaveActiveProduct",  "arithmetic"),
    "subgroup_exclusive_add":        ("WavePrefixSum",      "arithmetic"),
    "subgroupExclusiveAdd":          ("WavePrefixSum",      "arithmetic"),
    "subgroup_quad_swap_horizontal": ("QuadReadAcrossX",    "quad"),
    "subgroupQuadSwapHorizontal":    ("QuadReadAcrossX",    "quad"),
    "subgroup_quad_swap_vertical":   ("QuadReadAcrossY",    "quad"),
    "subgroupQuadSwapVertical":      ("QuadReadAcrossY",    "quad"),
    "subgroup_quad_swap_diagonal":   ("QuadReadAcrossDiagonal", "quad"),
    "subgroupQuadSwapDiagonal":      ("QuadReadAcrossDiagonal", "quad"),
}

_SLANG_SUBGROUP_UNARY_BOOL: Dict[str, Tuple[str, str, bool]] = {
    "subgroup_all":       ("WaveActiveAllTrue",  "vote",         True),
    "subgroupAll":        ("WaveActiveAllTrue",  "vote",         True),
    "subgroup_any":       ("WaveActiveAnyTrue",  "vote",         True),
    "subgroupAny":        ("WaveActiveAnyTrue",  "vote",         True),
    "subgroup_all_equal": ("WaveActiveAllEqual", "vote",         False),
    "subgroupAllEqual":   ("WaveActiveAllEqual", "vote",         False),
    "subgroup_quad_all":  ("QuadAll",            "quad_control", True),
    "subgroupQuadAll":    ("QuadAll",            "quad_control", True),
    "subgroup_quad_any":  ("QuadAny",            "quad_control", True),
    "subgroupQuadAny":    ("QuadAny",            "quad_control", True),
}

_SLANG_SUBGROUP_BINARY_UINT: Dict[str, Tuple[str, str]] = {
    "subgroup_shuffle":        ("WaveReadLaneAt", "shuffle"),
    "subgroupShuffle":         ("WaveReadLaneAt", "shuffle"),
    "subgroup_quad_broadcast": ("QuadReadLaneAt", "quad"),
    "subgroupQuadBroadcast":   ("QuadReadLaneAt", "quad"),
    "subgroup_rotate":         ("WaveRotate",     "rotate"),
    "subgroupRotate":          ("WaveRotate",     "rotate"),
}

_SLANG_DERIV_FUNCS: Dict[str, str] = {
    "dfdx": "ddx", "dFdx": "ddx",
    "dfdy": "ddy", "dFdy": "ddy",
    "dfdx_fine": "ddx_fine", "dFdxFine": "ddx_fine",
    "dfdy_fine": "ddy_fine", "dFdyFine": "ddy_fine",
    "fwidth": "fwidth",
}

_SLANG_ATOMIC_OPS: Dict[str, Tuple[str, str, int]] = {
    "atomic_add":       ("InterlockedAdd",             "add",      2),
    "atomicAdd":        ("InterlockedAdd",             "add",      2),
    "atomic_min":       ("InterlockedMin",             "min",      2),
    "atomicMin":        ("InterlockedMin",             "min",      2),
    "atomic_max":       ("InterlockedMax",             "max",      2),
    "atomicMax":        ("InterlockedMax",             "max",      2),
    "atomic_exchange":  ("InterlockedExchange",        "exchange", 2),
    "atomicExchange":   ("InterlockedExchange",        "exchange", 2),
    "atomic_comp_swap": ("InterlockedCompareExchange", "cas",      3),
    "atomicCompSwap":   ("InterlockedCompareExchange", "cas",      3),
}

_SLANG_ONLY_BUF_ANN: Dict[str, str] = {
    "bf16": "bfloat16_t", "bf16_buf": "bfloat16_t", "bfloat16_buf": "bfloat16_t",
}
_SLANG_ONLY_PTR_ANN: Dict[str, Tuple[str, int]] = {
    "bf16_ptr": ("bfloat16_t", 2), "ptr_bf16": ("bfloat16_t", 2), "bfloat16_ptr": ("bfloat16_t", 2),
}


def _slang_id(name: str) -> str:
    from .kernel import _safe_id

    s = _safe_id(name)
    if s in _SLANG_EXTRA_RESERVED and not s.startswith("_"):
        return f"_{s}"
    return s


def _ann_str(ann: Optional[ast.AST]) -> Optional[str]:
    if ann is None:
        return None
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        return ann.value
    if isinstance(ann, ast.Attribute):
        return ann.attr
    return None


def _strip_ptr_ann(ann: str) -> Optional[str]:
    if ann.endswith("_ptr"):
        return ann[:-4]
    if ann.startswith("ptr_"):
        return ann[4:]
    return None


def _normalize_field_type(raw: Any) -> Tuple[str, int]:
    if isinstance(raw, type):
        name = raw.__name__
    else:
        name = str(raw).strip()
        if "." in name:
            name = name.rsplit(".", 1)[-1]
    if name in _SLANG_FIELD_TYPES:
        return _SLANG_FIELD_TYPES[name]
    raise SyntaxError(f"Unsupported struct field type {raw!r} in Slang @vnp.kernel")


def _collect_structs(
    func: Any,
    func_def: ast.FunctionDef,
    explicit_structs: Optional[Sequence[type]] = None,
) -> Dict[str, Tuple[List[Tuple[str, str]], int]]:
    """Collect Python @dataclass definitions used by ``func`` -> ``{name: ([(fname, slang_t)], align)}``."""
    ns: Dict[str, Any] = {}
    if func is not None:
        try:
            cv = inspect.getclosurevars(func)
            ns.update(cv.nonlocals)
            ns.update(cv.globals)
        except Exception:
            pass
        if getattr(func, "__globals__", None):
            ns.update(func.__globals__)

    by_name: Dict[str, type] = {}
    for cls in explicit_structs or ():
        if not dataclasses.is_dataclass(cls):
            raise TypeError(f"structs= entries must be @dataclass types, got {cls!r}")
        by_name[cls.__name__] = cls

    # Also resolve dataclasses named in parameter annotations (e.g. Particle, Particle_ptr, ptr_Particle)
    for arg in func_def.args.args:
        ann = _ann_str(arg.annotation)
        if not ann:
            continue
        candidates = [ann]
        base = _strip_ptr_ann(ann)
        if base:
            candidates.append(base)
        for cand in candidates:
            obj = ns.get(cand)
            if obj is not None and dataclasses.is_dataclass(obj):
                by_name[cand] = obj

    result: Dict[str, Tuple[List[Tuple[str, str]], int]] = {}
    for sname, cls in by_name.items():
        hints: Dict[str, Any] = {}
        try:
            hints = get_type_hints(cls, localns=ns)
        except Exception:
            hints = dict(getattr(cls, "__annotations__", {}))
        fields_spec: List[Tuple[str, str]] = []
        max_align = 1
        for f in dataclasses.fields(cls):
            raw_t = hints.get(f.name, f.type)
            sl_t, align = _normalize_field_type(raw_t)
            fields_spec.append((f.name, sl_t))
            max_align = max(max_align, align)
        if not fields_spec:
            raise ValueError(f"Dataclass struct '{sname}' must have at least one field")
        result[sname] = (fields_spec, max_align)
    return result


def kernel_requires_slang(
    func: Any,
    func_def: ast.FunctionDef,
    *,
    autodiff: bool = False,
    structs: Optional[Sequence[type]] = None,
) -> Tuple[bool, str]:
    """Return ``(True, reason)`` if a @vnp.kernel requires the Slang backend."""
    if autodiff:
        return True, "autodiff=True"
    if structs:
        return True, "structs="
    collected = _collect_structs(func, func_def, None)
    if collected:
        return True, f"@dataclass struct ({', '.join(collected)})"
    for arg in func_def.args.args:
        ann = _ann_str(arg.annotation)
        if ann and (ann in _SLANG_ONLY_BUF_ANN or ann in _SLANG_ONLY_PTR_ANN or "bfloat16" in ann or "bf16" in ann):
            return True, f"dtype annotation '{ann}'"
    return False, ""


def _slang_lit_float(val: float, as_double: bool = False) -> str:
    rep = repr(float(val))
    if as_double:
        return f"double({rep})"
    if rep in ("inf", "-inf", "nan"):
        return rep
    return f"{rep}f"


class _SlangBaseTranspiler:
    """Shared Python AST -> Slang expression/statement translator."""

    def __init__(self) -> None:
        self.var_types: Dict[str, str] = {}
        self.pc_map: Dict[str, Tuple[str, str]] = {}
        self.buf_types: Dict[str, str] = {}
        self._ptr_info: Dict[str, Tuple[str, int]] = {}
        self._shared_names: Set[str] = set()
        self._cas_f32_targets: Set[str] = set()
        self._struct_defs: Dict[str, Tuple[List[Tuple[str, str]], int]] = {}
        self._struct_fields: Dict[str, Dict[str, str]] = {}
        self.body_lines: List[str] = []
        self._stmt_prefix: List[str] = []
        self._tmp_counter = 0

    def _next_tmp(self, prefix: str = "_vkn_t") -> str:
        name = f"{prefix}_{self._tmp_counter}"
        self._tmp_counter += 1
        return name

    def _emit_struct_decls(self) -> List[str]:
        out: List[str] = []
        for sname, (fields_spec, _) in self._struct_defs.items():
            out.append(f"struct {_slang_id(sname)} {{")
            for fname, sl_t in fields_spec:
                out.append(f"    {sl_t} {_slang_id(fname)};")
            out.append("};")
        return out


class _SlangTranspiler(_SlangBaseTranspiler):
    """Translates a Python AST compute kernel into Slang 2026+ compute shader source."""

    def __init__(
        self,
        func_def: ast.FunctionDef,
        local_size: Tuple[int, int, int],
        *,
        fp_mode: str = "default",
        expect_assume: bool = False,
        maximal_reconvergence: bool = False,
        derivative_group: Optional[str] = None,
        struct_defs: Optional[Dict[str, Tuple[List[Tuple[str, str]], int]]] = None,
    ) -> None:
        from .kernel import (
            _BUF_ANN,
            _PTR_ALIGN,
            _PTR_ANN,
            _SCALAR_ANN,
            _runtime_caps,
        )
        from ._spirv_rewrite import normalize_fp_mode

        super().__init__()
        self.func_def = func_def
        self.local_size = local_size
        self.fp_mode = normalize_fp_mode(fp_mode)
        self.expect_assume = bool(expect_assume)
        self._rt = _runtime_caps()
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

        self._struct_defs = dict(struct_defs or {})
        self._struct_fields = {
            sn: {fn: ft for fn, ft in fs}
            for sn, (fs, _) in self._struct_defs.items()
        }

        self.args_spec: List[Tuple[int, str, str, str]] = []
        self.buf_params: List[Tuple[str, str]] = []
        self.ptr_params: List[Tuple[str, str, int]] = []
        self.scalar_params: List[Tuple[str, str]] = []
        self.pc_fields: List[Tuple[str, str, str, str, int, str, int]] = []
        self.shared_decls: List[str] = []

        self._uses_bda = False
        self._uses_native_atomic_float = False
        self._uses_subgroup_rotate = False
        self._uses_subgroup_rotate_clustered = False
        self._uses_quad_control = False
        self._uses_shader_clock_sg = False
        self._uses_shader_clock_dev = False
        self._uses_compute_derivs = False

        for idx, arg in enumerate(func_def.args.args):
            ann = _ann_str(arg.annotation)
            if ann in _SCALAR_ANN:
                lt, pc_t, sz, sch = _SCALAR_ANN[ann]
                self.scalar_params.append((arg.arg, lt))
                self.args_spec.append((idx, "scalar", arg.arg, lt))
                self.pc_fields.append(("scalar", arg.arg, lt, pc_t, sz, sch, sz))
                acc = f"pc.{_slang_id(arg.arg)}" if lt == pc_t else f"{lt}(pc.{_slang_id(arg.arg)})"
                self.pc_map[arg.arg] = (acc, lt)
            elif isinstance(ann, str) and (ann in _PTR_ANN or ann in _SLANG_ONLY_PTR_ANN):
                if ann in _PTR_ANN:
                    et = _PTR_ANN[ann]
                    align = _PTR_ALIGN[et]
                else:
                    et, align = _SLANG_ONLY_PTR_ANN[ann]
                self.ptr_params.append((arg.arg, et, align))
                self.args_spec.append((idx, "ptr", arg.arg, et))
                self.pc_fields.append(("ptr", arg.arg, "uint64_t", f"{et}*", 8, "Q", 8))
                self.pc_map[arg.arg] = (f"pc.{_slang_id(arg.arg)}", et)
                self._ptr_info[arg.arg] = (et, align)
                self._uses_bda = True
            elif isinstance(ann, str) and _strip_ptr_ann(ann) in self._struct_defs:
                sname = _strip_ptr_ann(ann)
                assert sname is not None
                _, align = self._struct_defs[sname]
                self.ptr_params.append((arg.arg, sname, align))
                self.args_spec.append((idx, "ptr", arg.arg, sname))
                self.pc_fields.append(("ptr", arg.arg, "uint64_t", f"{_slang_id(sname)}*", 8, "Q", 8))
                self.pc_map[arg.arg] = (f"pc.{_slang_id(arg.arg)}", sname)
                self._ptr_info[arg.arg] = (sname, align)
                self._uses_bda = True
            elif isinstance(ann, str) and ann in self._struct_defs:
                self.buf_params.append((arg.arg, ann))
                self.args_spec.append((idx, "buf", arg.arg, ann))
            elif ann in _SLANG_ONLY_BUF_ANN:
                et = _SLANG_ONLY_BUF_ANN[ann]
                self.buf_params.append((arg.arg, et))
                self.args_spec.append((idx, "buf", arg.arg, et))
            elif ann in _BUF_ANN:
                et = _BUF_ANN[ann]
                self.buf_params.append((arg.arg, et))
                self.args_spec.append((idx, "buf", arg.arg, et))
            else:
                raise SyntaxError(f"Unsupported parameter annotation {ann!r} on '{arg.arg}' in @vnp.kernel (Slang)")

        self.buf_types = {name: et for name, et in self.buf_params}
        for name, (et, _) in self._ptr_info.items():
            self.buf_types[name] = et

        self._cas_helpers: Dict[str, str] = {}

    def _pre_scan_statements(self) -> None:
        from .kernel import _ATOMIC_FUNCS, _SHARED_ELEM_TYPES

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
                shared_types[node.targets[0].id] = _SHARED_ELEM_TYPES.get(raw_et, raw_et)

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
        safe = _slang_id(tname)
        key = f"{tname}__{kind}"
        fn_name = f"_vkn_cas_{kind}_{safe}"
        if key in self._cas_helpers:
            return fn_name

        if is_ptr:
            target_expr = "addr[idx]"
            sig_args = "uint* addr, int idx"
        else:
            target_expr = f"_raw_{safe}[idx]"
            sig_args = "int idx"

        if kind == "add":
            fn = (
                f"float {fn_name}({sig_args}, float val) {{\n"
                f"    uint old_u = {target_expr};\n"
                f"    if (val == 0.0f) return asfloat(old_u);\n"
                f"    for (;;) {{\n"
                f"        uint next_u = asuint(asfloat(old_u) + val);\n"
                f"        uint prev;\n"
                f"        InterlockedCompareExchange({target_expr}, old_u, next_u, prev);\n"
                f"        if (prev == old_u) return asfloat(old_u);\n"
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
                f"        float cur_f = asfloat(old_u);\n"
                f"        uint next_u = asuint({cmp_op}(cur_f, val));\n"
                f"        uint prev;\n"
                f"        InterlockedCompareExchange({target_expr}, old_u, next_u, prev);\n"
                f"        if (prev == old_u) return cur_f;\n"
                f"        old_u = prev;\n"
                f"    }}\n"
                f"}}"
            )
        elif kind == "exchange":
            fn = (
                f"float {fn_name}({sig_args}, float val) {{\n"
                f"    uint prev;\n"
                f"    InterlockedExchange({target_expr}, asuint(val), prev);\n"
                f"    return asfloat(prev);\n"
                f"}}"
            )
        else:
            fn = (
                f"float {fn_name}({sig_args}, float cmp_v, float val) {{\n"
                f"    uint prev;\n"
                f"    InterlockedCompareExchange({target_expr}, asuint(cmp_v), asuint(val), prev);\n"
                f"    return asfloat(prev);\n"
                f"}}"
            )
        self._cas_helpers[key] = fn
        return fn_name

    def transpile(self) -> str:
        self._pre_scan_statements()
        for stmt in self.func_def.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            self._emit_stmt(stmt, indent=1)

        if self._uses_shader_clock_sg or self._uses_shader_clock_dev:
            if not self._rt.get("shader_device_clock_active", False):
                raise RuntimeError("shader_clock()/shader_clock_device() on Slang requires Vulkan VK_KHR_shader_clock (shaderDeviceClock)")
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
        lines: List[str] = []
        lines.extend(self._emit_struct_decls())
        if self._struct_defs:
            lines.append("")

        for idx, (bname, etype) in enumerate(self.buf_params):
            sb = _slang_id(bname)
            if bname in self._cas_f32_targets:
                lines.append(f"[[vk::binding({idx}, 0)]] RWStructuredBuffer<uint> _raw_{sb};")
            else:
                sl_t = _slang_id(etype) if etype in self._struct_defs else etype
                lines.append(f"[[vk::binding({idx}, 0)]] RWStructuredBuffer<{sl_t}> {sb};")

        if self.pc_fields:
            lines.append("")
            lines.append("struct PC {")
            for kind, fname, _, pc_t, _, _, _ in self.pc_fields:
                sf = _slang_id(fname)
                if kind == "ptr" and fname in self._cas_f32_targets:
                    lines.append(f"    uint* {sf};")
                else:
                    lines.append(f"    {pc_t} {sf};")
            lines.append("};")
            lines.append("[[vk::push_constant]] PC pc;")

        if self.shared_decls:
            lines.append("")
            lines.extend(self.shared_decls)

        if self._uses_shader_clock_sg or self._uses_shader_clock_dev:
            lines.extend([
                "",
                "uint64_t _vkn_read_clock() {",
                "    uint2 _c = getRealtimeClock();",
                "    return (uint64_t(_c.y) << 32) | uint64_t(_c.x);",
                "}",
            ])

        if self._cas_helpers:
            lines.append("")
            lines.extend(self._cas_helpers.values())

        lines.append("")
        lines.append('[shader("compute")]')
        lines.append(f"[numthreads({lx}, {ly}, {lz})]")
        if self.maximal_reconvergence:
            lines.append("[MaximallyReconverges]")
        if self.derivative_group == "quads":
            lines.append("[DerivativeGroupQuads]")
        elif self.derivative_group == "linear":
            lines.append("[DerivativeGroupLinear]")
        lines.append(
            "void main(uint3 _vkn_gid : SV_DispatchThreadID, "
            "uint3 _vkn_lid : SV_GroupThreadID, "
            "uint3 _vkn_wid : SV_GroupID) {"
        )
        lines.extend(self.body_lines)
        lines.append("}")
        return "\n".join(lines) + "\n"

    def _subscript_expr(self, raw_name: str, idx_code: str) -> str:
        safe = _slang_id(raw_name)
        if raw_name in self._cas_f32_targets:
            if raw_name in self._ptr_info:
                return f"asfloat(pc.{safe}[{idx_code}])"
            return f"asfloat(_raw_{safe}[{idx_code}])"
        if raw_name in self._ptr_info:
            return f"pc.{safe}[{idx_code}]"
        return f"{safe}[{idx_code}]"

    def _lvalue_expr(self, node: ast.AST) -> Tuple[str, str, Optional[str]]:
        """Return ``(slang_lvalue, element_type, cas_target_name_or_none)``."""
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            raw = node.value.id
            idx_code, _ = self._expr(node.slice)
            et = self.buf_types.get(raw, "float")
            safe = _slang_id(raw)
            if raw in self._cas_f32_targets:
                raw_ref = f"pc.{safe}[{idx_code}]" if raw in self._ptr_info else f"_raw_{safe}[{idx_code}]"
                return raw_ref, "float", raw
            ref = f"pc.{safe}[{idx_code}]" if raw in self._ptr_info else f"{safe}[{idx_code}]"
            return ref, et, None
        if isinstance(node, ast.Attribute):
            obj_c, obj_t = self._expr(node.value)
            if obj_t not in self._struct_fields or node.attr not in self._struct_fields[obj_t]:
                raise SyntaxError(f"Unknown field '{node.attr}' on type '{obj_t}' in Slang @vnp.kernel")
            ft = self._struct_fields[obj_t][node.attr]
            return f"{obj_c}.{_slang_id(node.attr)}", ft, None
        if isinstance(node, ast.Name):
            return _slang_id(node.id), self.var_types.get(node.id, "float"), None
        raise SyntaxError(f"Unsupported assignment target: {ast.dump(node)}")

    def _flush_prefix(self, pad: str) -> None:
        for line in self._stmt_prefix:
            self.body_lines.append(f"{pad}{line}")
        self._stmt_prefix.clear()

    def _emit_stmt(self, stmt: ast.AST, indent: int) -> None:
        from .kernel import _SHARED_ELEM_TYPES, _binop_str, _cast_expr, _common_numeric_type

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
            safe = _slang_id(name)
            sz = int(ast.literal_eval(stmt.value.args[0]))
            raw_et = "float"
            if len(stmt.value.args) > 1:
                raw_et = str(ast.literal_eval(stmt.value.args[1]))
            etype = _SHARED_ELEM_TYPES.get(raw_et, raw_et)
            self._shared_names.add(name)
            self.buf_types[name] = etype
            if name in self._cas_f32_targets:
                self.shared_decls.append(f"groupshared uint _raw_{safe}[{sz}];")
            else:
                self.shared_decls.append(f"groupshared {etype} {safe}[{sz}];")
            return

        if isinstance(stmt, ast.Assign):
            assert len(stmt.targets) == 1, "Only single-target assignment is supported"
            tgt = stmt.targets[0]
            rhs_code, rhs_t = self._expr(stmt.value)
            if isinstance(tgt, ast.Name):
                vname = tgt.id
                sv = _slang_id(vname)
                if vname not in self.var_types:
                    self.var_types[vname] = rhs_t
                    self._flush_prefix(pad)
                    self.body_lines.append(f"{pad}{rhs_t} {sv} = {rhs_code};")
                else:
                    lhs_t = self.var_types[vname]
                    self._flush_prefix(pad)
                    self.body_lines.append(f"{pad}{sv} = {_cast_expr(rhs_code, rhs_t, lhs_t)};")
            else:
                lhs_code, lhs_t, cas_name = self._lvalue_expr(tgt)
                val_c = _cast_expr(rhs_code, rhs_t, lhs_t)
                self._flush_prefix(pad)
                if cas_name is not None:
                    self.body_lines.append(f"{pad}{lhs_code} = asuint({val_c});")
                else:
                    self.body_lines.append(f"{pad}{lhs_code} = {val_c};")

        elif isinstance(stmt, ast.AugAssign):
            op = _binop_str(stmt.op)
            rhs_code, rhs_t = self._expr(stmt.value)
            lhs_code, lhs_t, cas_name = self._lvalue_expr(stmt.target)
            self._flush_prefix(pad)
            if cas_name is not None:
                cur_val = f"asfloat({lhs_code})"
                new_val = _cast_expr(f"({cur_val} {op} {_cast_expr(rhs_code, rhs_t, 'float')})", "float", "float")
                self.body_lines.append(f"{pad}{lhs_code} = asuint({new_val});")
            elif rhs_t != lhs_t:
                ct = _common_numeric_type(lhs_t, rhs_t, stmt.op)
                self.body_lines.append(
                    f"{pad}{lhs_code} = {_cast_expr(f'({_cast_expr(lhs_code, lhs_t, ct)} {op} {_cast_expr(rhs_code, rhs_t, ct)})', ct, lhs_t)};"
                )
            else:
                self.body_lines.append(f"{pad}{lhs_code} {op}= {rhs_code};")

        elif isinstance(stmt, ast.If):
            cond, _ = self._expr(stmt.test)
            self._flush_prefix(pad)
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
                raise SyntaxError("Only `for i in range(...)` loops are supported in Slang @vnp.kernel")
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
            svar = _slang_id(ivar)
            self._flush_prefix(pad)
            self.body_lines.append(f"{pad}for (int {svar} = {start_c}; {svar} < {stop_c}; {svar} += {step_c}) {{")
            for s in stmt.body:
                self._emit_stmt(s, indent + 1)
            self.body_lines.append(f"{pad}}}")

        elif isinstance(stmt, ast.While):
            cond, _ = self._expr(stmt.test)
            self._flush_prefix(pad)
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
            fn = stmt.value.func
            fname = fn.id if isinstance(fn, ast.Name) else None
            if fname == "barrier":
                self.body_lines.append(f"{pad}GroupMemoryBarrierWithGroupSync();")
            elif fname in ("subgroup_barrier", "subgroupBarrier"):
                self.body_lines.append(f"{pad}GroupMemoryBarrier();")
            elif fname == "assume":
                cond_c, _ = self._expr(stmt.value.args[0])
                self._flush_prefix(pad)
                self.body_lines.append(f"{pad}/* assume({cond_c}); */")
            elif fname in _SLANG_ATOMIC_OPS:
                stmt_c = self._emit_atomic_call(fname, stmt.value.args, capture_ret=False)
                self._flush_prefix(pad)
                self.body_lines.append(f"{pad}{stmt_c};")
            else:
                c, _ = self._expr(stmt.value)
                self._flush_prefix(pad)
                self.body_lines.append(f"{pad}{c};")
        else:
            raise SyntaxError(f"Unsupported statement in Slang @vnp.kernel: {ast.dump(stmt)}")

    def _emit_atomic_call(self, fname: str, args: List[ast.AST], *, capture_ret: bool = True) -> Any:
        from .kernel import _cast_expr

        sl_op, kind, nargs = _SLANG_ATOMIC_OPS[fname]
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
        safe = _slang_id(tname)

        vals = [_cast_expr(*self._expr(a), et) for a in args[1:]]

        if et == "float":
            if tname in self._cas_f32_targets:
                fn = self._emit_cas_helper(tname, kind)
                call = f"{fn}(pc.{safe}, int({idx_code}), {', '.join(vals)})" if is_ptr else f"{fn}(int({idx_code}), {', '.join(vals)})"
                return (call, "float") if capture_ret else call
            self._uses_native_atomic_float = True
            ref = f"pc.{safe}[{idx_code}]" if is_ptr else f"{safe}[{idx_code}]"
            if not capture_ret:
                return f"{sl_op}({ref}, {', '.join(vals)})"
            tmp = self._next_tmp("_vkn_at")
            self._stmt_prefix.append(f"float {tmp};")
            self._stmt_prefix.append(f"{sl_op}({ref}, {', '.join(vals)}, {tmp});")
            return tmp, "float"

        if et in ("int64_t", "uint64_t"):
            req_key = "shared_int64_atomics_active" if is_shared else "int64_atomics_active"
            if not self._rt.get(req_key, False):
                raise RuntimeError(f"{fname} on {et} requires Vulkan shaderInt64Atomics ({req_key})")
        elif et not in ("int", "uint"):
            raise SyntaxError(f"{fname} does not support buffer element type {et}")

        ref = f"pc.{safe}[{idx_code}]" if is_ptr else f"{safe}[{idx_code}]"
        if not capture_ret:
            return f"{sl_op}({ref}, {', '.join(vals)})"
        tmp = self._next_tmp("_vkn_at")
        self._stmt_prefix.append(f"{et} {tmp};")
        self._stmt_prefix.append(f"{sl_op}({ref}, {', '.join(vals)}, {tmp});")
        return tmp, et

    def _expr(self, node: ast.AST) -> Tuple[str, str]:
        from .kernel import (
            _CAST_TYPES,
            _MATH_FUNCS,
            _binop_str,
            _cast_expr,
            _cmpop_str,
            _common_numeric_type,
        )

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
                    return f"{v}ll", "int64_t"
                if 0 <= v < (1 << 64):
                    return f"{v}ull", "uint64_t"
                raise SyntaxError(f"Integer literal {v} exceeds 64 bits")
            if isinstance(node.value, float):
                return repr(float(node.value)), "float"
            raise SyntaxError(f"Unsupported constant: {node.value!r}")

        if isinstance(node, ast.Name):
            if node.id in self.pc_map:
                return self.pc_map[node.id]
            return _slang_id(node.id), self.var_types.get(node.id, "float")

        if isinstance(node, ast.Attribute):
            obj_c, obj_t = self._expr(node.value)
            if obj_t in self._struct_fields and node.attr in self._struct_fields[obj_t]:
                return f"{obj_c}.{_slang_id(node.attr)}", self._struct_fields[obj_t][node.attr]
            raise SyntaxError(f"Unsupported attribute access {node.attr!r} on '{obj_t}' in Slang @vnp.kernel")

        if isinstance(node, ast.Subscript):
            raw_name = node.value.id if isinstance(node.value, ast.Name) else ""
            idx_code, _ = self._expr(node.slice)
            etype = self.buf_types.get(raw_name, "float")
            return self._subscript_expr(raw_name, idx_code), etype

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
            if isinstance(node.op, ast.Pow):
                res_t = _common_numeric_type(lt, rt)
                if res_t not in ("float", "double", "float16_t"):
                    res_t = "float"
                return f"pow({_cast_expr(lc, lt, res_t)}, {_cast_expr(rc, rt, res_t)})", res_t
            op = _binop_str(node.op)
            if isinstance(node.op, ast.FloorDiv):
                res_t = _common_numeric_type(lt, rt, ast.Add())
                if res_t in ("float", "double", "float16_t"):
                    res_t = "int"
                return f"({_cast_expr(lc, lt, res_t)} / {_cast_expr(rc, rt, res_t)})", res_t
            res_t = _common_numeric_type(lt, rt, node.op)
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
            fname = _ann_str(node.func)
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id in ("vnp", "np", "_np") and node.func.attr in _CAST_TYPES:
                    fname = node.func.attr
            elif not isinstance(node.func, ast.Name):
                fname = None

            if fname is not None:
                lx, ly, lz = self.local_size
                intrinsics = {
                    "global_id_x":  ("int(_vkn_gid.x)", "int"),
                    "global_id_y":  ("int(_vkn_gid.y)", "int"),
                    "global_id_z":  ("int(_vkn_gid.z)", "int"),
                    "local_id_x":   ("int(_vkn_lid.x)", "int"),
                    "local_id_y":   ("int(_vkn_lid.y)", "int"),
                    "local_id_z":   ("int(_vkn_lid.z)", "int"),
                    "group_id_x":   ("int(_vkn_wid.x)", "int"),
                    "group_id_y":   ("int(_vkn_wid.y)", "int"),
                    "group_id_z":   ("int(_vkn_wid.z)", "int"),
                    "group_size_x": (str(lx), "int"),
                    "group_size_y": (str(ly), "int"),
                    "group_size_z": (str(lz), "int"),
                }
                if fname in intrinsics:
                    return intrinsics[fname]
                if fname in _SLANG_SUBGROUP_NULLARY:
                    c, rt, _ = _SLANG_SUBGROUP_NULLARY[fname]
                    return c, rt
                if fname in ("shader_clock", "clock_subgroup"):
                    self._uses_shader_clock_sg = True
                    return "_vkn_read_clock()", "uint64_t"
                if fname in ("shader_clock_device", "clock_device"):
                    self._uses_shader_clock_dev = True
                    return "_vkn_read_clock()", "uint64_t"
                if fname in _SLANG_SUBGROUP_UNARY_SAME:
                    fn_sl, _ = _SLANG_SUBGROUP_UNARY_SAME[fname]
                    ac, at = self._expr(node.args[0])
                    return f"{fn_sl}({ac})", at
                if fname in ("subgroup_inclusive_add", "subgroupInclusiveAdd"):
                    ac, at = self._expr(node.args[0])
                    tmp = self._next_tmp("_vkn_inc")
                    self._stmt_prefix.append(f"{at} {tmp} = {ac};")
                    return f"(WavePrefixSum({tmp}) + {tmp})", at
                if fname in _SLANG_SUBGROUP_UNARY_BOOL:
                    fn_sl, flag, force_bool = _SLANG_SUBGROUP_UNARY_BOOL[fname]
                    if flag == "quad_control":
                        self._uses_quad_control = True
                    ac, at = self._expr(node.args[0])
                    arg_s = _cast_expr(ac, at, "bool") if force_bool else ac
                    return f"{fn_sl}({arg_s})", "bool"
                if fname in _SLANG_SUBGROUP_BINARY_UINT:
                    fn_sl, flag = _SLANG_SUBGROUP_BINARY_UINT[fname]
                    if flag == "rotate":
                        self._uses_subgroup_rotate = True
                    vc, vt = self._expr(node.args[0])
                    ic, it = self._expr(node.args[1])
                    return f"{fn_sl}({vc}, {_cast_expr(ic, it, 'uint')})", vt
                if fname in ("subgroup_clustered_rotate", "subgroupClusteredRotate"):
                    self._uses_subgroup_rotate = True
                    self._uses_subgroup_rotate_clustered = True
                    vc, vt = self._expr(node.args[0])
                    dc, dt = self._expr(node.args[1])
                    cc, ct = self._expr(node.args[2])
                    return (
                        f"WaveRotate({vc}, {_cast_expr(dc, dt, 'uint')}, {_cast_expr(cc, ct, 'uint')})",
                        vt,
                    )
                if fname in _SLANG_DERIV_FUNCS:
                    self._uses_compute_derivs = True
                    ac, at = self._expr(node.args[0])
                    return f"{_SLANG_DERIV_FUNCS[fname]}({_cast_expr(ac, at, 'float')})", "float"
                if fname in _SLANG_ATOMIC_OPS:
                    return self._emit_atomic_call(fname, node.args, capture_ret=True)
                if fname == "expect":
                    vc, vt = self._expr(node.args[0])
                    return f"({vc})", vt
                if fname in self._struct_defs:
                    fields_spec, _ = self._struct_defs[fname]
                    evaluated = [self._expr(a) for a in node.args]
                    args_c = [
                        _cast_expr(ac, at, ft) for (ac, at), (_, ft) in zip(evaluated, fields_spec)
                    ]
                    return f"{_slang_id(fname)}({', '.join(args_c)})", fname
                if fname in _CAST_TYPES or fname in ("bfloat16", "bf16"):
                    dst_t = "bfloat16_t" if fname in ("bfloat16", "bf16") else _CAST_TYPES[fname]
                    ac, at = self._expr(node.args[0])
                    return _cast_expr(ac, at, dst_t), dst_t
                if fname in _MATH_FUNCS:
                    evaluated = [self._expr(a) for a in node.args]
                    if fname in ("min", "max", "clamp", "abs", "sign") and evaluated:
                        res_t = evaluated[0][1]
                        for _, at in evaluated[1:]:
                            res_t = _common_numeric_type(res_t, at)
                        args_c = [_cast_expr(ac, at, res_t) if at != res_t else ac for ac, at in evaluated]
                        return f"{fname}({', '.join(args_c)})", res_t
                    res_t = "double" if any(at == "double" for _, at in evaluated) else "float"
                    args_c = [_cast_expr(ac, at, res_t) for ac, at in evaluated]
                    return f"{fname}({', '.join(args_c)})", res_t
                raise SyntaxError(f"Unsupported function call '{fname}' in Slang @vnp.kernel")

        raise SyntaxError(f"Unsupported expression in Slang @vnp.kernel: {ast.dump(node)}")


class _SlangAutodiffTranspiler(_SlangBaseTranspiler):
    """Translates an elementwise Python function into Slang forward + ``bwd_diff`` SPIR-V shaders."""

    def __init__(self, func_def: ast.FunctionDef, local_size: Tuple[int, int, int]) -> None:
        from .kernel import _BUF_ANN, _SCALAR_ANN

        super().__init__()
        self.func_def = func_def
        self.local_size = local_size
        self.diff_params: List[Tuple[str, str]] = []
        self.scalar_params: List[Tuple[str, str]] = []
        self.pc_fields: List[Tuple[str, str, str, str, int, str, int]] = []

        ret_ann = _ann_str(func_def.returns)
        if ret_ann in ("f64", "float64", "double"):
            self.ret_type = "double"
        elif ret_ann in ("f16", "float16", "float16_t"):
            self.ret_type = "float16_t"
        else:
            self.ret_type = "float"

        self.fn_params_order: List[Tuple[str, str, str]] = []  # (kind: diff|scalar, name, type)
        for arg in func_def.args.args:
            ann = _ann_str(arg.annotation)
            if ann in _SCALAR_ANN:
                lt, pc_t, sz, sch = _SCALAR_ANN[ann]
                self.scalar_params.append((arg.arg, lt))
                self.pc_fields.append(("scalar", arg.arg, lt, pc_t, sz, sch, sz))
                self.fn_params_order.append(("scalar", arg.arg, lt))
                self.var_types[arg.arg] = lt
            elif ann in _BUF_ANN:
                et = _BUF_ANN[ann]
                if et not in ("float", "double", "float16_t"):
                    raise SyntaxError(f"Differentiable input '{arg.arg}' must be floating-point, got {et}")
                self.diff_params.append((arg.arg, et))
                self.fn_params_order.append(("diff", arg.arg, et))
                self.var_types[arg.arg] = et
            else:
                raise SyntaxError(f"Unsupported autodiff parameter annotation {ann!r} on '{arg.arg}'")

        self.pc_fields.append(("scalar", "_vkn_n", "int", "int", 4, "i", 4))

        if not self.diff_params:
            raise SyntaxError("@vnp.kernel(autodiff=True) requires at least one array input parameter")

        # Forward launcher matches @vnp.kernel signature: (*diff_inputs, out_y, *scalars, n)
        self.args_spec: List[Tuple[int, str, str, str]] = []
        idx = 0
        for name, et in self.diff_params:
            self.args_spec.append((idx, "buf", name, et))
            idx += 1
        self.args_spec.append((idx, "buf", "_vkn_out", self.ret_type))
        idx += 1
        for name, lt in self.scalar_params:
            self.args_spec.append((idx, "scalar", name, lt))
            idx += 1
        self.args_spec.append((idx, "scalar", "_vkn_n", "int"))

        self.buf_params = list(self.diff_params) + [("_vkn_out", self.ret_type)]
        self.ptr_params: List[Tuple[str, str, int]] = []
        self._has_return = False

    def transpile(self) -> str:
        for stmt in self.func_def.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue
            self._emit_stmt(stmt, indent=1)
        if not self._has_return:
            raise SyntaxError("@vnp.kernel(autodiff=True) function must return a scalar expression")

        lx, ly, lz = self.local_size
        k = len(self.diff_params)
        fn_args = ", ".join(
            f"{t} {_slang_id(n)}" if kind == "diff" else f"no_diff {t} {_slang_id(n)}"
            for kind, n, t in self.fn_params_order
        )
        call_args_fwd = ", ".join(
            f"_in_{self._diff_idx(n)}[i]" if kind == "diff" else f"pc.{_slang_id(n)}"
            for kind, n, _ in self.fn_params_order
        )
        call_args_bwd = ", ".join(
            f"dp_{self._diff_idx(n)}" if kind == "diff" else f"pc.{_slang_id(n)}"
            for kind, n, _ in self.fn_params_order
        )

        lines: List[str] = [
            f"[Differentiable]",
            f"{self.ret_type} _vkn_ad_fn({fn_args}) {{",
            *self.body_lines,
            "}",
            "",
        ]
        # Bindings shared cleanly:
        # 0..K-1       : differentiable inputs in_0..in_{K-1}
        # K            : out (fwd_main) / grad_out (bwd_main)
        # K+1..2K      : grad_in_0..grad_in_{K-1} (bwd_main only)
        for idx_d, (_, dt) in enumerate(self.diff_params):
            lines.append(f"[[vk::binding({idx_d}, 0)]] RWStructuredBuffer<{dt}> _in_{idx_d};")
        lines.append(f"[[vk::binding({k}, 0)]] RWStructuredBuffer<{self.ret_type}> _out_or_gout;")
        for idx_d, (_, dt) in enumerate(self.diff_params):
            lines.append(f"[[vk::binding({k + 1 + idx_d}, 0)]] RWStructuredBuffer<{dt}> _gin_{idx_d};")

        lines.append("")
        lines.append("struct PC {")
        for _, fname, _, pc_t, _, _, _ in self.pc_fields:
            lines.append(f"    {pc_t} {_slang_id(fname)};")
        lines.append("};")
        lines.append("[[vk::push_constant]] PC pc;")

        lines.extend([
            "",
            '[shader("compute")]',
            f"[numthreads({lx}, {ly}, {lz})]",
            "void fwd_main(uint3 _vkn_gid : SV_DispatchThreadID) {",
            "    int i = int(_vkn_gid.x);",
            "    if (i < pc._vkn_n) {",
            f"        _out_or_gout[i] = _vkn_ad_fn({call_args_fwd});",
            "    }",
            "}",
            "",
            '[shader("compute")]',
            f"[numthreads({lx}, {ly}, {lz})]",
            "void bwd_main(uint3 _vkn_gid : SV_DispatchThreadID) {",
            "    int i = int(_vkn_gid.x);",
            "    if (i < pc._vkn_n) {",
        ])
        for idx_d, (_, dt) in enumerate(self.diff_params):
            lines.append(f"        DifferentialPair<{dt}> dp_{idx_d} = diffPair(_in_{idx_d}[i]);")
        lines.append(f"        bwd_diff(_vkn_ad_fn)({call_args_bwd}, _out_or_gout[i]);")
        for idx_d, _ in enumerate(self.diff_params):
            lines.append(f"        _gin_{idx_d}[i] = dp_{idx_d}.d;")
        lines.extend(["    }", "}"])
        return "\n".join(lines) + "\n"

    def _diff_idx(self, name: str) -> int:
        for i, (n, _) in enumerate(self.diff_params):
            if n == name:
                return i
        raise KeyError(name)

    def _emit_stmt(self, stmt: ast.AST, indent: int) -> None:
        from .kernel import _binop_str, _cast_expr, _common_numeric_type

        pad = "    " * indent
        if isinstance(stmt, ast.Assign):
            assert len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
            vname = stmt.targets[0].id
            sv = _slang_id(vname)
            rc, rt = self._expr(stmt.value)
            if vname not in self.var_types:
                self.var_types[vname] = rt
                self.body_lines.append(f"{pad}{rt} {sv} = {rc};")
            else:
                lt = self.var_types[vname]
                self.body_lines.append(f"{pad}{sv} = {_cast_expr(rc, rt, lt)};")
        elif isinstance(stmt, ast.AugAssign):
            assert isinstance(stmt.target, ast.Name)
            vname = stmt.target.id
            sv = _slang_id(vname)
            lt = self.var_types[vname]
            rc, rt = self._expr(stmt.value)
            op = _binop_str(stmt.op)
            if rt != lt:
                ct = _common_numeric_type(lt, rt, stmt.op)
                self.body_lines.append(f"{pad}{sv} = {_cast_expr(f'({_cast_expr(sv, lt, ct)} {op} {_cast_expr(rc, rt, ct)})', ct, lt)};")
            else:
                self.body_lines.append(f"{pad}{sv} {op}= {rc};")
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
            assert isinstance(stmt.target, ast.Name) and isinstance(stmt.iter, ast.Call)
            ivar = stmt.target.id
            rargs = stmt.iter.args
            start_c = "0" if len(rargs) == 1 else _cast_expr(*self._expr(rargs[0]), "int")
            stop_c = _cast_expr(*self._expr(rargs[0] if len(rargs) == 1 else rargs[1]), "int")
            step_c = _cast_expr(*self._expr(rargs[2]), "int") if len(rargs) == 3 else "1"
            self.var_types[ivar] = "int"
            svar = _slang_id(ivar)
            self.body_lines.append(f"{pad}for (int {svar} = {start_c}; {svar} < {stop_c}; {svar} += {step_c}) {{")
            for s in stmt.body:
                self._emit_stmt(s, indent + 1)
            self.body_lines.append(f"{pad}}}")
        elif isinstance(stmt, ast.Return):
            if stmt.value is None:
                raise SyntaxError("autodiff kernel return cannot be empty")
            rc, rt = self._expr(stmt.value)
            self.body_lines.append(f"{pad}return {_cast_expr(rc, rt, self.ret_type)};")
            self._has_return = True
        else:
            raise SyntaxError(f"Unsupported statement in autodiff @vnp.kernel: {ast.dump(stmt)}")

    def _expr(self, node: ast.AST) -> Tuple[str, str]:
        from .kernel import (
            _CAST_TYPES,
            _MATH_FUNCS,
            _binop_str,
            _cast_expr,
            _cmpop_str,
            _common_numeric_type,
        )

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return ("true" if node.value else "false"), "bool"
            if isinstance(node.value, int):
                return str(node.value), "int"
            if isinstance(node.value, float):
                return _slang_lit_float(node.value, as_double=(self.ret_type == "double")), self.ret_type
            raise SyntaxError(f"Unsupported constant: {node.value!r}")
        if isinstance(node, ast.Name):
            return _slang_id(node.id), self.var_types.get(node.id, self.ret_type)
        if isinstance(node, ast.UnaryOp):
            vc, vt = self._expr(node.operand)
            if isinstance(node.op, ast.USub):
                return f"(-{vc})", vt
            if isinstance(node.op, ast.UAdd):
                return f"(+{vc})", vt
            if isinstance(node.op, ast.Not):
                return f"(!({vc}))", "bool"
            raise SyntaxError(f"Unsupported unary op: {type(node.op)}")
        if isinstance(node, ast.BinOp):
            lc, lt = self._expr(node.left)
            rc, rt = self._expr(node.right)
            if isinstance(node.op, ast.Pow):
                res_t = _common_numeric_type(lt, rt)
                if res_t not in ("float", "double", "float16_t"):
                    res_t = self.ret_type
                return f"pow({_cast_expr(lc, lt, res_t)}, {_cast_expr(rc, rt, res_t)})", res_t
            op = _binop_str(node.op)
            res_t = _common_numeric_type(lt, rt, node.op)
            return f"({_cast_expr(lc, lt, res_t)} {op} {_cast_expr(rc, rt, res_t)})", res_t
        if isinstance(node, ast.BoolOp):
            op = " && " if isinstance(node.op, ast.And) else " || "
            return f"({op.join(f'({self._expr(v)[0]})' for v in node.values)})", "bool"
        if isinstance(node, ast.Compare):
            lc, lt = self._expr(node.left)
            comps = []
            cur_c, cur_t = lc, lt
            for op, comp in zip(node.ops, node.comparators):
                rc, rt = self._expr(comp)
                ct = _common_numeric_type(cur_t, rt) if cur_t != rt else cur_t
                comps.append(f"({_cast_expr(cur_c, cur_t, ct)} {_cmpop_str(op)} {_cast_expr(rc, rt, ct)})")
                cur_c, cur_t = rc, rt
            return f"({' && '.join(comps)})", "bool"
        if isinstance(node, ast.IfExp):
            cond, _ = self._expr(node.test)
            tc, tt = self._expr(node.body)
            fc, ft = self._expr(node.orelse)
            rt = _common_numeric_type(tt, ft) if tt != ft else tt
            return f"(({cond}) ? ({_cast_expr(tc, tt, rt)}) : ({_cast_expr(fc, ft, rt)}))", rt
        if isinstance(node, ast.Call):
            fname = _ann_str(node.func)
            if fname in _CAST_TYPES:
                dt = _CAST_TYPES[fname]
                ac, at = self._expr(node.args[0])
                return _cast_expr(ac, at, dt), dt
            if fname in _MATH_FUNCS:
                ev = [self._expr(a) for a in node.args]
                rt = "double" if any(t == "double" for _, t in ev) else self.ret_type
                args_c = [_cast_expr(ac, at, rt) for ac, at in ev]
                return f"{fname}({', '.join(args_c)})", rt
            raise SyntaxError(f"Unsupported call '{fname}' inside autodiff @vnp.kernel")
        raise SyntaxError(f"Unsupported expression in autodiff @vnp.kernel: {ast.dump(node)}")


def pack_push_constants(
    pc_fields: Sequence[Tuple[str, str, str, str, int, str, int]],
    values: Sequence[Any],
) -> bytes:
    """Pack push-constant scalar/pointer values matching ``std430`` struct alignment."""
    chunks: List[bytes] = []
    pos = 0
    max_align = 1
    for (_, _, _, _, sz, sch, align), val in zip(pc_fields, values):
        max_align = max(max_align, align)
        pad = (-pos) & (align - 1)
        if pad:
            chunks.append(b"\x00" * pad)
            pos += pad
        if sch in ("f", "d"):
            chunks.append(struct.pack(f"<{sch}", float(val)))
        else:
            chunks.append(struct.pack(f"<{sch}", int(val)))
        pos += sz
    tail = (-pos) & (max_align - 1)
    if tail:
        chunks.append(b"\x00" * tail)
    return b"".join(chunks)

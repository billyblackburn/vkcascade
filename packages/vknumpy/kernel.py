"""vknumpy.kernel: Python-syntax Vulkan GPU compute kernels via AST -> GLSL 450 -> SPIR-V."""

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
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as _np

# --- Built-in kernel intrinsics (recognized by the AST transpiler) ---
_INTRINSICS: Dict[str, Tuple[str, str]] = {
    "global_id_x":  ("int(gl_GlobalInvocationID.x)", "int"),
    "global_id_y":  ("int(gl_GlobalInvocationID.y)", "int"),
    "global_id_z":  ("int(gl_GlobalInvocationID.z)", "int"),
    "local_id_x":   ("int(gl_LocalInvocationID.x)",  "int"),
    "local_id_y":   ("int(gl_LocalInvocationID.y)",  "int"),
    "local_id_z":   ("int(gl_LocalInvocationID.z)",  "int"),
    "group_id_x":   ("int(gl_WorkGroupID.x)",        "int"),
    "group_id_y":   ("int(gl_WorkGroupID.y)",        "int"),
    "group_id_z":   ("int(gl_WorkGroupID.z)",        "int"),
    "group_size_x": ("int(gl_WorkGroupSize.x)",      "int"),
    "group_size_y": ("int(gl_WorkGroupSize.y)",      "int"),
    "group_size_z": ("int(gl_WorkGroupSize.z)",      "int"),
}

_MATH_FUNCS = {"exp", "log", "sqrt", "sin", "cos", "tan", "abs", "min", "max", "floor", "ceil", "pow", "clamp"}

_GLSL_RESERVED = {
    "in", "out", "inout", "uniform", "buffer", "shared", "layout", "main",
    "input", "output", "sample", "patch", "centroid", "flat", "smooth", "noperspective",
    "vec2", "vec3", "vec4", "mat2", "mat3", "mat4", "uint", "bool", "void",
}


def _safe_id(name: str) -> str:
    return f"_{name}" if name in _GLSL_RESERVED else name


def global_id_x() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def global_id_y() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def global_id_z() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def local_id_x() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def local_id_y() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def local_id_z() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def group_id_x() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def group_id_y() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def group_id_z() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def group_size_x() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def group_size_y() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def group_size_z() -> int: raise RuntimeError("Call inside a @vnp.kernel function")
def barrier() -> None: raise RuntimeError("Call inside a @vnp.kernel function")
def shared_array(size: int, dtype: str = "float"): raise RuntimeError("Call inside a @vnp.kernel function")
def assume(cond: bool) -> None: raise RuntimeError("Call inside a @vnp.kernel function")
def expect(val: Any, expected: Any): raise RuntimeError("Call inside a @vnp.kernel function")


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


class _GLSLTranspiler:
    """Translates a restricted Python AST function into a Vulkan GLSL 450 compute shader."""

    def __init__(
        self,
        func_def: ast.FunctionDef,
        local_size: Tuple[int, int, int],
        *,
        fp_mode: str = "default",
        expect_assume: bool = False,
    ) -> None:
        from ._spirv_rewrite import is_expect_assume_active, is_float_controls2_active, normalize_fp_mode

        self.func_def = func_def
        self.local_size = local_size
        self.fp_mode = normalize_fp_mode(fp_mode)
        self.expect_assume = bool(expect_assume)
        self._use_expect_assume = bool(self.expect_assume and is_expect_assume_active())
        self._use_precise = (self.fp_mode == "strict" and not is_float_controls2_active())
        self.buf_params: List[Tuple[str, str]] = []     # (name, glsl_elem_type)
        self.scalar_params: List[Tuple[str, str]] = []  # (name, glsl_type)
        self.shared_decls: List[str] = []
        self.var_types: Dict[str, str] = {}             # local variable -> "int" | "float" | "bool"
        self.body_lines: List[str] = []

        for arg in func_def.args.args:
            ann = self._ann_name(arg.annotation)
            if ann in ("int", "int32"):
                self.scalar_params.append((arg.arg, "int"))
                self.var_types[arg.arg] = "int"
            elif ann in ("float", "float32"):
                self.scalar_params.append((arg.arg, "float"))
                self.var_types[arg.arg] = "float"
            elif ann in ("int_buf", "i32"):
                self.buf_params.append((arg.arg, "int"))
            else:
                # Unannotated or float_buf -> float32 Vulkan SSBO
                self.buf_params.append((arg.arg, "float"))

        self.scalar_names = {name for name, _ in self.scalar_params}
        self.buf_types = {name: et for name, et in self.buf_params}

    @staticmethod
    def _ann_name(ann: Optional[ast.AST]) -> Optional[str]:
        if ann is None:
            return None
        if isinstance(ann, ast.Name):
            return ann.id
        if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
            return ann.value
        return None

    def transpile(self) -> str:
        for stmt in self.func_def.body:
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                continue  # skip docstring
            self._emit_stmt(stmt, indent=1)

        lx, ly, lz = self.local_size
        lines = [
            "#version 450",
        ]
        if self._use_expect_assume:
            lines.append("#extension GL_EXT_expect_assume : require")
        lines.extend([
            f"layout(local_size_x = {lx}, local_size_y = {ly}, local_size_z = {lz}) in;",
            "",
        ])
        for idx, (bname, etype) in enumerate(self.buf_params):
            gb = _safe_id(bname)
            lines.append(f"layout(set = 0, binding = {idx}) buffer Buf_{gb} {{ {etype} {gb}[]; }};")
        if self.scalar_params:
            lines.append("")
            lines.append("layout(push_constant) uniform PC {")
            for sname, stype in self.scalar_params:
                lines.append(f"    {stype} {_safe_id(sname)};")
            lines.append("} pc;")
        if self.shared_decls:
            lines.append("")
            lines.extend(self.shared_decls)
        lines.append("")
        lines.append("void main() {")
        lines.extend(self.body_lines)
        lines.append("}")
        return "\n".join(lines) + "\n"

    def _emit_stmt(self, stmt: ast.AST, indent: int) -> None:
        pad = "    " * indent

        # shared_array declaration: tile = shared_array(256)
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "shared_array"
        ):
            name = stmt.targets[0].id
            sz = int(ast.literal_eval(stmt.value.args[0]))
            etype = "float"
            if len(stmt.value.args) > 1:
                etype = str(ast.literal_eval(stmt.value.args[1]))
            self.shared_decls.append(f"shared {etype} {name}[{sz}];")
            self.buf_types[name] = etype
            return

        if isinstance(stmt, ast.Assign):
            assert len(stmt.targets) == 1, "Only single-target assignment is supported"
            tgt = stmt.targets[0]
            rhs_code, rhs_t = self._expr(stmt.value)
            if isinstance(tgt, ast.Name):
                vname = tgt.id
                if vname not in self.var_types:
                    self.var_types[vname] = rhs_t
                    qual = "precise " if (self._use_precise and rhs_t == "float") else ""
                    self.body_lines.append(f"{pad}{qual}{rhs_t} {vname} = {rhs_code};")
                else:
                    self.body_lines.append(f"{pad}{vname} = {rhs_code};")
            elif isinstance(tgt, ast.Subscript):
                lhs_code, _ = self._expr(tgt)
                self.body_lines.append(f"{pad}{lhs_code} = {rhs_code};")
            else:
                raise SyntaxError(f"Unsupported assignment target: {ast.dump(tgt)}")

        elif isinstance(stmt, ast.AugAssign):
            lhs_code, _ = self._expr(stmt.target)
            rhs_code, _ = self._expr(stmt.value)
            op = _binop_str(stmt.op)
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
                start_c, stop_c, step_c = "0", self._expr(rargs[0])[0], "1"
            elif len(rargs) == 2:
                start_c, stop_c, step_c = self._expr(rargs[0])[0], self._expr(rargs[1])[0], "1"
            else:
                start_c, stop_c, step_c = self._expr(rargs[0])[0], self._expr(rargs[1])[0], self._expr(rargs[2])[0]
            self.var_types[ivar] = "int"
            self.body_lines.append(f"{pad}for (int {ivar} = {start_c}; {ivar} < {stop_c}; {ivar} += {step_c}) {{")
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

    def _expr(self, node: ast.AST) -> Tuple[str, str]:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return ("true" if node.value else "false"), "bool"
            if isinstance(node.value, int):
                return str(node.value), "int"
            if isinstance(node.value, float):
                return repr(float(node.value)), "float"
            raise SyntaxError(f"Unsupported constant: {node.value!r}")

        if isinstance(node, ast.Name):
            if node.id in self.scalar_names:
                return f"pc.{_safe_id(node.id)}", self.var_types[node.id]
            return _safe_id(node.id), self.var_types.get(node.id, "float")

        if isinstance(node, ast.Subscript):
            raw_name = node.value.id if isinstance(node.value, ast.Name) else ""
            arr_code, _ = self._expr(node.value)
            idx_code, _ = self._expr(node.slice)
            etype = self.buf_types.get(raw_name, "float")
            return f"{arr_code}[{idx_code}]", etype

        if isinstance(node, ast.UnaryOp):
            val, vt = self._expr(node.operand)
            if isinstance(node.op, ast.USub):
                return f"(-{val})", vt
            if isinstance(node.op, ast.Not):
                return f"(!({val}))", "bool"
            raise SyntaxError(f"Unsupported unary op: {type(node.op)}")

        if isinstance(node, ast.BinOp):
            lc, lt = self._expr(node.left)
            rc, rt = self._expr(node.right)
            op = _binop_str(node.op)
            if isinstance(node.op, ast.FloorDiv):
                return f"({lc} / {rc})", "int"
            res_t = "float" if ("float" in (lt, rt) or isinstance(node.op, ast.Div)) else "int"
            if res_t == "float":
                if lt == "int":
                    lc = f"float({lc})"
                if rt == "int":
                    rc = f"float({rc})"
            return f"({lc} {op} {rc})", res_t

        if isinstance(node, ast.BoolOp):
            op = " && " if isinstance(node.op, ast.And) else " || "
            parts = [f"({self._expr(v)[0]})" for v in node.values]
            return f"({op.join(parts)})", "bool"

        if isinstance(node, ast.Compare):
            lc, _ = self._expr(node.left)
            comps = []
            cur = lc
            for op, comp in zip(node.ops, node.comparators):
                rc, _ = self._expr(comp)
                comps.append(f"({cur} {_cmpop_str(op)} {rc})")
                cur = rc
            return f"({' && '.join(comps)})", "bool"

        if isinstance(node, ast.IfExp):
            cond, _ = self._expr(node.test)
            tc, tt = self._expr(node.body)
            fc, ft = self._expr(node.orelse)
            res_t = "float" if "float" in (tt, ft) else tt
            return f"(({cond}) ? ({tc}) : ({fc}))", res_t

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname in _INTRINSICS:
                return _INTRINSICS[fname]
            if fname == "expect":
                if len(node.args) != 2:
                    raise SyntaxError("expect(val, expected) expects 2 arguments")
                vc, vt = self._expr(node.args[0])
                ec, _ = self._expr(node.args[1])
                if self._use_expect_assume:
                    return f"expectEXT({vc}, {ec})", vt
                return f"({vc})", vt
            if fname in ("float", "float32"):
                ac, _ = self._expr(node.args[0])
                return f"float({ac})", "float"
            if fname in ("int", "int32"):
                ac, _ = self._expr(node.args[0])
                return f"int({ac})", "int"
            if fname in _MATH_FUNCS:
                args_c = [self._expr(a)[0] for a in node.args]
                return f"{fname}({', '.join(args_c)})", "float"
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
    override = os.environ.get("VKDATA_SPIRV_TARGET_ENV", "").strip().lower()
    if override:
        if override not in _SPIRV_TARGET_SPECS:
            raise ValueError(
                f"Unsupported VKDATA_SPIRV_TARGET_ENV={override!r}; "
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
    base = Path(env) if env else (Path.home() / ".cache" / "vknumpy" / "spv")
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
    mode = os.environ.get("VKDATA_SHADER_COMPILER", "auto").strip().lower()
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

    mode = os.environ.get("VKDATA_SHADER_COMPILER", "auto").strip().lower()
    if mode == "auto":
        data = _compile_with_shaderc(glsl_src, env)
        if data is None:
            data = _compile_with_glslang(glsl_src, env)
    elif mode == "shaderc":
        data = _compile_with_shaderc(glsl_src, env)
        if data is None:
            raise RuntimeError(
                f"VKDATA_SHADER_COMPILER=shaderc requested, but libshaderc could not compile for {env}"
            )
    elif mode == "glslang":
        data = _compile_with_glslang(glsl_src, env)
    else:
        raise ValueError(
            f"Unsupported VKDATA_SHADER_COMPILER={mode!r}; expected 'auto', 'shaderc', or 'glslang'"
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


class VulkanKernel:
    """Compiled Python-syntax Vulkan compute kernel (inspectable AST, GLSL, & SPIR-V)."""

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
    ) -> None:
        from ._backend import _parse_robustness
        from ._spirv_rewrite import maybe_apply_float_controls2, normalize_fp_mode

        self.func = func
        self.name = func.__name__
        self.local_size = tuple(int(x) for x in local_size)
        self.required_subgroup_size = (
            int(required_subgroup_size) if required_subgroup_size is not None else None
        )
        self.require_full_subgroups = bool(require_full_subgroups)
        self.fp_mode = normalize_fp_mode(fp_mode)
        self.expect_assume = bool(expect_assume)
        _parse_robustness(robustness)
        self.robustness = robustness

        self.python_source = textwrap.dedent(inspect.getsource(func))
        tree = ast.parse(self.python_source)
        func_def = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
        self.ast_tree = func_def
        self.ast_dump = ast.dump(func_def, indent=2)

        transpiler = _GLSLTranspiler(
            func_def,
            self.local_size,
            fp_mode=self.fp_mode,
            expect_assume=self.expect_assume,
        )
        self.glsl = transpiler.transpile()
        self.buf_params = transpiler.buf_params
        self.scalar_params = transpiler.scalar_params
        self._target_env = resolve_spirv_target_env()
        raw_spv = _compile_glsl_to_spirv(self.glsl, target_env=self._target_env)
        self.spirv_bytes = maybe_apply_float_controls2(raw_spv, self.fp_mode)

    def _prepare_dispatch(self, args):
        cur_env = resolve_spirv_target_env()
        if cur_env != self._target_env:
            from ._spirv_rewrite import maybe_apply_float_controls2

            transpiler = _GLSLTranspiler(
                self.ast_tree,
                self.local_size,
                fp_mode=self.fp_mode,
                expect_assume=self.expect_assume,
            )
            self.glsl = transpiler.transpile()
            raw_spv = _compile_glsl_to_spirv(self.glsl, target_env=cur_env)
            self.spirv_bytes = maybe_apply_float_controls2(raw_spv, self.fp_mode)
            self._target_env = cur_env

        expected = len(self.buf_params) + len(self.scalar_params)
        if len(args) != expected:
            raise TypeError(f"{self.name} expects {expected} arguments, got {len(args)}")
        n_b = len(self.buf_params)
        bufs = list(args[:n_b])
        scalars = args[n_b:]
        fmt = "<" + "".join("i" if st == "int" else "f" for _, st in self.scalar_params)
        push_data = (
            struct.pack(fmt, *[int(v) if st == "int" else float(v) for v, (_, st) in zip(scalars, self.scalar_params)])
            if scalars
            else b""
        )
        return bufs, push_data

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

            bufs, push_data = self._prepare_dispatch(args)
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


def kernel(
    local_size: Union[int, Tuple[int, ...], Any] = (64, 1, 1),
    *,
    required_subgroup_size: Optional[int] = None,
    require_full_subgroups: bool = False,
    fp_mode: str = "default",
    expect_assume: bool = False,
    robustness: object = "default",
):
    """Decorator that compiles a Python function via AST -> GLSL 450 -> SPIR-V for zero-copy Vulkan execution."""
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
        )

    return _decorator

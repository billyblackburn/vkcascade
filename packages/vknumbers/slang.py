"""Optional Slang -> SPIR-V shader compiler frontend and kernel launcher for vknumbers."""

from __future__ import annotations

import copy
import json
import hashlib
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as _np

from ._spirv_rewrite import maybe_apply_float_controls2, normalize_fp_mode
from .kernel import _spv_cache_dir, resolve_spirv_target_env

_SPIRV_MAGIC_LE = b"\x03\x02\x23\x07"
_SPIRV_MAGIC_BE = b"\x07\x23\x02\x03"

# target_env -> (slang_profile, human_spirv_str)
_SLANG_SPIRV_PROFILES: Dict[str, Tuple[str, str]] = {
    "vulkan1.4": ("spirv_1_6", "1.6"),
    "vulkan1.3": ("spirv_1_6", "1.6"),
    "vulkan1.2": ("spirv_1_5", "1.5"),
    "vulkan1.1": ("spirv_1_3", "1.3"),
}

_EXT_DEP_RE = re.compile(r"^\s*(?:#\s*include\b|import\b|__include\b)", re.MULTILINE)

_SLANG_LOCK = threading.Lock()
_SLANG_SPV_MEM_CACHE: Dict[str, Tuple[bytes, Optional[Dict[str, Any]]]] = {}
_SLANGC_VERSION_CACHE: Dict[str, str] = {}
_SLANGC_INLINE_OPT_CACHE: Dict[str, bool] = {}


def _valid_spirv(data: bytes) -> bool:
    return len(data) >= 20 and data[:4] in (_SPIRV_MAGIC_LE, _SPIRV_MAGIC_BE)


def _find_tool_binary(
    name: str,
    *,
    env_override: Optional[Union[str, Tuple[str, ...]]] = None,
    extra_win_name: Optional[str] = None,
) -> Optional[str]:
    """Search env override, PATH, current Python prefix, and VULKAN_SDK for a CLI binary."""
    if env_override:
        keys = (env_override,) if isinstance(env_override, str) else tuple(env_override)
        for key in keys:
            raw = os.environ.get(key, "").strip()
            if raw:
                p = Path(raw)
                if p.is_file():
                    return str(p)

    found = shutil.which(name)
    if found:
        return found

    prefix = Path(sys.prefix)
    candidates = [prefix / "bin" / name]
    if extra_win_name:
        candidates.extend([
            prefix / "Library" / "bin" / extra_win_name,
            prefix / "Scripts" / extra_win_name,
        ])

    vk_sdk = os.environ.get("VULKAN_SDK", "").strip()
    if vk_sdk:
        sdk = Path(vk_sdk)
        candidates.append(sdk / "bin" / name)
        if extra_win_name:
            candidates.extend([
                sdk / "Bin" / extra_win_name,
                sdk / "bin" / extra_win_name,
            ])

    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def find_slangc() -> str:
    """Locate the ``slangc`` executable or raise RuntimeError with install guidance."""
    compiler = _find_tool_binary(
        "slangc",
        env_override=("VKCASCADE_SLANGC", "VKDATA_SLANGC"),
        extra_win_name="slangc.exe",
    )
    if compiler is None:
        raise RuntimeError(
            "slangc executable not found — install `shader-slang` (e.g. via `pixi install`, "
            "`conda install -c conda-forge shader-slang`, or the Khronos Vulkan SDK) "
            "or set VKCASCADE_SLANGC=/path/to/slangc."
        )
    return compiler


def is_slang_available() -> bool:
    """Return True if a usable ``slangc`` compiler can be located."""
    try:
        find_slangc()
        return True
    except RuntimeError:
        return False


def _find_spirv_opt() -> Optional[str]:
    return _find_tool_binary("spirv-opt", extra_win_name="spirv-opt.exe")


def _probe_slangc_version(compiler: str) -> str:
    """Query and cache ``slangc -v`` for a compiler path."""
    with _SLANG_LOCK:
        cached = _SLANGC_VERSION_CACHE.get(compiler)
    if cached is not None:
        return cached

    version = ""
    try:
        proc = subprocess.run(
            [compiler, "-v"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        raw = (proc.stdout or proc.stderr or "").strip()
        if proc.returncode == 0 and raw:
            version = raw.splitlines()[0].strip()
    except Exception:
        version = ""

    with _SLANG_LOCK:
        _SLANGC_VERSION_CACHE[compiler] = version
    return version


def slang_compiler_info() -> Dict[str, Any]:
    """Return active Slang compiler availability, version, and target SPIR-V profile."""
    env = resolve_spirv_target_env()
    profile, spv_ver = _SLANG_SPIRV_PROFILES[env]
    try:
        compiler = find_slangc()
        version = _probe_slangc_version(compiler)
        available = True
    except RuntimeError:
        compiler = ""
        version = ""
        available = False
    return {
        "available": available,
        "compiler": compiler,
        "version": version,
        "target_env": env,
        "spirv_profile": profile,
        "spirv_version": spv_ver,
    }


def _format_defines(defines: Optional[Mapping[str, Any]]) -> Tuple[Tuple[str, str], ...]:
    if not defines:
        return ()
    items = []
    for k in sorted(defines.keys(), key=str):
        key = str(k)
        val = defines[k]
        if val is None or val is True:
            items.append((key, ""))
        elif val is False:
            items.append((key, "0"))
        else:
            items.append((key, str(val)))
    return tuple(items)


def _slang_cache_key(
    *,
    version: str,
    target_env: str,
    profile: str,
    entry: str,
    defines: Tuple[Tuple[str, str], ...],
    capabilities: Tuple[str, ...],
    optimization: int,
    extra_args: Tuple[str, ...],
    source_text: str,
) -> str:
    payload = json.dumps(
        {
            "lang": "slang",
            "version": version,
            "target_env": target_env,
            "profile": profile,
            "entry": entry,
            "defines": defines,
            "capabilities": capabilities,
            "optimization": optimization,
            "extra_args": extra_args,
            "source": source_text,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"slang_{target_env}_{digest}"


def _extract_local_size(reflection: Optional[Mapping[str, Any]]) -> Optional[Tuple[int, int, int]]:
    """Extract compute workgroup size from Slang reflection JSON if present."""
    if not reflection:
        return None
    eps = reflection.get("entryPoints")
    if isinstance(eps, list) and eps:
        tgs = eps[0].get("threadGroupSize")
        if isinstance(tgs, (list, tuple)) and len(tgs) == 3:
            try:
                dims = (int(tgs[0]), int(tgs[1]), int(tgs[2]))
                if all(d > 0 for d in dims):
                    return dims
            except (TypeError, ValueError):
                return None
    return None


def _run_slangc_subprocess(
    *,
    compiler: str,
    src_path: Path,
    profile: str,
    entry: str,
    opt_level: int,
    spv_path: Path,
    defines: Tuple[Tuple[str, str], ...],
    include_dirs: Sequence[Path],
    capabilities: Tuple[str, ...],
    refl_path: Optional[Path],
    extra_args: Tuple[str, ...],
) -> Tuple[subprocess.CompletedProcess[str], list[str]]:
    cmd: list[str] = [
        compiler,
        str(src_path),
        "-target",
        "spirv",
        "-profile",
        profile,
        "-emit-spirv-directly",
        "-stage",
        "compute",
        "-entry",
        entry,
        f"-O{opt_level}",
        "-o",
        str(spv_path),
    ]
    for k, v in defines:
        cmd.append(f"-D{k}" if v == "" else f"-D{k}={v}")
    for d in include_dirs:
        cmd.extend(["-I", str(d)])
    for cap in capabilities:
        cmd.extend(["-capability", cap])
    if refl_path is not None:
        cmd.extend(["-reflection-json", str(refl_path)])
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc, cmd


def compile_slang_with_reflection(
    slang_src: Union[str, os.PathLike[str]],
    *,
    entry: str = "main",
    target_env: Optional[str] = None,
    defines: Optional[Mapping[str, Any]] = None,
    include_dirs: Optional[Sequence[Union[str, os.PathLike[str]]]] = None,
    capabilities: Optional[Sequence[str]] = None,
    optimization: int = 2,
    extra_args: Optional[Sequence[str]] = None,
    reflect: bool = True,
    use_cache: bool = True,
) -> Tuple[bytes, Optional[Dict[str, Any]]]:
    """Compile Slang compute shader source or file directly to SPIR-V bytes + reflection JSON."""
    env = target_env or resolve_spirv_target_env()
    if env not in _SLANG_SPIRV_PROFILES:
        raise ValueError(
            f"Unsupported SPIR-V target_env={env!r}; expected one of {tuple(_SLANG_SPIRV_PROFILES)}"
        )
    opt = int(optimization)
    if opt not in (0, 1, 2, 3):
        raise ValueError(f"optimization must be in (0, 1, 2, 3), got {optimization!r}")
    if not entry:
        raise ValueError("Slang entry point name must be non-empty")

    is_path = isinstance(slang_src, os.PathLike)
    src_file_input = Path(slang_src).resolve() if is_path else None
    source_text = src_file_input.read_text(encoding="utf-8") if src_file_input is not None else str(slang_src)

    user_include_dirs = [Path(d) for d in (include_dirs or ())]
    search_include_dirs = list(user_include_dirs)
    if src_file_input is not None and src_file_input.parent not in search_include_dirs:
        search_include_dirs.insert(0, src_file_input.parent)

    norm_defines = _format_defines(defines)
    norm_caps = tuple(str(c) for c in (capabilities or ()))
    norm_extra = tuple(str(a) for a in (extra_args or ()))

    compiler = find_slangc()
    version = _probe_slangc_version(compiler)

    # Only cache when compilation has no external file dependencies (#include / import / -I).
    has_ext_deps = bool(user_include_dirs) or bool(_EXT_DEP_RE.search(source_text))
    cache_enabled = bool(use_cache and not has_ext_deps)

    profile, _ = _SLANG_SPIRV_PROFILES[env]
    key: Optional[str] = None
    spv_cache_path: Optional[Path] = None
    refl_cache_path: Optional[Path] = None

    if cache_enabled:
        key = _slang_cache_key(
            version=version,
            target_env=env,
            profile=profile,
            entry=entry,
            defines=norm_defines,
            capabilities=norm_caps,
            optimization=opt,
            extra_args=norm_extra,
            source_text=source_text,
        )
        with _SLANG_LOCK:
            cached = _SLANG_SPV_MEM_CACHE.get(key)
        if cached is not None:
            spv_bytes, cached_refl = cached
            if (not reflect) or (cached_refl is not None):
                return spv_bytes, (copy.deepcopy(cached_refl) if reflect and cached_refl is not None else None)

        cdir = _spv_cache_dir()
        if cdir is not None:
            spv_cache_path = cdir / f"{key}.spv"
            refl_cache_path = cdir / f"{key}.refl.json"
            if spv_cache_path.is_file():
                try:
                    data = spv_cache_path.read_bytes()
                    refl_data: Optional[Dict[str, Any]] = None
                    refl_ok = True
                    if reflect:
                        if refl_cache_path.is_file():
                            refl_data = json.loads(refl_cache_path.read_text(encoding="utf-8"))
                        else:
                            refl_ok = False
                    if refl_ok and _valid_spirv(data):
                        with _SLANG_LOCK:
                            _SLANG_SPV_MEM_CACHE[key] = (data, refl_data)
                        return data, (copy.deepcopy(refl_data) if reflect and refl_data is not None else None)
                except Exception:
                    pass

    with _SLANG_LOCK:
        inline_opt_supported = _SLANGC_INLINE_OPT_CACHE.get(compiler, True)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        if src_file_input is not None:
            src_path = src_file_input
        else:
            src_path = td_path / "kernel.slang"
            src_path.write_text(source_text, encoding="utf-8")

        spv_path = td_path / "kernel.spv"
        refl_path = (td_path / "kernel.refl.json") if reflect else None

        req_opt = opt if (opt == 0 or inline_opt_supported) else 0
        proc, cmd = _run_slangc_subprocess(
            compiler=compiler,
            src_path=src_path,
            profile=profile,
            entry=entry,
            opt_level=req_opt,
            spv_path=spv_path,
            defines=norm_defines,
            include_dirs=search_include_dirs,
            capabilities=norm_caps,
            refl_path=refl_path,
            extra_args=norm_extra,
        )

        used_fallback_o0 = (req_opt == 0 and opt > 0)
        if (
            proc.returncode != 0
            and req_opt > 0
            and "failed to load downstream compiler 'spirv-opt'" in (proc.stderr + proc.stdout)
        ):
            # Packaged slangc (e.g. conda-forge shader-slang) may omit bundled spirv-opt wrapper;
            # emit SPIR-V directly at -O0 and apply standalone spirv-opt when available.
            with _SLANG_LOCK:
                _SLANGC_INLINE_OPT_CACHE[compiler] = False
            used_fallback_o0 = True
            proc, cmd = _run_slangc_subprocess(
                compiler=compiler,
                src_path=src_path,
                profile=profile,
                entry=entry,
                opt_level=0,
                spv_path=spv_path,
                defines=norm_defines,
                include_dirs=search_include_dirs,
                capabilities=norm_caps,
                refl_path=refl_path,
                extra_args=norm_extra,
            )

        if proc.returncode != 0:
            raise RuntimeError(
                f"Slang -> SPIR-V compilation failed (rc={proc.returncode}, cmd={' '.join(cmd)}):\n"
                f"{proc.stdout}\n{proc.stderr}\n--- Slang Source ---\n{source_text}"
            )

        if used_fallback_o0 and opt > 0:
            spirv_opt_bin = _find_spirv_opt()
            if spirv_opt_bin is not None:
                opt_flag = "-Os" if opt == 1 else "-O"
                opt_spv_path = td_path / "kernel.opt.spv"
                opt_proc = subprocess.run(
                    [spirv_opt_bin, opt_flag, f"--target-env={env}", str(spv_path), "-o", str(opt_spv_path)],
                    capture_output=True,
                    text=True,
                )
                if opt_proc.returncode == 0 and opt_spv_path.is_file():
                    spv_path = opt_spv_path

        data = spv_path.read_bytes()
        refl_data = json.loads(refl_path.read_text(encoding="utf-8")) if (refl_path is not None and refl_path.is_file()) else None

    if not _valid_spirv(data):
        raise RuntimeError("Slang compiler produced invalid SPIR-V output")

    if cache_enabled and key is not None:
        with _SLANG_LOCK:
            _SLANG_SPV_MEM_CACHE[key] = (data, refl_data)
        if spv_cache_path is not None:
            suffix = f".tmp.{os.getpid()}.{threading.get_ident()}"
            try:
                tmp_spv = spv_cache_path.with_suffix(suffix)
                tmp_spv.write_bytes(data)
                os.replace(tmp_spv, spv_cache_path)
                if reflect and refl_data is not None and refl_cache_path is not None:
                    tmp_refl = refl_cache_path.with_suffix(suffix)
                    tmp_refl.write_text(json.dumps(refl_data), encoding="utf-8")
                    os.replace(tmp_refl, refl_cache_path)
            except OSError:
                pass

    return data, (copy.deepcopy(refl_data) if reflect and refl_data is not None else None)


def compile_slang_to_spirv(
    slang_src: Union[str, os.PathLike[str]],
    *,
    entry: str = "main",
    target_env: Optional[str] = None,
    defines: Optional[Mapping[str, Any]] = None,
    include_dirs: Optional[Sequence[Union[str, os.PathLike[str]]]] = None,
    capabilities: Optional[Sequence[str]] = None,
    optimization: int = 2,
    extra_args: Optional[Sequence[str]] = None,
    use_cache: bool = True,
) -> bytes:
    """Compile Slang compute shader source or file directly to SPIR-V bytes."""
    spv, _ = compile_slang_with_reflection(
        slang_src,
        entry=entry,
        target_env=target_env,
        defines=defines,
        include_dirs=include_dirs,
        capabilities=capabilities,
        optimization=optimization,
        extra_args=extra_args,
        reflect=False,
        use_cache=use_cache,
    )
    return spv


def _normalize_push_fmt(push_fmt: Optional[str]) -> Optional[str]:
    if push_fmt is None or push_fmt == "":
        return None
    fmt = str(push_fmt)
    if fmt[0] not in "@=<>!":
        fmt = "<" + fmt
    return fmt


def _normalize_grid(grid: Union[int, Sequence[int]]) -> Tuple[int, int, int]:
    if isinstance(grid, (int, _np.integer)):
        return (int(grid), 1, 1)
    if len(grid) == 2:
        return (int(grid[0]), int(grid[1]), 1)
    if len(grid) == 3:
        return (int(grid[0]), int(grid[1]), int(grid[2]))
    raise ValueError(f"Grid must be int or 2/3-tuple, got {grid!r}")


def _coerce_push_scalar(value: Any) -> Any:
    if isinstance(value, _np.generic):
        return value.item()
    return value


class SlangKernel:
    """Compiled Slang compute shader kernel executed via vknumbers's SPIR-V dispatcher."""

    def __init__(
        self,
        source: Union[str, os.PathLike[str]],
        *,
        entry: str = "main",
        target_env: Optional[str] = None,
        defines: Optional[Mapping[str, Any]] = None,
        include_dirs: Optional[Sequence[Union[str, os.PathLike[str]]]] = None,
        capabilities: Optional[Sequence[str]] = None,
        optimization: int = 2,
        extra_args: Optional[Sequence[str]] = None,
        push_fmt: Optional[str] = None,
        spec_constants: Any = None,
        required_subgroup_size: Optional[int] = None,
        require_full_subgroups: bool = False,
        fp_mode: str = "default",
        robustness: object = "default",
        reflect: bool = True,
        use_cache: bool = True,
    ) -> None:
        from ._backend import _parse_robustness

        self.source = source
        self.source_path: Optional[Path] = Path(source) if isinstance(source, os.PathLike) else None
        self.entry = str(entry)
        self.push_fmt = _normalize_push_fmt(push_fmt)
        self.spec_constants = spec_constants
        self.required_subgroup_size = (
            int(required_subgroup_size) if required_subgroup_size is not None else None
        )
        self.require_full_subgroups = bool(require_full_subgroups)
        self.fp_mode = normalize_fp_mode(fp_mode)
        _parse_robustness(robustness)
        self.robustness = robustness

        self._explicit_target_env = target_env
        self._defines = dict(defines) if defines is not None else None
        self._include_dirs = list(include_dirs) if include_dirs is not None else None
        self._capabilities = list(capabilities) if capabilities is not None else None
        self._optimization = int(optimization)
        eff_extra = list(extra_args) if extra_args is not None else []
        if self.fp_mode in ("strict", "fast") and not any(
            a in ("-fp-mode", "-floating-point-mode") for a in eff_extra
        ):
            eff_extra.extend(["-fp-mode", "precise" if self.fp_mode == "strict" else "fast"])
        self._extra_args = eff_extra or None
        self._reflect = bool(reflect)
        self._use_cache = bool(use_cache)

        self._target_env = target_env or resolve_spirv_target_env()
        raw_spv, self.reflection = compile_slang_with_reflection(
            self.source,
            entry=self.entry,
            target_env=self._target_env,
            defines=self._defines,
            include_dirs=self._include_dirs,
            capabilities=self._capabilities,
            optimization=self._optimization,
            extra_args=self._extra_args,
            reflect=self._reflect,
            use_cache=self._use_cache,
        )
        self.spirv_bytes = maybe_apply_float_controls2(raw_spv, self.fp_mode)
        self.local_size = _extract_local_size(self.reflection)

    @property
    def target_env(self) -> str:
        """Active Vulkan SPIR-V target environment for this compiled kernel."""
        return self._target_env

    def _ensure_target_env(self) -> None:
        if self._explicit_target_env is not None:
            return
        cur_env = resolve_spirv_target_env()
        if cur_env != self._target_env:
            raw_spv, self.reflection = compile_slang_with_reflection(
                self.source,
                entry=self.entry,
                target_env=cur_env,
                defines=self._defines,
                include_dirs=self._include_dirs,
                capabilities=self._capabilities,
                optimization=self._optimization,
                extra_args=self._extra_args,
                reflect=self._reflect,
                use_cache=self._use_cache,
            )
            self.spirv_bytes = maybe_apply_float_controls2(raw_spv, self.fp_mode)
            self._target_env = cur_env
            self.local_size = _extract_local_size(self.reflection)

    def _resolve_push(self, push: Any) -> bytes:
        if push is None or push == b"":
            return b""
        if isinstance(push, (bytes, bytearray, memoryview)):
            return bytes(push)
        if isinstance(push, Sequence) and not isinstance(push, (str, bytes, bytearray)):
            if not self.push_fmt:
                raise TypeError("push_fmt must be set on SlangKernel when passing a push sequence")
            return struct.pack(self.push_fmt, *(_coerce_push_scalar(v) for v in push))
        raise TypeError(f"Unsupported push constant payload type: {type(push).__name__}")

    def _split_positional_args(self, args: Tuple[Any, ...], push: Any) -> Tuple[list[Any], bytes]:
        from ._backend import DeviceBuffer
        from .ndarray import ndarray

        bufs: list[Any] = []
        scalars: list[Any] = []
        seen_scalar = False
        for item in args:
            if isinstance(item, (ndarray, DeviceBuffer)):
                if seen_scalar:
                    raise TypeError("All buffer arguments must precede scalar push-constant arguments")
                bufs.append(item)
            else:
                seen_scalar = True
                scalars.append(item)

        if scalars:
            if push not in (None, b""):
                raise TypeError("Pass either positional scalar arguments or 'push=', not both")
            if not self.push_fmt:
                raise TypeError("push_fmt must be set on SlangKernel to pass positional scalar push constants")
            push_bytes = struct.pack(self.push_fmt, *(_coerce_push_scalar(v) for v in scalars))
        else:
            push_bytes = self._resolve_push(push)
        return bufs, push_bytes

    def dispatch(
        self,
        grid: Union[int, Sequence[int]],
        bufs: Sequence[Any] = (),
        push: Any = b"",
        *,
        offsets: Any = None,
        spec_constants: Any = None,
        required_subgroup_size: Optional[int] = None,
        require_full_subgroups: Optional[bool] = None,
        robustness: object = None,
    ) -> None:
        """Dispatch the compiled Slang compute shader with explicit buffers and push constants."""
        from ._backend import dispatch_spv_gpu

        self._ensure_target_env()
        push_bytes = self._resolve_push(push)
        g = _normalize_grid(grid)
        eff_spec = self.spec_constants if spec_constants is None else spec_constants
        eff_sg = self.required_subgroup_size if required_subgroup_size is None else int(required_subgroup_size)
        eff_full = self.require_full_subgroups if require_full_subgroups is None else bool(require_full_subgroups)
        eff_rob = self.robustness if robustness is None else robustness

        dispatch_spv_gpu(
            self.spirv_bytes,
            list(bufs),
            push_bytes,
            g,
            offsets=offsets,
            spec_constants=eff_spec,
            required_subgroup_size=eff_sg,
            require_full_subgroups=eff_full,
            robustness=eff_rob,
        )

    def __getitem__(self, grid: Union[int, Sequence[int]]):
        """Return a launcher bound to workgroup grid ``gx`` or ``(gx, gy)`` or ``(gx, gy, gz)``."""
        g = _normalize_grid(grid)

        def _launch(
            *args: Any,
            push: Any = b"",
            offsets: Any = None,
            spec_constants: Any = None,
            required_subgroup_size: Optional[int] = None,
            require_full_subgroups: Optional[bool] = None,
            robustness: object = None,
        ) -> None:
            bufs, push_bytes = self._split_positional_args(args, push)
            self.dispatch(
                g,
                bufs=bufs,
                push=push_bytes,
                offsets=offsets,
                spec_constants=spec_constants,
                required_subgroup_size=required_subgroup_size,
                require_full_subgroups=require_full_subgroups,
                robustness=robustness,
            )

        return _launch

    def dispatch_indirect(
        self,
        indirect_buf: Any,
        *args: Any,
        indirect_offset: int = 0,
        bufs: Optional[Sequence[Any]] = None,
        push: Any = b"",
        offsets: Any = None,
        spec_constants: Any = None,
        required_subgroup_size: Optional[int] = None,
        require_full_subgroups: Optional[bool] = None,
        robustness: object = None,
    ) -> None:
        """Dispatch the Slang kernel with GPU-resident (gx, gy, gz) workgroup counts."""
        from ._backend import dispatch_spv_indirect_gpu

        self._ensure_target_env()
        if args and bufs is not None:
            raise TypeError("Pass either positional arguments or 'bufs=', not both")
        if args:
            eff_bufs, push_bytes = self._split_positional_args(args, push)
        else:
            eff_bufs = list(bufs) if bufs is not None else []
            push_bytes = self._resolve_push(push)

        eff_spec = self.spec_constants if spec_constants is None else spec_constants
        eff_sg = self.required_subgroup_size if required_subgroup_size is None else int(required_subgroup_size)
        eff_full = self.require_full_subgroups if require_full_subgroups is None else bool(require_full_subgroups)
        eff_rob = self.robustness if robustness is None else robustness

        dispatch_spv_indirect_gpu(
            self.spirv_bytes,
            eff_bufs,
            indirect_buf,
            indirect_offset=indirect_offset,
            push_data=push_bytes,
            offsets=offsets,
            spec_constants=eff_spec,
            required_subgroup_size=eff_sg,
            require_full_subgroups=eff_full,
            robustness=eff_rob,
        )


def slang_kernel(source: Union[str, os.PathLike[str]], **kwargs: Any) -> SlangKernel:
    """Compile Slang compute shader source or file into a reusable ``SlangKernel``."""
    return SlangKernel(source, **kwargs)


def load_slang_kernel(path: Union[str, os.PathLike[str]], **kwargs: Any) -> SlangKernel:
    """Load and compile a ``.slang`` file on disk into a reusable ``SlangKernel``."""
    return SlangKernel(Path(path), **kwargs)


__all__ = [
    "SlangKernel",
    "compile_slang_to_spirv",
    "compile_slang_with_reflection",
    "find_slangc",
    "is_slang_available",
    "load_slang_kernel",
    "slang_compiler_info",
    "slang_kernel",
]

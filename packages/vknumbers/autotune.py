"""Autotune a 1-D ``@vnp.kernel`` over launch configurations.

The compiler decides registers; we decide how many threads share a workgroup.
That choice changes occupancy, memory access patterns and launch cost, and the
best value is device-specific. This module measures a small set of candidates,
verifies each one produces the same result as the default, and returns the
fastest correct variant.

Example::

    result = vnp.autotune(saxpy, out, a, b, 2.0, n, elements=n)
    result.kernel[result.grid](out, a, b, 2.0, n)

The kernel is assumed to be one-dimensional (``local_size`` y/z of 1). Inputs
are restored between candidates, so in-place kernels are supported too.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as _np

from .kernel import VulkanKernel

__all__ = ["autotune", "AutotuneResult", "clear_autotune_cache"]

_DEFAULT_LOCAL_SIZES = (32, 64, 128, 256)


@dataclass
class AutotuneResult:
    """Outcome of :func:`autotune`."""

    kernel: VulkanKernel
    local_size: Tuple[int, int, int]
    subgroup_size: Optional[int]
    grid: Tuple[int, int, int]
    baseline_ms: float
    best_ms: float
    speedup: float
    timings: List[Dict[str, Any]] = field(default_factory=list)
    cache_hit: bool = False

    def __repr__(self) -> str:
        return (
            f"AutotuneResult(local_size={self.local_size}, subgroup={self.subgroup_size}, "
            f"{self.baseline_ms:.3f} ms -> {self.best_ms:.3f} ms, {self.speedup:.2f}x)"
        )


def _cache_path() -> Path:
    override = os.environ.get("VKCASCADE_AUTOTUNE_CACHE")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "vknumbers" / "autotune.json"


def clear_autotune_cache() -> None:
    """Delete the on-disk autotune cache."""
    try:
        _cache_path().unlink()
    except FileNotFoundError:
        pass


def _load_cache() -> Dict[str, Any]:
    try:
        return json.loads(_cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _store_cache(key: str, entry: Dict[str, Any]) -> None:
    data = _load_cache()
    data[key] = entry
    path = _cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    except OSError:
        pass


def _snapshot(args: Sequence[Any]) -> List[Tuple[Any, _np.ndarray]]:
    snapshots = []
    for arg in args:
        if isinstance(arg, _np.ndarray) or not hasattr(arg, "_buf"):
            continue
        if getattr(arg, "_transposed_last2", False):
            raise ValueError("autotune() does not support transposed arrays")
        snapshots.append((arg, arg.to_numpy().copy()))
    return snapshots


def _restore(snapshots: Sequence[Tuple[Any, _np.ndarray]]) -> None:
    for arr, data in snapshots:
        arr._buf.upload(data, offset=arr._offset)


def _same(current: Sequence[_np.ndarray], reference: Sequence[_np.ndarray], tol: float) -> bool:
    if len(current) != len(reference):
        return False
    for got, expected in zip(current, reference):
        if got.shape != expected.shape:
            return False
        if not _np.allclose(got, expected, rtol=tol, atol=tol, equal_nan=True):
            return False
    return True


def _variant(kernel: VulkanKernel, local_size: int, subgroup: Optional[int]) -> VulkanKernel:
    return VulkanKernel(
        kernel.func,
        local_size=(local_size, 1, 1),
        required_subgroup_size=subgroup,
        require_full_subgroups=kernel.require_full_subgroups,
        fp_mode=kernel.fp_mode,
        expect_assume=kernel.expect_assume,
        robustness=kernel.robustness,
        maximal_reconvergence=kernel.maximal_reconvergence,
        derivative_group=kernel.derivative_group,
        backend=kernel.backend,
        autodiff=kernel.autodiff,
        structs=kernel.structs,
    )


def autotune(
    kernel: VulkanKernel,
    *args: Any,
    elements: int,
    candidates: Optional[Sequence[int]] = None,
    subgroup_sizes: Optional[Sequence[Optional[int]]] = None,
    reps: int = 7,
    warmup: int = 2,
    check: bool = True,
    tol: float = 1e-5,
    cache: bool = True,
) -> AutotuneResult:
    """Measure launch configurations for a 1-D kernel and return the best one.

    Args:
        kernel: a ``@vnp.kernel`` object with ``local_size`` y/z equal to 1.
        *args: the arguments passed to the kernel.
        elements: number of work items the grid must cover along x.
        candidates: local sizes to try (default 32, 64, 128, 256, filtered by the
            device limit). The kernel's current size is always included.
        subgroup_sizes: optional required subgroup sizes to try alongside each
            local size (``None`` means "let the driver decide").
        reps: timed rounds; every candidate runs once per round and the median
            is reported, so clock drift affects all candidates equally.
        warmup: untimed dispatches per candidate.
        check: verify each candidate against the default run before timing it.
        tol: absolute/relative tolerance for that check.
        cache: reuse a previous winner for the same source, device and grid.

    Returns:
        :class:`AutotuneResult` with the best kernel variant, its grid, timings
        and the speedup over the kernel's current configuration. The winner is
        dispatched once before returning, so output buffers hold its result.
    """
    import vknumbers as vnp

    if not isinstance(kernel, VulkanKernel):
        raise TypeError("autotune() expects a @vnp.kernel object")
    if kernel.autodiff:
        raise ValueError("autotune() does not support autodiff kernels")
    if kernel.local_size[1] != 1 or kernel.local_size[2] != 1:
        raise ValueError("autotune() supports one-dimensional kernels (local_size y/z = 1)")
    if int(elements) <= 0:
        raise ValueError("elements must be positive")

    info = vnp.device_info()
    max_invocations = int(info.get("max_workgroup_invocations", 1024))

    base_local = int(kernel.local_size[0])
    base_subgroup = kernel.required_subgroup_size

    sizes = [int(s) for s in (candidates or _DEFAULT_LOCAL_SIZES)]
    if base_local not in sizes:
        sizes.insert(0, base_local)
    sizes = [s for s in dict.fromkeys(sizes) if 1 <= s <= max_invocations]

    subgroups = list(subgroup_sizes) if subgroup_sizes is not None else [None]
    subgroups = [None if s is None else int(s) for s in dict.fromkeys(subgroups)]

    key = hashlib.sha256(
        json.dumps(
            {
                "device": info.get("name", ""),
                "source": kernel.python_source,
                "elements": int(elements),
                "sizes": sizes,
                "subgroups": subgroups,
                "fp_mode": kernel.fp_mode,
                "backend": kernel.backend,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    def grid_for(local: int) -> Tuple[int, int, int]:
        return ((int(elements) + local - 1) // local, 1, 1)

    if cache:
        entry = _load_cache().get(key)
        if entry and entry.get("local_size"):
            local = int(entry["local_size"])
            subgroup = entry.get("subgroup_size")
            subgroup = None if subgroup is None else int(subgroup)
            variant = _variant(kernel, local, subgroup)
            return AutotuneResult(
                kernel=variant,
                local_size=(local, 1, 1),
                subgroup_size=subgroup,
                grid=grid_for(local),
                baseline_ms=float(entry.get("ms", 0.0)),
                best_ms=float(entry.get("ms", 0.0)),
                speedup=1.0,
                timings=[],
                cache_hit=True,
            )

    snapshots = _snapshot(args)
    reference: List[_np.ndarray] = []
    if check:
        kernel[grid_for(base_local)](*args)
        vnp.flush()
        reference = [data.copy() for _, data in _snapshot(args)]
        _restore(snapshots)

    candidates_list: List[Tuple[int, Optional[int], VulkanKernel, Tuple[int, int, int]]] = []
    timings: List[Dict[str, Any]] = []

    for local in sizes:
        for subgroup in subgroups:
            same_as_base = local == base_local and subgroup == base_subgroup
            try:
                variant = kernel if same_as_base else _variant(kernel, local, subgroup)
            except Exception as exc:  # pragma: no cover - compiler rejection
                timings.append({"local_size": local, "subgroup_size": subgroup, "error": str(exc)})
                continue

            grid = grid_for(local)
            ok = True
            if check and reference:
                _restore(snapshots)
                variant[grid](*args)
                vnp.flush()
                current = [data.copy() for _, data in _snapshot(args)]
                ok = _same(current, reference, tol)
                _restore(snapshots)

            if not ok:
                timings.append({"local_size": local, "subgroup_size": subgroup, "ok": False})
                continue

            candidates_list.append((local, subgroup, variant, grid))

    if not candidates_list:
        raise RuntimeError("no candidate configuration produced a correct result")

    for _local, _subgroup, variant, grid in candidates_list:
        for _ in range(warmup):
            variant[grid](*args)
    vnp.flush()

    samples: List[List[float]] = [[] for _ in candidates_list]
    for _round in range(reps):
        for idx, (_local, _subgroup, variant, grid) in enumerate(candidates_list):
            start = time.perf_counter()
            variant[grid](*args)
            vnp.flush()
            samples[idx].append((time.perf_counter() - start) * 1e3)

    scores = [statistics.median(sample) for sample in samples]

    base_idx = 0
    for idx, (local, subgroup, _variant_kernel, _grid) in enumerate(candidates_list):
        if local == base_local and subgroup == base_subgroup:
            base_idx = idx
            break

    best_idx = min(range(len(scores)), key=lambda i: scores[i])
    baseline_ms = scores[base_idx]
    best_ms = scores[best_idx]

    for idx, (local, subgroup, _variant_kernel, _grid) in enumerate(candidates_list):
        timings.append(
            {"local_size": local, "subgroup_size": subgroup, "ms": scores[idx], "ok": True}
        )

    local, subgroup, winner, grid = candidates_list[best_idx]

    # Leave the winner's result in the caller's buffers, as a normal dispatch would.
    winner[grid](*args)
    vnp.flush()

    result = AutotuneResult(
        kernel=winner,
        local_size=(local, 1, 1),
        subgroup_size=subgroup,
        grid=grid,
        baseline_ms=baseline_ms,
        best_ms=best_ms,
        speedup=baseline_ms / best_ms if best_ms > 0 else 1.0,
        timings=timings,
    )

    if cache:
        _store_cache(
            key,
            {
                "local_size": local,
                "subgroup_size": subgroup,
                "ms": best_ms,
                "baseline_ms": baseline_ms,
            },
        )
    return result

"""Where should this operation run? Decide it out loud, or not at all.

A library that silently moves work between the CPU and the GPU is worse than one
that makes you choose: when a call is slow, nobody can tell whether it was the
device or the dispatcher. So every decision here is a value you can inspect,
log, or replace.

    import vknumbers as vnp
    vnp.calibrate()                 # measure this machine's constants
    vnp.backend_report()            # what it measured, and why it chose
    vnp.set_backend_trace(True)     # print each decision as it happens

    with vnp.backend("cpu"):        # force it for a scope
        ...
    vnp.set_backend_policy(MyPolicy())   # vendor APIs plug in here

The default policy is a two-term cost model fitted from measurement:

    t_gpu(n) = launch + n / gpu_rate
    t_cpu(n) = call   + n / cpu_rate

On unified memory there is no transfer term. On a discrete GPU the caller pays
one either way, because the array is already resident, which is why switching
per call mostly does not help there — batching does.
"""
from __future__ import annotations

import os
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Protocol

import numpy as _np

__all__ = [
    "Constants",
    "Decision",
    "CostModelPolicy",
    "calibrate",
    "choose",
    "constants",
    "set_backend",
    "get_backend",
    "backend",
    "set_backend_policy",
    "get_backend_policy",
    "set_backend_trace",
    "backend_report",
    "recent_decisions",
]


@dataclass(frozen=True)
class Constants:
    """What this machine costs, as fitted by :func:`calibrate`."""

    device: str = "unknown"
    uma: bool = True
    launch_s: float = 55e-6          # fixed cost of a GPU dispatch
    gpu_ns_per_elem: float = 0.42    # marginal cost of one element on the GPU
    cpu_ns_per_elem: float = 2.10    # ... and on the host
    cpu_call_s: float = 3e-6         # fixed cost of one host call
    measured: bool = False

    def t_gpu(self, n: int) -> float:
        return self.launch_s + n * self.gpu_ns_per_elem * 1e-9

    def t_cpu(self, n: int) -> float:
        return self.cpu_call_s + n * self.cpu_ns_per_elem * 1e-9

    def crossover(self) -> float:
        """Element count where the two models agree."""
        slope = self.cpu_ns_per_elem - self.gpu_ns_per_elem
        if slope <= 0:
            return float("inf")
        return max(0.0, (self.launch_s - self.cpu_call_s) * 1e9 / slope)


@dataclass(frozen=True)
class Decision:
    """One choice, with the arithmetic that produced it."""

    op: str
    n: int
    backend: str
    reason: str
    t_gpu_s: float
    t_cpu_s: float
    mode: str = "auto"

    def explain(self) -> str:
        return (
            f"{self.op}(n={self.n:,}) -> {self.backend}  [{self.reason}]  "
            f"gpu {self.t_gpu_s * 1e3:.3f} ms vs cpu {self.t_cpu_s * 1e3:.3f} ms"
        )


class Policy(Protocol):
    """Anything that can choose a backend. Vendor APIs implement this."""

    def choose(self, op: str, n: int, dtype: Any, const: Constants) -> Decision:
        ...


class CostModelPolicy:
    """Default policy: pick whichever model predicts less time."""

    def choose(self, op: str, n: int, dtype: Any, const: Constants) -> Decision:
        t_gpu, t_cpu = const.t_gpu(n), const.t_cpu(n)
        if t_gpu <= t_cpu:
            reason = f"gpu wins above {const.crossover():,.0f} elements"
            return Decision(op, n, "gpu", reason, t_gpu, t_cpu)
        reason = f"below the {const.crossover():,.0f}-element crossover"
        return Decision(op, n, "cpu", reason, t_gpu, t_cpu)


_STATE: Dict[str, Any] = {
    "mode": "auto",
    "policy": CostModelPolicy(),
    "const": Constants(),
    "log": [],
    "trace": bool(os.environ.get("VKOPS_BACKEND_TRACE")),
}


def constants() -> Constants:
    return _STATE["const"]


def get_backend() -> str:
    return _STATE["mode"]


_ALPHA_WARNED = {"done": False}


def _advise_alpha() -> None:
    """Say once that the whole decision API is early-stage, not just 'auto'."""
    if _ALPHA_WARNED["done"]:
        return
    warnings.warn(
        "vknumbers backend selection is early-stage alpha: the cost constants are "
        "measured but provisional, 'auto' switches on a size threshold only, and the "
        "API may change. Pass 'cpu' or 'gpu' when the choice matters.",
        stacklevel=3,
    )
    _ALPHA_WARNED["done"] = True


def set_backend(mode: str) -> None:
    """Force a backend, or select 'auto'.

    The whole decision layer is early-stage alpha. 'auto' uses the measured size
    threshold and does not yet consult the cost model, so it is not a promise.
    """
    if mode not in ("auto", "gpu", "cpu"):
        raise ValueError("backend must be 'auto', 'gpu' or 'cpu'")
    _advise_alpha()
    _STATE["mode"] = mode


@contextmanager
def backend(mode: str):
    """Force a backend for the duration of a block."""
    previous = _STATE["mode"]
    set_backend(mode)
    # set_backend has already delivered the alpha advisory.
    try:
        yield
    finally:
        _STATE["mode"] = previous


def set_backend_policy(policy: Policy) -> None:
    if not hasattr(policy, "choose"):
        raise TypeError("policy must provide choose(op, n, dtype, constants)")
    _STATE["policy"] = policy


def get_backend_policy() -> Policy:
    return _STATE["policy"]


def set_backend_trace(on: bool = True) -> None:
    _STATE["trace"] = bool(on)


def choose(op: str, n: int, dtype: Any = None) -> Decision:
    """Decide where `op` on `n` elements should run, and record why."""
    mode = _STATE["mode"]
    const: Constants = _STATE["const"]
    if mode == "cpu":
        decision = Decision(op, n, "cpu", "forced by the caller", const.t_gpu(n), const.t_cpu(n), mode)
    elif mode == "gpu":
        decision = Decision(op, n, "gpu", "forced by the caller", const.t_gpu(n), const.t_cpu(n), mode)
    else:
        decision = _STATE["policy"].choose(op, n, dtype, const)
        decision = replace(decision, mode=mode)
    _STATE["log"].append(decision)
    del _STATE["log"][:-200]
    if _STATE["trace"]:
        print(decision.explain())
    return decision


def recent_decisions(limit: int = 10) -> List[Decision]:
    return _STATE["log"][-limit:]


def backend_report(limit: int = 8) -> str:
    const: Constants = _STATE["const"]
    lines = [
        f"device      {const.device}",
        f"memory      {'unified' if const.uma else 'discrete'}",
        f"mode        {_STATE['mode']}  (decision layer: early alpha"
        + (", auto uses a size threshold only" if _STATE["mode"] == "auto" else "")
        + ")",
        f"constants   launch {const.launch_s * 1e6:.1f} us, "
        f"gpu {const.gpu_ns_per_elem:.2f} ns/elem, cpu {const.cpu_ns_per_elem:.2f} ns/elem"
        f"{'' if const.measured else '  (defaults, run calibrate())'}",
        f"crossover   {const.crossover():,.0f} elements",
    ]
    recent = recent_decisions(limit)
    if recent:
        lines.append("recent decisions")
        lines.extend(f"  {d.explain()}" for d in recent)
    return "\n".join(lines)


def calibrate(sizes: Optional[List[int]] = None, repeats: int = 7) -> Constants:
    """Fit the two cost models on this machine and install them."""
    from . import device as _device
    from . import flush as _flush
    from . import ops as _ops
    from .creation import array as _array

    sizes = sizes or [4096, 16384, 65536, 262144, 1_048_576]
    rng = _np.random.default_rng(0)

    def timed(fn, repeats: int = repeats) -> float:
        samples = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            _flush()
            samples.append(time.perf_counter() - t0)
        return float(_np.median(samples))

    gpu_ms, cpu_ms, used = [], [], []
    for n in sizes:
        a = _array(rng.random(n).astype(_np.float32))
        b = _array(rng.random(n).astype(_np.float32))
        ah = rng.random(n).astype(_np.float32)
        bh = rng.random(n).astype(_np.float32)
        for _ in range(2):
            _ops.add(a, b)
        gpu_ms.append(timed(lambda: _ops.add(a, b)))
        cpu_ms.append(timed(lambda: ah + bh, repeats=3))
        used.append(n)

    g_slope, g_launch = _np.polyfit(used, gpu_ms, 1)
    c_slope, c_call = _np.polyfit(used, cpu_ms, 1)

    try:
        info = _device.device_info()
        name, uma = str(info.get("name", "unknown")), bool(info.get("uma", True))
    except Exception:
        name, uma = "unknown", True

    const = Constants(
        device=name,
        uma=uma,
        launch_s=max(float(g_launch), 0.0),
        gpu_ns_per_elem=max(float(g_slope), 1e-12) * 1e9,
        cpu_ns_per_elem=max(float(c_slope), 1e-12) * 1e9,
        cpu_call_s=max(float(c_call), 0.0),
        measured=True,
    )
    _STATE["const"] = const
    return const

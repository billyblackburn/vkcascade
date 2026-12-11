"""vkops backend advisor: measure this machine and say where work belongs.

Run it instead of guessing::

    python -m vknumbers.advisor
    python -m vknumbers.advisor --op mul --sizes 4096 262144 1048576

It reports, per operation and size, what the host costs, what the device costs
with and without queuing, and what moving the data between them costs. Nothing
here changes library behaviour; it only answers the question.
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Callable, List, Optional, Tuple

import numpy as np

from . import creation, ops
from ._backend import async_enabled, flush as _flush, set_async
from .device import device_info, device_name

__all__ = ["advise", "advise_call"]

DEFAULT_SIZES = (4_096, 65_536, 262_144, 1_048_576, 4_194_304)
OPS = {
    "add": (ops.add, np.add),
    "mul": (ops.multiply, np.multiply),
}


def _median_us(fn: Callable[[], object], repeats: int, flush: bool = True) -> float:
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if flush:
            _flush()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples)) * 1e6


def _bench_add(gpu_op, cpu_op, n: int) -> Tuple[float, float, float, float]:
    """(sync gpu, async gpu, cpu, round trip) in microseconds."""
    a = np.random.default_rng(0).random(n).astype(np.float32)
    b = np.random.default_rng(1).random(n).astype(np.float32)
    x, y = creation.array(a), creation.array(b)

    set_async(False)
    gpu_op(x, y)
    _flush()
    sync = _median_us(lambda: gpu_op(x, y), repeats=20)

    set_async(True)
    for _ in range(20):
        gpu_op(x, y)
    _flush()
    count = 200 if n <= 262_144 else (40 if n <= 1_048_576 else 15)
    t0 = time.perf_counter()
    for _ in range(count):
        gpu_op(x, y)
    _flush()
    asy = (time.perf_counter() - t0) / count * 1e6
    set_async(False)

    cpu = _median_us(lambda: cpu_op(a, b), repeats=max(5, count // 4), flush=False)

    x.to_numpy()  # warm
    back = _median_us(lambda: creation.array(x.to_numpy()), repeats=5)

    del x, y
    return sync, asy, cpu, back


def advise(sizes: Optional[List[int]] = None, op: str = "add") -> str:
    """Return the advisor report as text. Pure measurement; changes nothing."""
    sizes = list(sizes or DEFAULT_SIZES)
    gpu_op, cpu_op = OPS.get(op, (None, None))
    if gpu_op is None:
        raise ValueError(f"unknown op {op!r}; choose from {', '.join(OPS)}")

    info = device_info()
    lines = [
        f"vkops backend advisor - {device_name()}",
        f"memory: {'unified' if info.get('uma') else 'discrete'}"
        f"   api: {info.get('api_version')}   driver: {info.get('driver_name')}",
        "",
        f"  {'n':>10}  {'sync gpu':>9}  {'async gpu':>10}  {'cpu':>8}  {'round trip':>11}   verdict",
    ]

    rows = []
    for n in sizes:
        sync, asy, cpu, back = _bench_add(gpu_op, cpu_op, n)
        rows.append((n, sync, asy, cpu, back))
        if asy < cpu + back:
            verdict = "device (data is already there)"
        elif cpu < asy:
            verdict = "host, if the data starts there"
        else:
            verdict = "either way"
        lines.append(
            f"  {n:>10,}  {sync:>8.1f}u  {asy:>9.1f}u  {cpu:>7.1f}u  {back:>10.1f}u   {verdict}"
        )

    smallest = rows[0]
    lines += [
        "",
        "what this means",
        f"  - moving one array costs about {smallest[4]:.0f} us at {smallest[0]:,} elements,"
        " and it grows from there",
        "  - so never switch host/device per call; keep the array where it is",
        f"  - queued device work is {smallest[1] / max(smallest[2], 1e-9):.1f}x cheaper"
        " than waiting after each op at the smallest size measured",
        "  - vnp.set_async(True) turns queuing on; to_numpy() and fallback paths sync",
        "  - if you already hold numpy arrays, keeping them on the host is cheapest;"
        " the round-trip column is what leaving it would cost",
    ]
    return "\n".join(lines)


def advise_call(
    fn: Callable[[], object],
    *,
    cpu: Optional[Callable[[], object]] = None,
    repeats: int = 7,
    label: str = "workload",
) -> str:
    """Time a workload the way a notebook actually runs it, and print the result.

    Measures `fn` twice: with the default per-call waiting, and queued with
    ``set_async(True)``. Pass `cpu=` a callable doing the same work on the host
    to include a CPU column. Prints a short report and returns it as text.
    """
    was_async = async_enabled()

    set_async(False)
    fn()  # warm pipelines and the allocator
    _flush()
    sync_times = []
    for _ in range(max(3, repeats)):
        t0 = time.perf_counter()
        fn()
        _flush()
        sync_times.append(time.perf_counter() - t0)

    set_async(True)
    fn()
    _flush()
    t0 = time.perf_counter()
    for _ in range(max(3, repeats)):
        fn()
    _flush()
    async_per_run = (time.perf_counter() - t0) / max(3, repeats)
    set_async(was_async)

    sync_ms = float(np.median(sync_times)) * 1e3
    async_ms = async_per_run * 1e3
    lines = [f"{label}: {len(sync_times)} runs"]
    lines.append(f"  wait after each op : {sync_ms:9.3f} ms")
    lines.append(f"  queued (set_async) : {async_ms:9.3f} ms"
                 f"   {sync_ms / max(async_ms, 1e-9):4.1f}x faster")

    if cpu is not None:
        cpu()  # warm
        cpu_times = []
        for _ in range(max(3, repeats)):
            t0 = time.perf_counter()
            cpu()
            cpu_times.append(time.perf_counter() - t0)
        cpu_ms = float(np.median(cpu_times)) * 1e3
        lines.append(f"  host (same work)   : {cpu_ms:9.3f} ms"
                     + ("   cheaper: keep it on the host"
                        if cpu_ms < async_ms else "   device is ahead"))

    if sync_ms > async_ms * 1.2:
        lines.append("  -> wrap loops like this in vnp.set_async(True)")
    elif cpu is not None and cpu_ms < async_ms:
        lines.append("  -> this workload is fine on the host; do not move data for it")
    else:
        lines.append("  -> no clear win; leave it as it is")

    text = "\n".join(lines)
    print(text)
    return text


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--op", default="add", choices=sorted(OPS))
    parser.add_argument("--sizes", type=int, nargs="*", default=None)
    args = parser.parse_args(argv)

    print(advise(sizes=args.sizes, op=args.op))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

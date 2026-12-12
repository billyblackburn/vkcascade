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
import json
import pathlib
import os
import sys
import time
from contextlib import contextmanager
from typing import Callable, List, Optional, Tuple

import numpy as np

from . import creation, ops
from ._backend import async_enabled, flush as _flush, set_async
from .device import device_info, device_name

__all__ = ["advise", "advise_call", "advised", "advise_history"]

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
        f"  {'n':>10}  {'gpu sync':>9}  {'gpu queued':>11}  {'cpu':>8}  {'round trip':>11}   verdict",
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
    lines.append(f"  gpu, waiting       : {sync_ms:9.3f} ms")
    lines.append(f"  gpu, queued        : {async_ms:9.3f} ms"
                 f"   {sync_ms / max(async_ms, 1e-9):4.1f}x faster")

    if cpu is not None:
        cpu()  # warm
        cpu_times = []
        for _ in range(max(3, repeats)):
            t0 = time.perf_counter()
            cpu()
            cpu_times.append(time.perf_counter() - t0)
        cpu_ms = float(np.median(cpu_times)) * 1e3
        lines.append(f"  cpu (numpy)        : {cpu_ms:9.3f} ms"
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



# ----------------------------------------------------------------------
# Block recording: a labelled scope, per-operation attribution, history
# ----------------------------------------------------------------------

_RECORD = {"active": False, "ops": []}


def note_op(name: str, n: int, seconds: float) -> None:
    """Called by the dispatch paths; free when nothing is being recorded."""
    if _RECORD["active"]:
        _RECORD["ops"].append((name, int(n), float(seconds)))


def _history_path() -> pathlib.Path:
    override = os.environ.get("VKOPS_ADVISE_HISTORY")
    if override:
        return pathlib.Path(override)
    base = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache"))
    return base / "vknumbers" / "advise_history.json"


def _append_history(entry: dict) -> None:
    path = _history_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        records = json.loads(path.read_text()) if path.exists() else []
    except Exception:
        records = []
    records.append(entry)
    try:
        path.write_text(json.dumps(records[-500:], indent=1))
    except Exception:
        pass


@contextmanager
def advised(label: str = "block", *, history: bool = True):
    """Time a block, attribute it to operations, and record it for later.

        with vnp.advised("preprocessing"):
            normalise(df)
            build_graph(edges)
    """
    from ._backend import flush as _flush, spv_runtime_info

    before = spv_runtime_info()
    previous = list(_RECORD["ops"]), _RECORD["active"]
    _RECORD["ops"], _RECORD["active"] = [], True
    t0 = time.perf_counter()
    try:
        yield
    finally:
        _flush()
        elapsed = time.perf_counter() - t0
        _RECORD["active"] = False
        ops = list(_RECORD["ops"])
        _RECORD["ops"] = previous[0]

        after = spv_runtime_info()
        submits = (after["sync2_submits"] + after["legacy_submits"]
                   - before["sync2_submits"] - before["legacy_submits"])

        print(f"{label}: {elapsed * 1e3:.3f} ms, {submits} submit(s), {len(ops)} recorded op(s)")
        if ops:
            groups = {}
            for name, n, seconds in ops:
                g = groups.setdefault(name, [0, 0.0])
                g[0] += 1
                g[1] += seconds
            ranked = sorted(groups.items(), key=lambda kv: kv[1][1], reverse=True)
            print(f"  {'op':<14} {'calls':>6} {'time':>10} {'share':>7}")
            for name, (count, seconds) in ranked[:8]:
                share = seconds / elapsed if elapsed else 0.0
                print(f"  {name:<14} {count:>6} {seconds * 1e3:>8.3f}ms {share * 100:>6.1f}%")

        if history:
            _append_history({
                "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "label": label,
                "ms": round(elapsed * 1e3, 3),
                "submits": int(submits),
                "ops": len(ops),
                "device": device_name(),
            })


def advise_history(limit: int = 10, label: Optional[str] = None) -> str:
    """Print recorded blocks, with the delta against the previous run of the same label."""
    path = _history_path()
    if not path.exists():
        return "no history yet: wrap a block in vnp.advised(\"name\")"
    try:
        records = json.loads(path.read_text())
    except Exception as exc:
        return f"could not read {path}: {exc}"
    if label:
        records = [r for r in records if r.get("label") == label]
    records = records[-limit:]

    lines = [f"{'when':<20} {'label':<18} {'ms':>10} {'submits':>8} {'vs prev':>9}"]
    previous = {}
    for r in records:
        prev = previous.get(r["label"])
        delta = "" if prev is None else f"{(r['ms'] - prev) / prev * 100:+.1f}%"
        previous[r["label"]] = r["ms"]
        lines.append(f"{r['t']:<20} {r['label']:<18} {r['ms']:>10.3f} {r.get('submits', 0):>8} {delta:>9}")
    text = "\n".join(lines)
    print(text)
    return text

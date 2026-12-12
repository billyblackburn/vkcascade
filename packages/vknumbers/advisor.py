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

__all__ = ["advise", "advise_data", "advise_call", "advised", "advise_history"]

DEFAULT_SIZES = (4_096, 65_536, 262_144, 1_048_576, 4_194_304)
# name: (device op, host op, bytes moved per element, takes one array).
# An elementwise op reads two arrays and writes one; a reduction reads one.
OPS = {
    "add": (ops.add, np.add, 12, False),
    "mul": (ops.multiply, np.multiply, 12, False),
    "sum": (ops.sum, np.sum, 4, True),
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


def _bench_op(gpu_op, cpu_op, n: int, unary: bool = False) -> Tuple[float, float, float, float]:
    """(sync gpu, async gpu, cpu, round trip) in microseconds."""
    a = np.random.default_rng(0).random(n).astype(np.float32)
    x = creation.array(a)
    if unary:
        call_gpu = lambda: gpu_op(x)
        call_cpu = lambda: cpu_op(a)
        y = None
    else:
        b = np.random.default_rng(1).random(n).astype(np.float32)
        y = creation.array(b)
        call_gpu = lambda: gpu_op(x, y)
        call_cpu = lambda: cpu_op(a, b)

    set_async(False)
    call_gpu()
    _flush()
    sync = _median_us(call_gpu, repeats=20)

    set_async(True)
    for _ in range(20):
        call_gpu()
    _flush()
    count = 200 if n <= 262_144 else (40 if n <= 1_048_576 else 15)
    t0 = time.perf_counter()
    for _ in range(count):
        call_gpu()
    _flush()
    asy = (time.perf_counter() - t0) / count * 1e6
    set_async(False)

    cpu = _median_us(call_cpu, repeats=max(5, count // 4), flush=False)

    x.to_numpy()  # warm
    back = _median_us(lambda: creation.array(x.to_numpy()), repeats=5)

    del x, y
    return sync, asy, cpu, back


def _verdict(queued_us: float, cpu_us: float, back_us: float) -> str:
    """Where one call belongs, given where its data already is.

    The question is not which processor is faster; it is which is faster
    *including* getting the data there. So the device can be the right answer
    at a size where the CPU is faster, because a round trip costs more than the
    difference. That is what "if resident" means below.
    """
    if queued_us + back_us <= cpu_us:
        return "device, even from the host"
    if queued_us <= cpu_us:
        return "device if resident"
    if cpu_us + back_us <= queued_us:
        return "host: move it back once"
    return "host if resident"


def _measure(sizes: Optional[List[int]], op: str) -> dict:
    """Measure one operation and return the data both renderers consume."""
    sizes = list(sizes or DEFAULT_SIZES)
    gpu_op, cpu_op, bytes_per, unary = OPS.get(op, (None, None, 12, False))
    if gpu_op is None:
        raise ValueError(f"unknown op {op!r}; choose from {', '.join(OPS)}")

    info = device_info()

    # A cold GPU can measure an order of magnitude slower than a warm one: a
    # Tesla T4 reported 10.8 GB/s on the first pass and 129.6 on the second.
    # Discard a full pass before recording anything.
    for n in sizes:
        _bench_op(gpu_op, cpu_op, n, unary=unary)

    measurements = []
    for n in sizes:
        sync, asy, cpu, back = _bench_op(gpu_op, cpu_op, n, unary=unary)
        gbs = n * bytes_per / max(asy, 1e-9) / 1e3
        measurements.append({
            "n": n,
            "gpu_sync_us": round(sync, 1),
            "gpu_queued_us": round(asy, 1),
            "cpu_us": round(cpu, 1),
            "round_trip_us": round(back, 1),
            "gpu_gbs": round(gbs, 1),
            "verdict": _verdict(asy, cpu, back),
        })

    gains = [(m["n"], m["gpu_sync_us"] / max(m["gpu_queued_us"], 1e-9))
             for m in measurements]
    best_n, best_gain = max(gains, key=lambda item: item[1])

    large = [m["gpu_gbs"] for m in measurements if m["n"] >= 1_048_576]
    flat = None
    if len(large) >= 2 and min(large) > 0 and max(large) / min(large) <= 1.25:
        flat = round(float(np.median(large)), 1)

    return {
        "device": device_name(),
        "driver": info.get("driver_name"),
        "api_version": info.get("api_version"),
        "memory": "unified" if info.get("uma") else "discrete",
        "op": op,
        "bytes_per_element": bytes_per,
        "measurements": measurements,
        "queue_gain": {"best_n": best_n, "best_ratio": round(best_gain, 1)},
        "flat_bandwidth_gbs": flat,
        "warmed": True,
    }


def advise_data(sizes: Optional[List[int]] = None, op: str = "add") -> dict:
    """Return the advisor measurements as a dictionary -- the ``--json`` shape."""
    return _measure(sizes, op)


def advise(sizes: Optional[List[int]] = None, op: str = "add") -> str:
    """Return the advisor report as text. Pure measurement; changes nothing."""
    data = _measure(sizes, op)
    rows = data["measurements"]
    lines = [
        f"vkops backend advisor - {data['device']}",
        f"op: {data['op']}   memory: {data['memory']}"
        f"   api: {data['api_version']}   driver: {data['driver']}",
        "",
        f"  {'n':>10}  {'gpu sync':>9}  {'gpu queued':>11}  {'cpu':>8}"
        f"  {'round trip':>11}  {'gpu GB/s':>9}   verdict",
    ]
    for row in rows:
        lines.append(
            f"  {row['n']:>10,}  {row['gpu_sync_us']:>8.1f}u"
            f"  {row['gpu_queued_us']:>9.1f}u  {row['cpu_us']:>7.1f}u"
            f"  {row['round_trip_us']:>10.1f}u  {row['gpu_gbs']:>9.1f}"
            f"   {row['verdict']}"
        )

    smallest = rows[0]
    gain = data["queue_gain"]
    if gain["best_ratio"] >= 1.05:
        queue_line = (f"  - queuing is up to {gain['best_ratio']:.1f}x cheaper than waiting"
                      f" (at {gain['best_n']:,}); it is not a constant, so read the"
                      " column at your size")
    else:
        queue_line = ("  - queuing does not help this op here; each call is already"
                      " waiting for the device")

    plateau_line = None
    if data["flat_bandwidth_gbs"] is not None:
        plateau_line = (f"  - from 1M up the device is flat at"
                        f" {data['flat_bandwidth_gbs']:.1f} GB/s:"
                        " bandwidth-bound rather than dispatch-bound")

    lines += [
        "",
        "  (second pass; the first pass settled the clocks and the allocator)",
        "",
        "what this means",
        f"  - moving one array costs about {smallest['round_trip_us']:.0f} us at"
        f" {smallest['n']:,} elements, and it grows from there",
        "  - so never switch host/device per call; keep the array where it is",
        queue_line,
        "  - 'if resident' means the faster processor is only faster if the data"
        " is already there; the round trip would cost more than the difference",
        "  - the GB/s column is queued device work divided by bytes moved; a flat"
        " plateau across sizes is a bandwidth ceiling, not a fixed cost",
        *([plateau_line] if plateau_line else []),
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
    parser.add_argument("--json", action="store_true",
                        help="print the measurements as JSON for scripts")
    args = parser.parse_args(argv)

    if args.json:
        print(json.dumps(advise_data(sizes=args.sizes, op=args.op), indent=1))
    else:
        print(advise(sizes=args.sizes, op=args.op))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())



# ----------------------------------------------------------------------
# Block recording: a labelled scope, per-operation attribution, history
# ----------------------------------------------------------------------

_RECORD = {"active": False, "ops": [], "depth": 0}


class _NoopOp:
    """Shared no-op context returned when nothing is recording."""

    __slots__ = ()

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


_NOOP_OP = _NoopOp()


class _RecordingOp:
    __slots__ = ("name", "n", "t0")

    def __init__(self, name: str, n: int):
        self.name = name
        self.n = int(n)
        self.t0 = 0.0

    def __enter__(self):
        _RECORD["depth"] = 1
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        _RECORD["depth"] = 0
        _RECORD["ops"].append((self.name, self.n, time.perf_counter() - self.t0))
        return False


def record_op(name: str, n: int = 0):
    """Attribute the enclosed work to `name`, if a block is being recorded.

    Nearly free when nothing is recording: the inactive path allocates one
    shared no-op context and does no timing. Nested calls collapse into the
    outermost one: if `sort` is built from `argsort` and `take`, a recorded
    block reports `sort`, not its pieces. Without that, a composed call would
    be counted once per internal step and the shares would be meaningless.
    """
    if not _RECORD["active"] or _RECORD["depth"]:
        return _NOOP_OP
    return _RecordingOp(name, n)


def note_op(name: str, n: int, seconds: float) -> None:
    """Record an operation whose timing is already measured.

    Kept for callers that time around a dispatch themselves; new code should
    prefer :func:`record_op`, which handles nesting.
    """
    if _RECORD["active"] and not _RECORD["depth"]:
        _RECORD["ops"].append((name, int(n), float(seconds)))


def _history_path() -> pathlib.Path:
    override = os.environ.get("VKOPS_ADVISE_HISTORY")
    if override:
        return pathlib.Path(override)
    base = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache"))
    return base / "vknumbers" / "advise_history.json"


def _read_history() -> list:
    path = _history_path()
    if not path.exists():
        return []
    try:
        records = json.loads(path.read_text())
    except Exception:
        return []
    return records if isinstance(records, list) else []


def _append_history(entry: dict) -> None:
    path = _history_path()
    records = _read_history()
    records.append(entry)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(records[-500:], indent=1))
    except Exception:
        pass


@contextmanager
def advised(label: str = "block", *, history: bool = True):
    """Time a block, attribute it to operations, and record it for later.

        with vnp.advised("preprocessing"):
            normalise(df)
            build_graph(edges)

    Each operation is timed around its dispatch, so a queued op shows issue
    cost. The caller's final wait for the device is reported as a `wait` row,
    and time that is neither an op nor a wait is called unaccounted rather
    than being attributed to whatever ran last.
    """
    from ._backend import flush as _flush, spv_runtime_info

    before = spv_runtime_info()
    previous = list(_RECORD["ops"]), _RECORD["active"], _RECORD["depth"]
    _RECORD["ops"], _RECORD["active"], _RECORD["depth"] = [], True, 0
    t0 = time.perf_counter()
    try:
        yield
    finally:
        t_flush = time.perf_counter()
        _flush()
        wait = time.perf_counter() - t_flush
        elapsed = time.perf_counter() - t0
        _RECORD["active"] = previous[1]
        _RECORD["depth"] = previous[2]
        ops = list(_RECORD["ops"])
        _RECORD["ops"] = previous[0]

        after = spv_runtime_info()
        submits = (after["sync2_submits"] + after["legacy_submits"]
                   - before["sync2_submits"] - before["legacy_submits"])

        attributed = sum(seconds for _, _, seconds in ops)

        print(f"{label}: {elapsed * 1e3:.3f} ms, {submits} submit(s),"
              f" {len(ops)} recorded op(s)")
        if ops:
            groups = {}
            for name, n, seconds in ops:
                g = groups.setdefault(name, [0, 0.0])
                g[0] += 1
                g[1] += seconds
            ranked = sorted(groups.items(), key=lambda kv: kv[1][1], reverse=True)
            print(f"  {'op':<14} {'calls':>6} {'time':>10} {'share':>7}")
            for name, (count, seconds) in ranked[:8]:
                op_share = seconds / elapsed if elapsed else 0.0
                print(f"  {name:<14} {count:>6} {seconds * 1e3:>8.3f}ms {op_share * 100:>6.1f}%")
            rest = ranked[8:]
            if rest:
                rest_calls = sum(count for _, (count, _) in rest)
                rest_time = sum(seconds for _, (_, seconds) in rest)
                rest_share = rest_time / elapsed if elapsed else 0.0
                print(f"  {'other':<14} {rest_calls:>6} {rest_time * 1e3:>8.3f}ms"
                      f" {rest_share * 100:>6.1f}%")
            if wait > 1e-4:
                wait_share = wait / elapsed if elapsed else 0.0
                print(f"  {'wait':<14} {'':>6} {wait * 1e3:>8.3f}ms {wait_share * 100:>6.1f}%")

        unaccounted = elapsed - attributed - wait
        if submits > 0 and not ops and elapsed > 2e-4:
            print("  no instrumented operations: this call ran outside the recorded paths")
        elif unaccounted > max(2e-4, 0.10 * elapsed):
            print(f"  {unaccounted * 1e3:.3f} ms unaccounted:"
                  " cpu-side work or an uninstrumented path")

        device = device_name()
        previous_run = None
        if history:
            for record in reversed(_read_history()):
                if (record.get("label") == label
                        and record.get("device") == device
                        and record.get("ms")):
                    previous_run = record
                    break
            if previous_run is not None:
                old_ms = float(previous_run["ms"])
                delta = (elapsed * 1e3 - old_ms) / old_ms * 100
                print(f"  vs previous run: {delta:+.1f}%"
                      f"  ({old_ms:.3f} -> {elapsed * 1e3:.3f} ms)")

            _append_history({
                "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "label": label,
                "ms": round(elapsed * 1e3, 3),
                "submits": int(submits),
                "ops": len(ops),
                "wait_ms": round(wait * 1e3, 3),
                "device": device,
            })


def advise_history(limit: int = 10, label: Optional[str] = None) -> str:
    """Print recorded blocks, with the delta against the previous run of the same label."""
    path = _history_path()
    if not path.exists():
        return "no history yet: wrap a block in vnp.advised(\"name\")"
    records = _read_history()
    if not records:
        return f"no readable history at {path}"
    if label:
        records = [r for r in records if r.get("label") == label]
    records = records[-limit:]

    lines = [f"{'when':<20} {'label':<18} {'ms':>10} {'wait':>8} {'submits':>8} {'vs prev':>9}"]
    previous = {}
    for r in records:
        prev = previous.get(r["label"])
        delta = "" if prev is None else f"{(r['ms'] - prev) / prev * 100:+.1f}%"
        previous[r["label"]] = r["ms"]
        lines.append(
            f"{r['t']:<20} {r['label']:<18} {r['ms']:>10.3f}"
            f" {r.get('wait_ms', 0.0):>8.3f} {r.get('submits', 0):>8} {delta:>9}"
        )
    text = "\n".join(lines)
    print(text)
    return text

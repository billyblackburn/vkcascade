"""Performance suite: one benchmark per package/function, with a stored baseline.

    python benchmarks/suite.py                 # run, compare to baseline.json
    python benchmarks/suite.py --write         # refresh the baseline
    python benchmarks/suite.py --threshold 10  # fail on >10% regression

A benchmark is a name, fixed inputs, and a callable. Names are `package.function`
so a failure says which surface got slower. Run it before and after a change:

    pixi run bench-suite
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

import numpy as np

import vkdataframes as vpd
import vkgfx
import vknumbers as vnp
import vksparse

BASELINE = pathlib.Path(__file__).with_name("baseline.json")

rng = np.random.default_rng(0)


# --- vknumbers ------------------------------------------------------
N_ADD = 1_048_576
a_gpu = vnp.array(rng.random(N_ADD).astype(np.float32))
b_gpu = vnp.array(rng.random(N_ADD).astype(np.float32))

M = 512
m1 = vnp.array(rng.standard_normal((M, M)).astype(np.float32))
m2 = vnp.array(rng.standard_normal((M, M)).astype(np.float32))

N_SUM = 4_194_304
sum_gpu = vnp.array(rng.random(N_SUM).astype(np.float32))

N_SORT = 1_048_576
sort_gpu = vnp.array(rng.random(N_SORT).astype(np.float32))


# --- vkdataframes ---------------------------------------------------
N_ROWS = 10_000
df = vpd.DataFrame({
    "g": rng.integers(0, 100, N_ROWS).astype(np.int32),
    "v": rng.random(N_ROWS).astype(np.float32),
})


# --- vksparse -------------------------------------------------------
N_SP = 4096
dense = rng.standard_normal((N_SP, N_SP)).astype(np.float32)
dense[dense < 1.5] = 0.0
csr = vksparse.csr_matrix(dense)
x_sp = vnp.array(rng.random(N_SP).astype(np.float32))


# --- vkgfx ----------------------------------------------------------
canvas = vkgfx.Canvas(256, 256, bg=0)


# Benchmarks whose *session* state moves by more than the threshold with identical
# inputs. spmv was measured at 0.27 ms and 0.61 ms on the same day, each with a
# within-run spread under 7%; that is the GPU's power state, not the code. These
# are reported and written, never failed.
UNSTABLE = {"vksparse.spmv"}

BENCHMARKS = {
    "vknumbers.add": (lambda: vnp.add(a_gpu, b_gpu), 20),
    "vknumbers.matmul": (lambda: m1 @ m2, 3),
    "vknumbers.sum": (lambda: vnp.sum(sum_gpu), 10),
    "vknumbers.sort": (lambda: vnp.sort(sort_gpu), 3),
    "vknumbers.median": (lambda: vnp.median(sort_gpu), 3),
    "vkdataframes.groupby_sum": (lambda: df.groupby("g").sum(), 10),
    "vkdataframes.groupby_std": (lambda: df.groupby("g").std(), 10),
    "vkdataframes.sort_values": (lambda: df.sort_values("v"), 5),
    "vksparse.spmv": (lambda: vksparse.spmv(csr, x_sp), 20),
    "vkgfx.fill_256": (lambda: canvas.rect(0, 0, 256, 256, 0x3366FF), 20),
}


def run_one(fn, repeats: int) -> float:
    fn()
    vnp.flush()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        vnp.flush()
        samples.append((time.perf_counter() - t0) * 1e3)
    return float(statistics.median(samples))


def measure(fn, repeats: int, runs: int) -> tuple[float, float]:
    """Best of `runs` medians, and the spread between them as a fraction.

    Interference on this machine is one-sided (clocks drop, work gets slower), so
    the minimum is a more stable statistic than the median across sessions.
    """
    medians = [run_one(fn, repeats) for _ in range(runs)]
    best = float(min(medians))
    spread = (max(medians) - min(medians)) / best if best else 0.0
    return best, spread


DPM_LEVEL = pathlib.Path("/sys/class/drm/card0/device/power_dpm_force_performance_level")


def pin_clocks(enable: bool) -> str:
    """Try to hold the GPU at its top power state; return a status line."""
    if not DPM_LEVEL.exists():
        return "clocks: no DPM control on this system"
    try:
        previous = DPM_LEVEL.read_text().strip()
    except OSError as exc:
        return f"clocks: cannot read DPM level ({exc})"
    if not enable:
        return f"clocks: {previous} (not pinned)"
    try:
        DPM_LEVEL.write_text("high")
        return f"clocks: pinned high (was {previous})"
    except OSError:
        return ("clocks: cannot pin without root -- run\n"
                "  echo high | sudo tee /sys/class/drm/card0/device/power_dpm_force_performance_level\n"
                "before the suite, and 'echo auto' after")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="replace the baseline")
    parser.add_argument("--threshold", type=float, default=15.0,
                        help="percent regression that fails the run")
    parser.add_argument("--runs", type=int, default=3,
                        help="independent runs per benchmark; the best median is used")
    parser.add_argument("--spread-cap", type=float, default=20.0,
                        help="benchmarks noisier than this percent are reported, not failed")
    parser.add_argument("--pin-clocks", action="store_true",
                        help="hold the GPU at its top power state (needs root)")
    args = parser.parse_args(argv)

    print(pin_clocks(args.pin_clocks))

    results, spreads = {}, {}
    for name, (fn, repeats) in BENCHMARKS.items():
        ms, spread = measure(fn, repeats, args.runs)
        results[name] = round(ms, 3)
        spreads[name] = round(spread * 100, 1)

    baseline = {}
    if BASELINE.exists() and not args.write:
        baseline = json.loads(BASELINE.read_text()).get("results", {})

    width = max(len(n) for n in results)
    print(f"{'benchmark':<{width}}  {'ms':>9}  {'spread':>7}  {'vs baseline':>12}")
    regressions, noisy = [], []
    for name, ms in results.items():
        spread = spreads[name]
        old = baseline.get(name)
        if name in UNSTABLE:
            note = "  (unstable between sessions)" if old else ""
            delta_text = "" if not old else f"{(ms - old) / old * 100:+.1f}%"
            print(f"{name:<{width}}  {ms:>9.3f}  {spread:>6.1f}%  {delta_text:>12}{note}")
            continue
        if old:
            delta = (ms - old) / old * 100
            flag = ""
            if spread > args.spread_cap:
                flag = "  (noisy, not failed)"
                noisy.append(name)
            elif delta > args.threshold:
                flag = "  <-- regression"
                regressions.append((name, delta))
            elif delta < -args.threshold:
                flag = "  (faster)"
            print(f"{name:<{width}}  {ms:>9.3f}  {spread:>6.1f}%  {delta:>+11.1f}%{flag}")
        else:
            print(f"{name:<{width}}  {ms:>9.3f}  {spread:>6.1f}%  {'new':>12}")

    if args.write or not BASELINE.exists():
        BASELINE.write_text(json.dumps({
            "device": vnp.device_name(),
            "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "runs": args.runs,
            "results": results,
        }, indent=1))
        print(f"\nbaseline written to {BASELINE.name} ({len(results)} benchmarks)")

    if regressions:
        print(f"\n{len(regressions)} benchmark(s) regressed by more than {args.threshold:.0f}%:")
        for name, delta in regressions:
            print(f"  {name}  {delta:+.1f}%")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

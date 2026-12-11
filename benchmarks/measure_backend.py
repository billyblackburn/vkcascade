"""Measure the two constants behind a "should this run on the GPU?" decision.

For a memory-bound elementwise op the GPU cost is roughly

    t_gpu(n) = launch + n / bandwidth

and the CPU cost is

    t_cpu(n) = call_overhead + n / cpu_bandwidth

Fitting both from measurements gives the crossover directly: below it the host
wins, above it the GPU does, and the gap is the number a dispatcher would use.

Run: PYTHONPATH=packages python benchmarks/measure_backend.py
"""
from __future__ import annotations

import numpy as np
import time

import vknumbers as vnp


def timed(fn, repeat=9):
    """Median wall time of `fn`, in seconds, including the GPU sync."""
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        vnp.flush()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


def fit(sizes, times):
    """Least-squares t = a + b*n over the measured points."""
    n = np.asarray(sizes, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    b, a = np.polyfit(n, t, 1)
    return a, b


def main() -> None:
    sizes = [64, 256, 1024, 4096, 16384, 65536, 262144, 1_048_576, 4_194_304]

    print(f"{'n':>10}  {'gpu us':>9}  {'cpu us':>9}  {'winner':>6}")
    gpu_times, cpu_times, used = [], [], []
    for n in sizes:
        x = vnp.array(np.random.rand(n).astype(np.float32))
        y = vnp.array(np.random.rand(n).astype(np.float32))
        xh = np.random.rand(n).astype(np.float32)
        yh = np.random.rand(n).astype(np.float32)

        for _ in range(3):  # warm the pipeline and the allocator
            vnp.add(x, y)
            vnp.flush()

        g = timed(lambda: vnp.add(x, y))
        c = timed(lambda: xh + yh, repeat=3)

        gpu_times.append(g)
        cpu_times.append(c)
        used.append(n)
        print(f"{n:>10}  {g*1e6:9.1f}  {c*1e6:9.1f}  {'GPU' if g < c else 'CPU':>6}")

    g_a, g_b = fit(used, gpu_times)
    c_a, c_b = fit(used, cpu_times)
    print()
    print(f"gpu: launch {g_a*1e6:7.1f} us  +  {g_b*1e9:6.2f} ns/elem"
          f"   (~{4/g_b/1e9:.0f} GB/s for read+write of 4 B/elem)")
    print(f"cpu: call   {c_a*1e6:7.1f} us  +  {c_b*1e9:6.2f} ns/elem")

    # Where the two lines cross: a_g + b_g*n = a_c + b_c*n
    if g_b != c_b:
        n_star = (c_a - g_a) / (g_b - c_b)
        print(f"crossover: n = {n_star:,.0f} elements")
    else:
        print("crossover: the slopes are equal, only the intercept matters")


if __name__ == "__main__":
    main()

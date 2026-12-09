"""Compare the PIL and GPU backends of vkplot.line_chart."""
import statistics
import time

import numpy as np

import vkplot


def ink(img):
    a = np.asarray(img.convert("RGB"), dtype=np.int16)
    return (a.sum(axis=2) != a[0, 0].sum())


def bench(n, reps=5):
    x = np.linspace(0.0, 10.0, n)
    y = np.sin(x) + 0.15 * np.sin(7.3 * x)
    series = [(x, y, "signal")]
    out = {}
    for backend in ("pil", "gpu"):
        vkplot.line_chart(series, backend=backend, width=900, height=340)  # warm
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            img = vkplot.line_chart(series, backend=backend, width=900, height=340)
            times.append((time.perf_counter() - t0) * 1e3)
        out[backend] = (statistics.median(times), img)
    pa, pb = ink(out["pil"][1]), ink(out["gpu"][1])
    diff = np.logical_xor(pa, pb).sum() / max(1, pa.sum())
    return out["pil"][0], out["gpu"][0], diff * 100


print(f"{'points':>8} {'PIL ms':>8} {'GPU ms':>8} {'speedup':>8} {'ink diff':>9}")
for n in (1_000, 10_000, 100_000, 1_000_000):
    pil_ms, gpu_ms, diff = bench(n, reps=3 if n >= 1_000_000 else 5)
    print(f"{n:>8,} {pil_ms:>8.2f} {gpu_ms:>8.2f} {pil_ms / gpu_ms:>7.2f}x {diff:>8.1f}%")

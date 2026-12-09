"""Density rasterization: vkgfx vs NumPy at chart resolution."""
import statistics
import time

import numpy as np

import vkgfx


def make_points(n, seed=0):
    rng = np.random.default_rng(seed)
    k = rng.integers(0, 3, size=n)
    xs = np.empty(n, dtype=np.float32)
    ys = np.empty(n, dtype=np.float32)
    for i, (mx, my, sx, sy) in enumerate([(0.0, 0.0, 1.0, 1.0),
                                          (3.0, 2.0, 0.6, 1.4),
                                          (-2.5, 3.0, 1.6, 0.5)]):
        m = k == i
        xs[m] = rng.normal(mx, sx, m.sum())
        ys[m] = rng.normal(my, sy, m.sum())
    return xs, ys


def numpy_density(xs, ys, w, h):
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    px = ((xs - xmin) / (xmax - xmin + 1e-9) * (w - 1)).astype(np.int32)
    py = ((1.0 - (ys - ymin) / (ymax - ymin + 1e-9)) * (h - 1)).astype(np.int32)
    out = np.zeros((h, w), dtype=np.uint32)
    np.add.at(out, (py, px), 1)
    return out


W, H = 900, 340
print(f"{'points':>9} {'gpu ms':>8} {'numpy ms':>9} {'speedup':>8} {'peak ok':>8}")
for n in (100_000, 1_000_000, 5_000_000):
    xs, ys = make_points(n)
    canvas = vkgfx.Canvas(W, H, bg=0)
    canvas.density(xs, ys, 0, 0, W, H, ["#000000", "#ffffff"])  # warm

    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        peak = canvas.density(xs, ys, 0, 0, W, H, ["#000000", "#ffffff"])
        times.append((time.perf_counter() - t0) * 1e3)

    t0 = time.perf_counter()
    ref = numpy_density(xs, ys, W, H)
    cpu_ms = (time.perf_counter() - t0) * 1e3

    ok = peak == int(ref.max())
    print(f"{n:>9,} {statistics.median(times):>8.2f} {cpu_ms:>9.2f} "
          f"{cpu_ms / statistics.median(times):>7.2f}x {str(ok):>8}")

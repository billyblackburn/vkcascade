"""Benchmark: vknumbers.cub (CUB/Thrust) + vkscipy.sparse (cuSPARSE/cuDSS) on Vulkan vs NumPy CPU.

Run: PYTHONPATH=packages pixi run python benchmarks/bench_cub_sparse.py
"""

import time

import numpy as np

import vknumbers as vnp
from vknumbers import cub
from vkscipy import sparse
from vkscipy.sparse import linalg as sla


def bench(fn, reps=5):
    r = fn()
    if hasattr(r, "to_numpy"):
        r.to_numpy()
    t = time.perf_counter()
    for _ in range(reps):
        r = fn()
    if isinstance(r, tuple):
        r = r[0]
    if hasattr(r, "to_numpy"):
        r.to_numpy()
    return (time.perf_counter() - t) / reps * 1e3


def poisson2d(g):
    n = g * g
    off = -np.ones(n - 1)
    off[np.arange(1, n) % g == 0] = 0
    far = -np.ones(n - g)
    return sparse.diags([4.0 * np.ones(n), off, off, far, far], [0, 1, -1, g, -g], shape=(n, n))


def main():
    rng = np.random.default_rng(0)
    n = 1 << 22  # 4M
    xf = rng.standard_normal(n).astype(np.float32)
    xi = rng.integers(-2**31, 2**31 - 1, n, dtype=np.int64).astype(np.int32)
    keys = np.sort(rng.integers(0, n // 64, n)).astype(np.int32)
    gf, gi, gk = vnp.asarray(xf), vnp.asarray(xi), vnp.asarray(keys)

    rows = [
        ("inclusive_scan f32 (4M)", lambda: cub.inclusive_scan(gf), lambda: np.cumsum(xf)),
        ("radix_sort i32 (4M)", lambda: cub.radix_sort(gi), lambda: np.sort(xi)),
        ("argsort f32 (4M)", lambda: cub.argsort(gf), lambda: np.argsort(xf, kind="stable")),
        ("select_flagged (4M)", lambda: cub.select_flagged(gf, gi), lambda: xf[xi != 0]),
        ("reduce_by_key sum (4M)", lambda: cub.reduce_by_key(gk, gf),
         lambda: np.add.reduceat(xf, np.unique(keys, return_index=True)[1])),
    ]
    print(f"{'primitive':28s} {'Vulkan GPU':>12s} {'NumPy CPU':>12s} {'speedup':>8s}")
    for name, g, c in rows:
        tg, tc = bench(g), bench(c)
        print(f"{name:28s} {tg:10.2f}ms {tc:10.2f}ms {tc / tg:7.1f}x")

    P = poisson2d(1000)
    Pd_rows = P.shape[0]
    x = vnp.asarray(rng.standard_normal(Pd_rows).astype(np.float32))
    P.dot(x).to_numpy()
    t = time.perf_counter()
    with vnp.batch():
        for _ in range(50):
            y = P.dot(x)
    y.to_numpy()
    dt = (time.perf_counter() - t) / 50
    print(f"\nSpMV 2D Poisson 1M rows, nnz={P.nnz:,}: {dt * 1e3:.3f} ms "
          f"({2 * P.nnz / dt / 1e9:.2f} GFLOP/s, {(P.nnz * 8 + Pd_rows * 12) / dt / 1e9:.1f} GB/s)")

    P = poisson2d(316)
    b = vnp.asarray(rng.standard_normal(P.shape[0]).astype(np.float32))
    for name, fn in (("CG", lambda: sla.cg(P, b, rtol=1e-5)),
                     ("PCG (Jacobi)", lambda: sla.cg(P, b, rtol=1e-5, M="jacobi")),
                     ("BiCGSTAB", lambda: sla.bicgstab(P, b, rtol=1e-5, maxiter=1500))):
        fn()
        t = time.perf_counter()
        xs, info = fn()
        xs.to_numpy()
        print(f"{name:14s} 2D Poisson n={P.shape[0]:,}: {(time.perf_counter() - t) * 1e3:7.1f} ms (info={info})")


if __name__ == "__main__":
    main()

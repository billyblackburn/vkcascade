"""PageRank throughput on generated graphs (fused single-kernel iteration)."""

import statistics
import time

import numpy as np

import vkgraph


def make_graph(n, degree=6, seed=0):
    rng = np.random.default_rng(seed)
    src = np.repeat(np.arange(n, dtype=np.int32), degree)
    dst = rng.integers(0, n, size=n * degree, dtype=np.int32)
    return vkgraph.Graph(n, list(zip(src.tolist(), dst.tolist())), directed=True)


def main():
    print(f"{'nodes':>8} {'edges':>10} {'ms/iter':>9} {'sweeps/s':>9}")
    for n in (10_000, 40_000, 160_000, 640_000):
        g = make_graph(n)
        g.pagerank(max_iter=5, tol=0.0)  # warmup
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            g.pagerank(max_iter=20, tol=0.0)
            samples.append((time.perf_counter() - t0) * 1e3 / 20)
        ms = statistics.median(samples)
        print(f"{n:>8,} {g.csr.nnz:>10,} {ms:>9.2f} {1000 / ms:>9.1f}")


if __name__ == "__main__":
    main()

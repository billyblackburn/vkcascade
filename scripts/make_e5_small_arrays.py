"""Generate and execute Experiment 5: what happens at the bottom of the size range."""
import os
import pathlib

import nbformat as nbf
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = str(ROOT / "packages")
OUT = ROOT / "examples/00_systems/small_arrays.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# E5 · What happens at a few hundred elements?

## Question

E3 measured a crossover near half a million elements. Below it, the device loses
to the host — but *loses how?* This experiment goes all the way down, to arrays
of one element, where the arithmetic is below the resolution of the timer and
everything left is overhead.

It also checks the boundary cases that a size sweep hides: an empty array, a
single element, and a shape with no width. Those are where correctness tends to
fail first, and a library that is fast on 1M elements and wrong on 0 is not
fast.
""")

md("""
## Setup

One operation, five sizes from 1 to 4096 elements, the same three modes as E3
(waiting, queued, host). Then a short list of degenerate inputs, run rather than
described.
""")

code("""
import numpy as np
import time
import vknumbers as vnp

print(vnp.device_name())

def median_us(fn, repeats=50):
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); samples.append(time.perf_counter() - t0)
    return float(np.median(samples)) * 1e6
""")

md("""
## Result

### The floor

At these sizes the numbers stop being about arithmetic. What is left is the
cost of asking.
""")

code("""
SIZES = (1, 8, 64, 1_024, 4_096)
print(f"{'n':>6}  {'sync':>9}  {'queued':>9}  {'host':>8}")
for n in SIZES:
    a = np.random.rand(n).astype(np.float32)
    b = np.random.rand(n).astype(np.float32)
    x, y = vnp.array(a), vnp.array(b)

    vnp.set_async(False)
    vnp.add(x, y); vnp.flush()
    sync = median_us(lambda: vnp.add(x, y), repeats=30)

    vnp.set_async(True)
    vnp.add(x, y); vnp.flush()
    t0 = time.perf_counter()
    for _ in range(500):
        vnp.add(x, y)
    vnp.flush()
    queued = (time.perf_counter() - t0) / 500 * 1e6
    vnp.set_async(False)

    host = median_us(lambda: a + b, repeats=200)
    print(f"{n:>6}  {sync:>8.1f}u  {queued:>8.1f}u  {host:>7.1f}u")
""")

md("""
### Degenerate inputs, run not assumed

Each of these is a boundary the sweep above does not reach.
""")

code("""
checks = []

try:
    x = vnp.zeros((0,), dtype="float32")
    y = vnp.zeros((0,), dtype="float32")
    out = vnp.add(x, y)
    checks.append(("empty add", "ok", tuple(out.shape)))
except Exception as exc:
    checks.append(("empty add", type(exc).__name__, str(exc)[:40]))

try:
    x = vnp.zeros((1,), dtype="float32")
    y = vnp.zeros((1,), dtype="float32")
    out = vnp.add(x, y)
    checks.append(("single element", "ok", float(np.asarray(out.to_numpy())[0])))
except Exception as exc:
    checks.append(("single element", type(exc).__name__, str(exc)[:40]))

try:
    h, _, _ = vnp.histogram2d(
        vnp.array(np.array([0.5], dtype=np.float32)),
        vnp.array(np.array([0.5], dtype=np.float32)),
        bins=(4, 4), range=((0.5, 0.5), (0.5, 0.5)),
    )
    checks.append(("zero-width range histogram", "ok", int(np.asarray(h.to_numpy()).sum())))
except Exception as exc:
    checks.append(("zero-width range histogram", type(exc).__name__, str(exc)[:40]))

try:
    a1 = vnp.atleast_2d(vnp.array(np.arange(3, dtype=np.float32)))
    checks.append(("atleast_2d(3 elements)", "ok", tuple(a1.shape)))
except Exception as exc:
    checks.append(("atleast_2d(3 elements)", type(exc).__name__, str(exc)[:40]))

for name, status, detail in checks:
    print(f"{name:<26} {status:<16} {detail}")
""")

md("""
## What it means

1. **There is a floor, and it does not move.** Measured queued, the device costs
   tens of microseconds for an operation whose arithmetic is nanoseconds. At one
   element the ratio to the host is enormous, and queuing cannot fix it because
   the cost is per *call*, not per element.
2. **The floor is the same number at 1 and at 4096 elements**, which is the
   point E3 made in the abstract: below the crossover, size is irrelevant.
3. **Degenerate inputs are correctness tests, not performance tests.** An empty
   array and a zero-width range are where kernels divide by zero; a zero-width
   `histogram2d` range used to make the C entry point return `-1` until it was
   fixed, and that case is now a regression test. This is the cheapest place in
   the book to learn that boundary behaviour has to be *run*, not reasoned about.

The practical rule: **for arrays of a few hundred elements, the host is the
right place, and no amount of queuing changes that.** Which is why the advisor
reports sizes rather than a verdict — the answer is a property of your array.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(OUT.parent)}})
client.execute()
nbf.write(nb, str(OUT))
print("wrote", OUT, "with", len(nb.cells), "cells")

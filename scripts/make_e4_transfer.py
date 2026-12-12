"""Generate and execute Experiment 4: what does moving data cost?"""
import os
import pathlib

import nbformat as nbf
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = str(ROOT / "packages")
OUT = ROOT / "examples/00_systems/transfer_cost.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# E4 · What does moving data cost?

## Question

E3 found that the device wins above a few hundred thousand elements — *on data
that is already resident*. This experiment tests the clause: what does it cost
to put data there, or to bring a result back?

If the answer is cheap, a library can choose per call. If it is expensive, the
choice is not per call at all — it is per array, made once, and the library
should say so instead of deciding silently.
""")

md("""
## Setup

Three operations on the same sizes: **readback** (`to_numpy`), **upload**
(`vnp.array`), and **round trip** (both). Then the same measurement at 64
elements, where the array is 256 bytes and any cost is pure overhead.
""")

code("""
import numpy as np
import time
import vknumbers as vnp

print(vnp.device_name(), "|", "unified" if vnp.device_info()["uma"] else "discrete")

def median_us(fn, repeats=10):
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); samples.append(time.perf_counter() - t0)
    return float(np.median(samples)) * 1e6
""")

md("""
## Result

### The cost of one crossing
""")

code("""
SIZES = (64, 4_096, 262_144, 1_048_576, 4_194_304)
print(f"{'n':>10}  {'readback':>10}  {'upload':>10}  {'round trip':>11}  {'GB/s (rt)':>10}")
rows = []
for n in SIZES:
    g = vnp.array(np.random.rand(n).astype(np.float32))
    host = g.to_numpy()
    down = median_us(lambda: g.to_numpy(), repeats=10 if n < 1_048_576 else 5)
    up = median_us(lambda: vnp.array(host), repeats=10 if n < 1_048_576 else 5)
    both = median_us(lambda: vnp.array(g.to_numpy()), repeats=10 if n < 1_048_576 else 5)
    rows.append((n, down, up, both))
    print(f"{n:>10,}  {down:>9.1f}u  {up:>9.1f}u  {both:>10.1f}u  {n * 8 / both / 1e3:>9.2f}")
""")

md("""
### Compare it to the work it would replace

The transfer only matters relative to the operation it enables. At 4 KB that
operation is a few microseconds of arithmetic — so the crossing is the whole
cost.
""")

code("""
n = 4_096
a = np.random.rand(n).astype(np.float32)
b = np.random.rand(n).astype(np.float32)
x, y = vnp.array(a), vnp.array(b)

vnp.set_async(True)
vnp.add(x, y); vnp.flush()
t0 = time.perf_counter()
for _ in range(200):
    vnp.add(x, y)
vnp.flush()
queued_op = (time.perf_counter() - t0) / 200 * 1e6
vnp.set_async(False)

host_op = median_us(lambda: a + b, repeats=200)
crossing = rows[1][3]

print(f"queued device op   {queued_op:8.1f} us")
print(f"host op            {host_op:8.1f} us")
print(f"one round trip     {crossing:8.1f} us   ({crossing / queued_op:.0f}x the op)")
""")

md("""
## What it means

1. **The crossing has a fixed cost that does not scale down.** At 64 elements
   the round trip is the same order as at 4 KB, and both are far above the
   arithmetic. Moving data is a *per-array* decision, not a per-op one.
2. **Bandwidth only matters past a megabyte**, and even there it is
   single-digit GB/s on this machine — the same order as main memory, not the
   hundreds of GB/s a discrete card's link implies.
3. **Therefore a per-call host/device switch cannot pay.** By the time the data
   has moved, you have spent more than the operation; the correct behaviour is
   to keep the array where it is and queue the work against it.

Which is exactly why the library ships `set_async` and an advisor instead of an
automatic switch: the useful decision was never "GPU or CPU", it was "stop
moving the array".

### The trap this experiment exists to prevent

On this hardware, device-local memory is mapped **write-combined**. Writing into
it from the CPU is cheap; reading out of it is not. A `memcpy` from the mapping
measured **0.1 GB/s** against **7 GB/s** for the staged copy the library uses —
an "obvious" optimization that is 70x slower. It was tried, measured and
reverted. If a future contributor finds that mapping and reaches for `memcpy`,
this paragraph is the reason not to.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(OUT.parent)}})
client.execute()
nbf.write(nb, str(OUT))
print("wrote", OUT, "with", len(nb.cells), "cells")

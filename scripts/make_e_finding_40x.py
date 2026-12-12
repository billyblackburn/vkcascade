"""Generate and execute the 'how a 40x was found' experiment."""
import os
import pathlib

import nbformat as nbf
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = str(ROOT / "packages")
OUT = ROOT / "examples/00_systems/finding_a_40x.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# How do you find a 40x win?

## Question

A performance suite runs nine benchmarks and one of them is sixty times slower
than the hardware allows. Nothing crashed, every test passed, and no user would
have reported it — the function was simply slow in a way that looks normal from
the outside.

How do you find that, and how do you know when you have found it? This
experiment walks the method on a real case: `vnp.sum`.
""")

md("""
## Setup

Two instruments from earlier experiments — the per-function suite with a stored
baseline, and the advisor's per-operation attribution — plus one reference point:
**what the hardware can do.** A GPU that moves data at ~30 GB/s cannot sum at
0.5 GB/s unless something is wrong.

The measurement below is live; the "before" numbers are from the baseline commit
that first ran the suite.
""")

code("""
import time
import numpy as np
import vknumbers as vnp

print(vnp.device_name())

def bandwidth(n, ms):
    return n * 4 / (ms * 1e-3) / 1e9

def median_ms(fn, repeats=7):
    fn(); vnp.flush()
    s = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); vnp.flush(); s.append(time.perf_counter() - t0)
    return float(np.median(s)) * 1e3
""")

md("""
## Result

### The number that started it

The first suite run reported, in milliseconds:

| n | `vnp.sum` | implied bandwidth |
|---|---|---|
| 1,048,576 | 7.92 | 0.5 GB/s |
| 4,194,304 | 31.32 | 0.5 GB/s |
| 16,777,216 | 118.55 | 0.6 GB/s |

Flat at half a gigabyte per second regardless of size. That flatness is the
clue: a bandwidth problem would scale, a fixed cost would not appear at three
sizes, and a **serial** reduce looks exactly like this.

### The reference point

An elementwise op on the same machine, measured the same way:
""")

code("""
n = 4_194_304
a = vnp.array(np.random.rand(n).astype(np.float32))
b = vnp.array(np.random.rand(n).astype(np.float32))
add_ms = median_ms(lambda: vnp.add(a, b))
print(f"add  : {add_ms:7.3f} ms  -> {bandwidth(n, add_ms):5.1f} GB/s  (read a, read b, write out)")
print(f"sum  : {median_ms(lambda: vnp.sum(a)):7.3f} ms  -> {bandwidth(n, median_ms(lambda: vnp.sum(a))):5.1f} GB/s")
""")

md("""
Two orders of magnitude apart, on the same array. The fix was structural:
`ggml_sum` reduces the whole array in **one workgroup**, so the kernel runs on
one compute unit while the memory system waits.

The replacement is a two-pass tree: one workgroup per 2,048 elements writes a
partial sum, then the partials are reduced until one value remains.

### After
""")

code("""
print(f"{'n':>10}  {'sum':>9}  {'GB/s':>7}")
for n in (1_048_576, 4_194_304, 16_777_216):
    g = vnp.array(np.random.rand(n).astype(np.float32))
    ms = median_ms(lambda: vnp.sum(g))
    print(f"{n:>10,}  {ms:>8.3f}ms  {bandwidth(n, ms):>6.1f}")
""")

md("""
### What the tool says now

Attribution inside a labelled block, which is how the same method works for
anything you write. One caveat, and it matters: the per-operation time is the
**CPU cost of issuing the call**, not the time the GPU spends executing it. The
block total includes the wait, so the two numbers answer different questions —
"which call is expensive to issue" versus "how long did the work take".
""")

code("""
g = vnp.array(np.random.rand(4_194_304).astype(np.float32))
with vnp.advised("one sum"):
    vnp.sum(g)
""")

md("""
## What it means

The method is four steps, and none of them requires knowing the kernel:

1. **Measure per function, against a stored baseline.** Not "the library feels
   fast" — nine numbers, one of which is wrong.
2. **Compare to a physical bound.** 0.5 GB/s versus 30 GB/s is not a tuning
   question; it says the work is not being spread across the device.
3. **Read the shape of the slowness.** Flat across sizes means a fixed limit
   (one workgroup), not bandwidth.
4. **Prove the fix with the same instrument.** The suite reports `-97.5%` for
   `vknumbers.sum`; the advisor attributes the new time to `sum` inside a block.

The honest caveat: this win was found because a suite existed. Without a stored
baseline and a hardware reference, 30 ms for a sum of four million floats looks
entirely normal — it is fast enough to ship and slow enough to be wrong.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(OUT.parent)}})
client.execute()
nbf.write(nb, str(OUT))
print("wrote", OUT, "with", len(nb.cells), "cells")

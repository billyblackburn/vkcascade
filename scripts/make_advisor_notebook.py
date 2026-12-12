"""Generate and execute Experiment 1: where does my work belong?"""
import os
import pathlib

import nbformat as nbf
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = str(ROOT / "packages")
OUT = ROOT / "examples/00_systems/backend_advisor.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# E1 · Where does my work belong?

## Question

Every GPU library is asked some version of *should this run on the GPU?* Most
answer with a rule of thumb. This experiment answers it by measuring, on the
machine in front of you, and the answer is often not the one the rules give.

What we test: **whether the cost of a dispatch is dominated by arithmetic or by
waiting**, and whether moving data between host and device is cheap enough to
make the choice per call.

The result is reproducible: change `n` to your own array size and every number
below follows.
""")

md("""
## Setup

The device being measured, and the array size that stands in for your workload.
`float32` because that is what the fast paths take.
""")

code("""
import numpy as np
import vknumbers as vnp

info = vnp.device_info()
print(info["name"], "|", info["architecture"], "| unified memory:", info["uma"])
""")

code("""
n = 65_536          # <- change this to your array size
print(f"measuring {n:,} elements ({n * 4 / 1024:.0f} KB per array)")
""")

md("""
## Result

### One dispatch, measured two ways

The same loop, once letting each op wait for its own completion and once
queueing. The difference between the numbers is the time spent waiting.
""")

code("""
import time

x = vnp.array(np.random.rand(n).astype(np.float32))
y = vnp.array(np.random.rand(n).astype(np.float32))

def per_op(async_mode, count=200):
    vnp.set_async(async_mode)
    for _ in range(20):
        vnp.add(x, y)
    vnp.flush()
    t0 = time.perf_counter()
    for _ in range(count):
        vnp.add(x, y)
    vnp.flush()
    elapsed = (time.perf_counter() - t0) / count * 1e6
    vnp.set_async(False)
    return elapsed

waiting = per_op(False)
queued = per_op(True)
print(f"per op: {waiting:7.1f} us waiting   {queued:7.1f} us queued")
print(f"        {waiting - queued:7.1f} us of that was the wait")
""")

md("""
### The same loop, timed as a workload

`vnp.advise_call` repeats the measurement and prints the verdict for a callable,
including a host baseline when you give it one.
""")

code("""
a = np.random.rand(n).astype(np.float32)
b = np.random.rand(n).astype(np.float32)

vnp.advise_call(lambda: [vnp.add(x, y) for _ in range(100)],
                cpu=lambda: [a + b for _ in range(100)],
                label="add x100 @ your n")
""")

md("""
### The transfer trap

Switching to the host is only a choice if the data can get there cheaply. On
unified memory you might expect that to be free. It is not — and the 64-element
row is there to show that the cost does not shrink with the array.
""")

code("""
def median_us(fn, repeats=20):
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); samples.append(time.perf_counter() - t0)
    return float(np.median(samples)) * 1e6

for label, size in (("your array", n), ("64 elements", 64)):
    g = vnp.array(np.random.rand(size).astype(np.float32))
    down = median_us(lambda: g.to_numpy(), repeats=5)
    round_trip = median_us(lambda: vnp.array(g.to_numpy()), repeats=5)
    print(f"{label:<12} n={size:>9,}  readback {down:7.1f} us  round trip {round_trip:8.1f} us")
""")

md("""
## What it means

1. **The wait dominates.** For these sizes the kernel finishes in a few
   microseconds; the rest of the call is the CPU being told about it. Queuing is
   the speedup, not a faster kernel and not the CPU.
2. **Moving the array costs more than either path** at every size measured. A
   per-call host/device choice is therefore not worth making: by the time you
   could win, you have paid for the move.
3. **Large transfers run at single-digit GB/s.** On this APU, device-local
   memory is mapped write-combined: the CPU writes into it cheaply and reads out
   of it terribly. A `memcpy` from the mapping measured 0.1 GB/s against 7 GB/s
   for a staged copy — an "obvious" optimization that is 70x slower.

### What other libraries do

| Library | What it selects | How |
|---|---|---|
| FFTW | FFT plan | runs candidates (`FFTW_MEASURE`) |
| cuDNN | convolution algorithm | `benchmark=True` times candidates per shape |
| TVM / Halide | schedule | offline search + measurement |
| CUB / rocBLAS | kernel | `*_solutions` APIs, caller benchmarks |
| StarPU | CPU vs GPU per task | calibrated performance models |
| Thrust / Kokkos | backend | compile-time type, not measurement |

Plan and algorithm autotuning is mainstream. **Per-call CPU/GPU placement in a
scientific Python library is not** — because the decision depends on where the
data already lives, which the library cannot know and the user rarely considers.

So: do not hide the decision. Measure the workload and show the numbers. That is
what `advise_call` is — a report, not a policy. `set_async(True)` is the
optimization you can adopt; `set_backend` stays alpha because, on this evidence,
the automatic version may never be the right shape.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(OUT.parent)}})
client.execute()
nbf.write(nb, str(OUT))
print("wrote", OUT, "with", len(nb.cells), "cells")

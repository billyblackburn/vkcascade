"""Generate and execute the "Where does my work belong?" chapter notebook."""
import pathlib
import os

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
# Where does my work belong?

Every GPU library gets asked the same question: *should this go on the GPU?*
Most answer with a rule of thumb, a global flag, or silence.

This chapter answers it by measuring. Not because measurement is fashionable,
but because on this hardware the answer turned out to be the opposite of what
the rules of thumb say — and we only found that by timing things.

The short version:

- Ops **wait** after every dispatch, and the wait costs more than the work.
- Queuing (async) removes the wait; that is the real speedup, not moving to the CPU.
- Moving an array between host and device costs **more than either path**
  until the array is large. So "switch per call" is not a decision worth making.
- What a library *can* usefully do is **measure your loop and show you the numbers.**
""")

code("""
import numpy as np
import vknumbers as vnp

info = vnp.device_info()
print(info["name"], "|", info["architecture"], "| unified memory:", info["uma"])
""")

md("""
## The cost of one dispatch

A small elementwise op takes far longer than the arithmetic needs. Split the
call into the two halves that matter — recording it, and waiting for it —
and the picture is immediate.
""")

code("""
import time

n = 65_536
x = vnp.array(np.random.rand(n).astype(np.float32))
y = vnp.array(np.random.rand(n).astype(np.float32))

vnp.set_async(False)
vnp.add(x, y); vnp.flush()

enqueue, wait = [], []
for _ in range(100):
    t0 = time.perf_counter(); vnp.add(x, y); t1 = time.perf_counter()
    vnp.flush(); t2 = time.perf_counter()
    enqueue.append(t1 - t0); wait.append(t2 - t1)

print(f"enqueue {np.median(enqueue)*1e6:6.1f} us   wait {np.median(wait)*1e6:6.1f} us")
""")

md("""
The wait is pure latency: the kernel finished long ago and the CPU is only now
being told. That is why *batching* helps and *a faster kernel* does not.

## Measure your own loop

`vnp.advise_call` times a callable both ways — waiting after each op, and queued:

```python
vnp.advise_call(lambda: [vnp.add(x, y) for _ in range(100)], label="add x100")
```
""")

code("""
a = np.random.rand(n).astype(np.float32)
b = np.random.rand(n).astype(np.float32)

vnp.advise_call(lambda: [vnp.add(x, y) for _ in range(100)],
                cpu=lambda: [a + b for _ in range(100)],
                label="add x100 @ 64k")
""")

md("""
Pass `cpu=` a callable doing the same work on the host and the report gains a
third line, plus a verdict — "device is ahead" or "keep it on the host". Without
it you get the comparison that matters for arrays already on the device.

## The transfer trap

Switching to the CPU is only a decision if the data can get there cheaply. On a
unified-memory machine you might expect that to be free. It is not.
""")

code("""
def median_us(fn, repeats=20):
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); samples.append(time.perf_counter() - t0)
    return float(np.median(samples)) * 1e6

for size in (4_096, 262_144, 4_194_304):
    g = vnp.array(np.random.rand(size).astype(np.float32))
    down = median_us(lambda: g.to_numpy(), repeats=5)
    round_trip = median_us(lambda: vnp.array(g.to_numpy()), repeats=5)
    print(f"n={size:>9,}  readback {down:7.1f} us  round trip {round_trip:8.1f} us")
""")

md("""
Two things to notice:

1. **The small sizes are dominated by the fixed cost** (~85 us), not bandwidth.
   The same fence wait as before.
2. **Large transfers run at single-digit GB/s.** On this APU, device-local
   memory is mapped *write-combined*: the CPU can write into it cheaply and
   read out of it terribly. A `memcpy` from the mapping was measured at
   0.1 GB/s against 7 GB/s for a staged copy — an "obvious" optimization that
   is 70x slower.

## What other libraries do

The idea has precedent, mostly outside Python:

| Library | What it selects | How |
|---|---|---|
| FFTW | FFT plan | runs candidates (`FFTW_MEASURE`) |
| cuDNN | convolution algorithm | `benchmark=True` times candidates per shape |
| TVM / Halide | schedule | offline search + measurement |
| CUB / rocBLAS | kernel | `*_solutions` APIs, caller benchmarks |
| StarPU | CPU vs GPU per task | calibrated performance models |
| Thrust / Kokkos | backend | compile-time type, not measurement |

So plan-and-algorithm autotuning is mainstream. **Per-call CPU/GPU placement in
a scientific Python library is not** — and the reason is visible here: the
decision depends on where the data already lives, which the library cannot know
and the user rarely thinks about.

## The conclusion this chapter argues for

Do not hide the decision. **Measure the workload and show the numbers.**

That is what `advise_call` is: a report, not a policy. The library keeps
`set_async(True)` as the optimization you can adopt, and an alpha-labelled
`set_backend` for the day the policy is trustworthy — which, given everything
above, may never be the right shape.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}

client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(OUT.parent)}})
client.execute()
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(OUT))
print("wrote", OUT, "with", len(nb.cells), "cells")

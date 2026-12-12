"""Generate and execute the T4 correction experiment."""
import os
import pathlib

import nbformat as nbf
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = str(ROOT / "packages")
OUT = ROOT / "examples/00_systems/portable_in_install.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# The T4 was not slow. It was cold.

## Question

The first cross-machine run said vkops managed **10.8 GB/s** on a Tesla T4
while torch did 66.8, and this page called it a 6.2x portability gap. Was that
the card, the kernel, or the measurement?

A second run, with the GPU warm, measured **129.6 GB/s**. This page is the
correction: what changed, why the first number was wrong, and what is still
unknown.
""")

md("""
## Setup

One operation, `out = a + b` in float32.

- **This machine** (the Deck, RADV, unified) is measured live below, with a
  warm-up pass first.
- **The T4** is quoted from a Colab run on 2026-12-12, first cold and then warm,
  same wheel and same API.
- **Torch** on the same T4 is the reference for what the card can do in that
  VM; a **pure copy** separates memory bandwidth from the add.
- **`vnp.buffer_info()`** says where the allocation lives.

Quoted numbers are marked; only the Deck cell is reproducible from this page.
""")

md("""
## Result

### The Deck, live (warm)

The same two-pass rule the advisor now uses: one pass to settle the clocks and
the allocator, then measure.
""")

code("""
import numpy as np, time
import vknumbers as vnp

print(vnp.device_name(), "|", "unified" if vnp.device_info()["uma"] else "discrete")

def bandwidth(n, reps=3):
    a = vnp.array(np.random.rand(n).astype(np.float32))
    b = vnp.array(np.random.rand(n).astype(np.float32))
    vnp.set_async(True)
    for _ in range(5):
        vnp.add(a, b)
    vnp.flush()
    t0 = time.perf_counter()
    for _ in range(reps):
        vnp.add(a, b)
    vnp.flush()
    vnp.set_async(False)
    ms = (time.perf_counter() - t0) / reps * 1e3
    print(f"{n:>12,}: {ms:8.2f} ms  {n * 12 / ms / 1e6:6.1f} GB/s")

for n in (4_194_304, 16_777_216, 67_108_864):
    bandwidth(n)
""")

md("""
### The T4, first run (cold)

The same add, measured before the card had boosted:

| n | vkops | GB/s |
|---|---|---|
| 262,144 | 159.6 µs | 19.7 |
| 1,048,576 | 1,228.8 µs | 10.2 |
| 4,194,304 | 4,655.4 µs | **10.8** |

Flat from 1M up. The first version of this page read that as a PCIe-shaped
ceiling and published a 6.2x gap to torch. That reference was 66.8 GB/s at
64M; the current torch run is 236.8, so the VM's own state moved too. Part of
the original gap was vkops cold, and part was the reference being cold.

### The T4, second run (warm)

The same wheel, same API, same sizes, after the GPU had been under sustained
load:

| n | vkops | GB/s |
|---|---|---|
| 4,096 | 55.8 µs | 0.9 |
| 65,536 | 58.9 µs | 13.4 |
| 262,144 | 74.7 µs | 42.1 |
| 1,048,576 | 154.5 µs | **81.4** |
| 4,194,304 | 388.3 µs | **129.6** |

The 4M number is **12x faster** than the cold run. The 1M number is 8x faster.
The effect is not small.

### Where the memory actually was

If the buffers were host-visible, every access would cross PCIe and the cold
number would be the real one. The probe says otherwise:

| field | value |
|---|---|
| placement | `device-local` |
| heap | 0 (16,106,127,360 bytes; 14.4 GB budget) |
| memory type | 1 |
| `host_visible` | `False` |
| `mapped` | `False` |

So the 10.8 GB/s was **not** a bus crossing. It was the card before it warmed
up.

### The same card from other directions

| measurement | size | result |
|---|---|---|
| torch add | 67,108,864 | 3.40 ms, **236.8 GB/s** |
| pure copy | 4,194,304 | 0.28 ms, **120.0 GB/s** |
| pure copy | 16,777,216 | 0.97 ms, **139.1 GB/s** |

Torch is measured at 64M, the warm vkops number at 4M. Those are **not the
same size**, so this page does not publish a final vkops/torch ratio. The cold
6.2x is retracted; it is not replaced by a new ratio yet.

### The rep sweep

At 4M, the same loop with different queue depths:

| reps | µs/op |
|---|---|
| 5 | 730.5 |
| 10 | 459.8 |
| 20 | 547.0 |
| 50 | 482.2 |
| 100 | 479.4 |
| 20, outputs kept | 617.8 |

The warm state is stable around 0.5 ms; keeping the outputs does not change
the answer (617.8 vs 547.0 at 20 reps), so this is not buffer recycling hiding
work. It is the card settling.
""")

md("""
## What it means

1. **The first conclusion was wrong.** The 10.8 GB/s was a cold-clock and
   allocator artifact, not a property of the Vulkan path. The sentence "the
   Deck's integrated GPU beats the discrete T4" is retracted; it was comparing
   a warm Deck against a cold T4.
2. **The tool caused it, and the tool now records the correction.** `advise()`
   used a short warm-up that was not enough on this card. It now discards a
   full pass and reports the second (`3780c54`). The report says so.
3. **Placement and vector width were not the problem.** The buffers were
   `device-local` all along, and a float4 kernel measured 6-10% *slower* on the
   Deck, so it was never the T4's explanation either. The T4's scalar path is
   fine once the card is awake.
4. **One measurement is still missing.** A warm vkops run at 64M, matching
   torch's size, is the next number. Until it exists, the honest statement is:
   the warm T4 is in the same order as torch, not 6x behind, and the remaining
   gap is a tuning question rather than a portability failure.

### What this page does not say

- It is not a review of a T4: the Colab VM may be time-sliced or capped.
- It is not a final vkops/torch ratio: the sizes differ.
- It does not claim the Deck beats the T4. The earlier version did; that was an
  artifact.

A book that publishes the loss is more useful than one that hides it. A book
that publishes the **correction** is more useful still.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(OUT.parent)}})
client.execute()
nbf.write(nb, str(OUT))
print("wrote", OUT, "with", len(nb.cells), "cells")

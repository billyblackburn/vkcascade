"""Generate and execute the cross-machine portability finding."""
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
# Portable to install, not yet portable in performance

## Question

The toolkit's claim is that it runs anywhere a conformant Vulkan driver exists.
That is a statement about *installation*. This experiment asks the harder
question: if it installs on a GPU it was not developed against, is it **fast**
there?

The test machine is a Colab instance with an NVIDIA T4 — discrete, with its own
memory and a PCIe link, the opposite of the Steam Deck's unified memory. The
reference is `torch` on the same instance, doing the same operation on the same
card.
""")

md("""
## Setup

One operation, `out = a + b` in float32, at sizes from 4M to 64M elements. The
same measurement runs in three places:

1. **This machine** (the Deck, RADV, unified) — measured live below.
2. **The T4 via vkops** — quoted from a Colab run, same API.
3. **The T4 via torch** — the reference for what that card can do in that VM.

Quoted numbers are marked as such; only the first is reproducible from this page.
""")

md("""
## Result

### The Deck, live

Bandwidth here, where the library was developed:
""")

code("""
import numpy as np, time
import vknumbers as vnp

print(vnp.device_name(), "|", "unified" if vnp.device_info()["uma"] else "discrete")

def bandwidth(n, reps=5):
    a = vnp.array(np.random.rand(n).astype(np.float32))
    b = vnp.array(np.random.rand(n).astype(np.float32))
    vnp.set_async(True)
    vnp.add(a, b); vnp.flush()
    t0 = time.perf_counter()
    for _ in range(reps):
        vnp.add(a, b)
    vnp.flush()
    ms = (time.perf_counter() - t0) / reps * 1e3
    vnp.set_async(False)
    print(f"{n:>12,}: {ms:8.2f} ms  {n * 12 / ms / 1e6:6.1f} GB/s")

for n in (4_194_304, 16_777_216, 67_108_864):
    bandwidth(n, 3)
""")

md("""
### The T4, quoted

Same operation, same library, same API, on an NVIDIA T4 in Colab
(2026-12-12):

| n | vkops | GB/s |
|---|---|---|
| 4,194,304 | 4.74 ms | 10.6 |
| 16,777,216 | 17.74 ms | 11.3 |
| 67,108,864 | 74.43 ms | 10.8 |

Flat at ~11 GB/s. Flat is the diagnosis: a fixed cost would vanish at these
sizes, and bandwidth would vary with them. A flat ceiling means every byte is
being paid for at the same rate, and that rate is **PCIe-shaped**.

### The reference on the same card

`torch` on the same Colab instance, same 64M-element add:

| | ms | GB/s |
|---|---|---|
| torch | 12.05 | **66.8** |
| vkops | 74.43 | 10.8 |

Both numbers are well under a T4's paper bandwidth, which tells you the Colab
VM's card is time-sliced or capped — so this is **not** a review of a T4. It is a
ratio on identical work: **vkops is 6.2x slower than a straightforward CUDA add
on the machine it is running on.**

### The obvious explanation, tested

If the buffers were allocated in host-visible VRAM, every access would cross the
bus, and ~11 GB/s is exactly what that costs. ggml has a switch for it:

```
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1
```

Same run, fresh process, variable set: **10.6 / 11.3 / 10.8 GB/s** — unchanged.
The hypothesis was wrong, or the flag does not reach the allocator vkops uses.
Either way, the explanation is still unknown.
""")

md("""
## What it means

Three things, in order of confidence:

1. **Install portability is real.** The published wheel installed on a machine
   that is not the Deck, found the GPU, and ran every experiment's API. That
   claim survives contact.
2. **Performance portability is not.** A 6x gap on identical work says the code
   path is tuned for one driver and one memory model — RADV on unified memory.
   Vulkan gives you a driver, not a tuned kernel; this page is what that sentence
   costs.
3. **The method is what travelled.** Same `advise_call`, same tables, same
   conclusions about fixed cost and transfers; only the constants changed,
   exactly as the advisor is designed to assume. That is the part worth keeping.

### What would fix it

Not a mystery, just work. A float4 elementwise kernel was built and measured on
the Deck: it was 6-10% slower from 1M to 16M elements, because the scalar path
already reaches 66-70 GB/s there. Vector width is not the Deck's limit, so the
first explanation failed.

The next question is placement: which memory heap does a buffer land in on a
discrete card? `vnp.buffer_info()` now answers that from Python -- memory type,
heap, and the device-local / host-visible flags. The T4 run will say whether
this was ever a shader problem.

Both the failed fix and the open question are parked deliberately. A book that
publishes the loss, and the fix that did not work, is more useful than one that
quietly omits the machine it could not make fast.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(OUT.parent)}})
client.execute()
nbf.write(nb, str(OUT))
print("wrote", OUT, "with", len(nb.cells), "cells")

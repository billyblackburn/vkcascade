"""Restructure Experiment 2 (kernel lifecycle) into the four-part form."""
import os
import pathlib
import re

import nbformat as nbf
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = str(ROOT / "packages")
PATH = ROOT / "examples/00_systems/kernel_lifecycle.ipynb"

nb = nbf.read(str(PATH), as_version=4)

question = """# E2 · What happens when you call a kernel

## Question

`@vnp.kernel` looks like a decorator and a function call. What actually happens
between writing that function and the GPU running it — and **where does the time
go when you call it a thousand times?**

The naive answer is "the kernel runs", and that answer is wrong often enough to
be worth testing. This experiment follows one kernel down through Python,
SPIR-V, C and Vulkan, and ends by counting submissions to see who waits.

By the end you will have seen the same function in four forms:

| Layer | What it is | Who owns it |
| --- | --- | --- |
| Python | a `VulkanKernel` object holding source, AST, GLSL and SPIR-V | `vknumbers.kernel` |
| SPIR-V | the portable compute module the driver consumes | Khronos |
| C | a `DynPipeline` cached by a hash of the module | `libvknumbers` |
| Vulkan | a `VkPipeline` plus descriptor bindings | your GPU driver |

Everything below runs on the GPU you already have; nothing needs CUDA.
"""

setup = """## Setup

One kernel (`saxpy`: `o = a*x + b`), one array size, and the counters the
library exposes so the queue is observable rather than assumed. The device is
whatever `vnp.device_name()` reports when this page is built.
"""

nb.cells[0] = nbf.v4.new_markdown_cell(question)
nb.cells.insert(1, nbf.v4.new_markdown_cell(setup))
nb.cells.insert(2, nbf.v4.new_markdown_cell("## Result"))

for cell in nb.cells:
    if cell.cell_type == "markdown":
        cell.source = re.sub(r"^## (\d+\.)", r"### \1", cell.source, flags=re.M)
        cell.source = cell.source.replace("## Where it all sits", "### Where it all sits")

closing = """## What it means

The four layers are not an abstraction ladder, they are **four places the work
can be cached or wasted**, and the counters at the end are the point of the
experiment:

- **Decoration time** compiles once and caches SPIR-V, so a kernel defined at
  import costs nothing per call.
- **Call time** resolves bindings and packs bytes; the C side caches pipelines
  by a hash of the module, so repeat calls skip pipeline creation.
- **Queue time** is where the surprise lives. A loop of dispatches is *one*
  submit on this build, and a readback inside the loop is what turns it into
  thirty-two. If you assumed batching was doing something, the counters say
  whether it is.
- **Export time** costs nothing at all: the kernel is 1.8 KB of SPIR-V, and any
  Vulkan host can load it.

The actionable conclusion: **measure submissions, not intentions.** If a loop
feels slow, the question is not "is the kernel fast" but "how many times did we
wait", and `spv_runtime_info()` answers it directly.
"""

nb.cells.append(nbf.v4.new_markdown_cell(closing))

client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(PATH.parent)}})
client.execute()
nbf.write(nb, str(PATH))
print("restructured", PATH, "with", len(nb.cells), "cells")

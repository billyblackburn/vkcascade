"""Restructure the zero-copy page as Experiment 7."""
import os
import pathlib

import nbformat as nbf
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = str(ROOT / "packages")
PATH = ROOT / "examples/00_systems/zero_copy_pipeline.ipynb"

nb = nbf.read(str(PATH), as_version=4)

opening = """# E7 · Does one buffer really stay one buffer?

## Question

The claim is that the packages share GPU memory instead of passing copies
around. Taken at face value that is a marketing sentence; tested, it is either
true or false.

The pipeline is **Parquet → `vkdataframes` → `vksparse` → `vkgraph` → your
kernel**. If the claim holds, the same bytes are visible at every stage and the
conversions transfer **zero** bytes to or from the host — and that number comes
from the engine's own counter, not from a figure typed into the page.
"""

setup = """## Setup

A tiny edge list written to Parquet, then ingested and converted through three
packages. The instrument is `vknumbers._backend._mem_tracker`: it counts every
upload and download the library performs, so the measurement is the library
testifying against itself.

Each conversion prints the `VkBuffer` pointer it received, so "same memory" is
checked by address rather than asserted.
"""

nb.cells[0] = nbf.v4.new_markdown_cell(opening)
nb.cells.insert(1, nbf.v4.new_markdown_cell(setup))
nb.cells.insert(2, nbf.v4.new_markdown_cell("## Result"))

for cell in nb.cells:
    if cell.cell_type == "markdown":
        for n in range(1, 9):
            cell.source = cell.source.replace(f"## {n}.", f"### {n}.")
        cell.source = cell.source.replace("## What this does and does not show", "## What it means")

closing = """### What would falsify it

The claim dies if any conversion step shows a non-zero `upload_mb` or
`download_mb`, or if the pointers printed above differ. Both are checked in the
page, and the assertion at the end fails loudly rather than printing a caveat.

### What this does not show

Not every operation avoids copies. Reading the file uploads once by design;
algorithms allocate their own outputs; reducing `pr` downloads it. Those are
real transfers, and the point is where they happen — at the edges, where you can
count them, not between every layer.

That is also why the same buffer can be handed to `vktensors` or the scientific
packages: the interfaces exchange handles, and the host only sees data when
somebody asks for the numbers.
"""

nb.cells.append(nbf.v4.new_markdown_cell(closing))

client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(PATH.parent)}})
client.execute()
nbf.write(nb, str(PATH))
print("restructured", PATH)

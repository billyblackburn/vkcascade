"""Generate and execute Experiment 6: degenerate geometry."""
import os
import pathlib

import nbformat as nbf
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = str(ROOT / "packages")
OUT = ROOT / "examples/00_systems/degenerate_geometry.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# E6 · What breaks when the geometry is flat?

## Question

E5 ran boundary *sizes*. This experiment runs boundary *shapes*: points that all
sit on one latitude, a single point, a path whose vertices coincide, a canvas one
pixel wide, and a canvas with no pixels at all.

These are not hypothetical. A flat row of points has zero vertical extent, which
means any code that divides by `max - min` divides by zero. The question is not
whether that happens, but **whether the failure is a clear error or a driver
error nobody can read.**
""")

md("""
## Setup

The map and canvas primitives, fed deliberately degenerate inputs. Each case
prints what came back; the ones that raise are caught so the page shows the
message rather than stopping.
""")

code("""
import numpy as np
import vkdataframes as vpd
import vkmaps as gv
import vkgfx

def attempt(name, fn):
    try:
        result = fn()
        print(f"{name:<32} ok    {result}")
    except Exception as exc:
        print(f"{name:<32} {type(exc).__name__}: {exc}")

def frame(lon, lat):
    return vpd.DataFrame({"lon": np.array(lon, dtype=np.float32),
                          "lat": np.array(lat, dtype=np.float32)})
""")

md("""
## Result

### Shapes with no extent

Every case below has a zero in a denominator somewhere: zero height, zero
length, zero area.
""")

code("""
attempt("points on one latitude",
        lambda: gv.Points(frame([-1., 0., 1.], [0., 0., 0.]), ["lon", "lat"], crs="EPSG:4326")
                .opts(width=64, height=48).render().size)
attempt("points on one longitude",
        lambda: gv.Points(frame([0., 0., 0.], [-1., 0., 1.]), ["lon", "lat"], crs="EPSG:4326")
                .opts(width=64, height=48).render().size)
attempt("a single point",
        lambda: gv.Points(frame([0.], [0.]), ["lon", "lat"], crs="EPSG:4326")
                .opts(width=64, height=48).render().size)
attempt("a path whose vertices coincide",
        lambda: gv.Path(frame([0.], [0.]), ["lon", "lat"], crs="EPSG:4326")
                .opts(width=64, height=48).render().size)
attempt("a canvas one pixel wide",
        lambda: vkgfx.Canvas(1, 1).to_numpy().shape)
attempt("a canvas with no pixels",
        lambda: vkgfx.Canvas(0, 0).to_numpy().shape)
""")

md("""
### Data with no range

A heat map whose colour scale is `vmin == vmax` divides by a zero span the same
way. The canvas nudges the denominator; the interesting part is that the result
is defined rather than `inf`.
""")

code("""
canvas = vkgfx.Canvas(8, 8, bg=0)
canvas.heatmap(np.ones((2, 2), dtype=np.float32), 0, 0, 8, 8, ["#000000", "#ff0000"])
first = np.asarray(canvas.to_numpy())[0, 0].tolist()
print("constant-value heatmap, first pixel RGBA:", first)
print("(defined, and maps to the low end of the LUT -- a choice, not an accident)")
""")

md("""
## What it means

Two different kinds of failure are visible in that list, and only one of them is
acceptable:

1. **A handled degenerate shape returns a normal result.** A flat row of points
   renders, a single point renders, a one-pixel canvas works. The code that
   expands a zero-width range before dividing is doing its job.
2. **An unhandled degenerate shape should raise something a person can read.**
   A zero-sized canvas used to dispatch a zero-workgroup kernel and come back
   with `vkn_dispatch_spv failed (rc=-1)` — technically an error, practically
   useless. It now raises `ValueError: canvas size must be positive, got 0x0`,
   and the case is a test rather than a note.

That is the rule this experiment argues for: **a boundary that cannot be
satisfied is an API error, not a driver error.** The driver's message describes
a Vulkan call; the caller needs to know which argument was wrong.

Both fixes here came from writing this page, which is the general argument for
edge-case experiments: the cases are cheap to run, and the failures are real.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(OUT.parent)}})
client.execute()
nbf.write(nb, str(OUT))
print("wrote", OUT, "with", len(nb.cells), "cells")

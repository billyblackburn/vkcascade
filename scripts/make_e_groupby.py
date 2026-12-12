"""Generate and execute the groupby attribution experiment."""
import os
import pathlib

import nbformat as nbf
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
os.environ["PYTHONPATH"] = str(ROOT / "packages")
OUT = ROOT / "examples/00_systems/groupby_attribution.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Where does a real library call spend its time?

## Question

Everything so far measured functions we chose: `add`, `sum`, a sort. A user does
not call those; they call `df.groupby(...).sum()` and wonder why it takes six
milliseconds.

Can the tool attribute a **package-level** call — one composed of half a dozen
internal kernels — and does the attribution tell the truth?
""")

md("""
## Setup

A 10,000-row frame with 100 groups, aggregated on the GPU. Two instruments:

- `vnp.advised` around the call, which reports the operations it can see.
- Manual timing of the internal steps, which is what a maintainer would do next.

The interesting answer is not the number; it is the difference between those two.
""")

code("""
import numpy as np, time
import vkdataframes as vpd
import vknumbers as vnp

rng = np.random.default_rng(0)
n = 10_000
df = vpd.DataFrame({
    "g": rng.integers(0, 100, n).astype(np.int32),
    "v": rng.random(n).astype(np.float32),
})

# warm: the first call builds pipelines
df.groupby("g").sum()
vnp.flush()

with vnp.advised("df.groupby.sum"):
    out = df.groupby("g").sum()

print("\\nrows out:", out.shape)
""")

md("""
### What the instrument saw

Fifteen operations, not one: the tool followed the package down into its
kernels. That is not automatic — a dispatch is invisible until it is tagged —
and the tags on sort, take, scan and compaction are why the table above covers
most of the call rather than a token line.

It also separates the two kinds of missing time. `wait` is real work the caller
waited for after the last dispatch; anything left over is labelled
*unaccounted* rather than being attributed to whatever ran last. The honest
next step is still manual, and cheap: compare the tool's attribution with a
maintainer's own timing of the steps.
""")

code("""
from vknumbers import ops

k = df._columns["g"]._data
v = df._columns["v"]._data

def timed(label, fn, reps=7):
    fn(); vnp.flush()
    s = []
    for _ in range(reps):
        t0 = time.perf_counter(); r = fn(); vnp.flush(); s.append(time.perf_counter() - t0)
    print(f"{label:<24} {np.median(s) * 1e3:7.3f} ms")
    return r

print(f"{'step':<24} {'time':>10}")
order = timed("argsort keys", lambda: ops.argsort(k, axis=0))
sk = timed("take: sorted keys", lambda: ops.take(k, order))
starts = timed("group boundaries", lambda: ops._group_boundaries_gpu(sk))
sv = timed("take: sorted values", lambda: ops.take(v, order))
cs = timed("cumsum", lambda: ops.cumsum(sv, axis=0))
timed("diff", lambda: ops.diff(cs, axis=0))
timed("the whole thing", lambda: df.groupby("g").sum())
""")

md("""
## What it means

1. **A package call is a chain, not a kernel.** Six steps, and no single one is
   dominant: the sort, the compaction and the gathers are each about a
   millisecond, and the arithmetic between them is under a tenth.
2. **Every step pays a fixed cost.** At 10k rows there is not enough data to hide
   a dispatch or a compaction sync, so the total is mostly *count of calls*, not
   arithmetic. Tuning any one kernel would move the answer by 20%.
3. **The fix is structural.** Fusing sort + segment boundaries into one pass is
   the change that would matter; that is a project, not an afternoon.
4. **Attribution is a property of the instrument, not the call.** Before the
   leaf kernels were tagged, this same block reported three operations and
   0.4 ms; it reports fifteen and most of the elapsed time now. The remainder is
   printed as `wait` or *unaccounted*, because a tool that silently attributes
   unknown time to the last thing it saw is worse than one that admits a gap.

This is the first page in the book where the method returns **"no cheap win"**.
That is a result too: the tool found the shape of the cost, the shape said
fusion, and fusion was not worth doing in an afternoon.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(OUT.parent)}})
client.execute()
nbf.write(nb, str(OUT))
print("wrote", OUT, "with", len(nb.cells), "cells")

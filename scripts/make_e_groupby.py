"""Generate and execute the groupby diagnosis-and-fix experiment."""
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
internal kernels — and can the shape of that attribution tell you what to
change?
""")

md("""
## Setup

A 10,000-row frame with 100 groups. Two paths through the same aggregation:

- the **six-step** path: argsort, take keys, find boundaries, take values,
  cumsum, diff;
- the **fused** path: sort the keys and values together once, then reduce
  consecutive equal keys once.

`ops._GROUPBY_FAST` switches between them so both can be measured in one run.
A temporary history file lets `advised` compare the two blocks without touching
the machine's real history.
""")

code("""
import os, tempfile, time
import numpy as np
import vkdataframes as vpd
import vknumbers as vnp
from vknumbers import ops

os.environ["VKOPS_ADVISE_HISTORY"] = tempfile.mktemp(prefix="vkops-e7-", suffix=".json")

rng = np.random.default_rng(0)
n = 10_000
df = vpd.DataFrame({
    "g": rng.integers(0, 100, n).astype(np.int32),
    "v": rng.random(n).astype(np.float32),
})

# warm: the first call builds pipelines
df.groupby("g").sum(); vnp.flush()
print("rows in:", len(df), "| groups:", 100)
""")

md("""
## Result

### Before: six steps

The tool follows the package into its kernels, so the table names the steps
rather than reporting one opaque call.
""")

code("""
ops._GROUPBY_FAST = False
df.groupby("g").sum(); vnp.flush()
with vnp.advised("df.groupby.sum", history=True):
    before = df.groupby("g").sum()
""")

md("""
No single step dominates. The sort, the compaction and the gathers are each
about a millisecond; the arithmetic between them is under a tenth. That is the
shape of a **count-of-calls** problem, not a slow-kernel problem.

### After: one sort, one reduction

`sort_by_key` puts the values in key order during the sort, so the two gathers
disappear. `reduce_by_key` writes the segment sums directly, so the boundaries,
cumsum and diff disappear. The code is shorter, and so is the table.
""")

code("""
ops._GROUPBY_FAST = True
df.groupby("g").sum(); vnp.flush()
with vnp.advised("df.groupby.sum", history=True):
    after = df.groupby("g").sum()

before_np = before.to_dict()
after_np = after.to_dict()
assert np.allclose(before_np["v"], after_np["v"], rtol=1e-4, atol=1e-5)
print("same answer:", before.shape)
""")

md("""
The second block prints its own delta against the first: same label, same
device, so the tool compares them without being asked.

### Does it scale?

The fixed-cost argument says the fused path should win everywhere, and win
more as the rows grow.
""")

code("""
def median_ms(fn, reps=7):
    fn(); vnp.flush()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        vnp.flush()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples)) * 1e3

def frame(rows, groups):
    r = np.random.default_rng(1)
    return vpd.DataFrame({
        "g": r.integers(0, groups, rows).astype(np.int32),
        "v": r.random(rows).astype(np.float32),
    })

print(f"{'rows':>10}  {'groups':>8}  {'six-step ms':>12}  {'fused ms':>9}   gain")
for rows, groups in ((10_000, 100), (1_048_576, 10_000), (4_194_304, 100_000)):
    f = frame(rows, groups)
    f.groupby("g").sum(); vnp.flush()
    ops._GROUPBY_FAST = False
    slow = median_ms(lambda: f.groupby("g").sum(), reps=5 if rows > 1_000_000 else 7)
    ops._GROUPBY_FAST = True
    fast = median_ms(lambda: f.groupby("g").sum(), reps=5 if rows > 1_000_000 else 7)
    print(f"{rows:>10,}  {groups:>8,}  {slow:>11.3f}  {fast:>8.3f}   {slow / fast:>5.2f}x")
""")

md("""
The same decomposition applies to the other aggregations. `std` reuses the
sort and offsets and adds a squared reduction:
""")

code("""
print(f"{'rows':>10}  {'groups':>8}  {'six-step std':>13}  {'fused std':>10}   gain")
for rows, groups in ((10_000, 100), (1_048_576, 10_000)):
    f = frame(rows, groups)
    f.groupby("g").std(); vnp.flush()
    ops._GROUPBY_FAST = False
    slow = median_ms(lambda: f.groupby("g").std(), reps=5)
    ops._GROUPBY_FAST = True
    fast = median_ms(lambda: f.groupby("g").std(), reps=5)
    print(f"{rows:>10,}  {groups:>8,}  {slow:>12.3f}  {fast:>9.3f}   {slow / fast:>5.2f}x")
""")

md("""
### Is it still the same answer?

Fusing changes the reduction order, so check it against float64 rather than
trusting the old path. The cumsum path is the less accurate one: a prefix sum
adds every value in sequence, while `reduce_by_key` combines them in a tree.
""")

code("""
keys_np = df._columns["g"]._data.to_numpy()
vals_np = df._columns["v"]._data.to_numpy()
order = np.argsort(keys_np, kind="stable")
sk = keys_np[order]
starts = np.r_[0, np.flatnonzero(np.diff(sk)) + 1]
truth = np.add.reduceat(vals_np[order].astype(np.float64), starts).astype(np.float32)

errors = {}
for fast, label in ((False, "six-step"), (True, "fused")):
    ops._GROUPBY_FAST = fast
    _, res = ops.groupby_agg(df._columns["g"]._data, df._columns["v"]._data, op="sum")
    errors[label] = float(np.abs(res.to_numpy() - truth).max())

for label, err in errors.items():
    print(f"{label:<10} max abs error: {err:.2e}")
""")

md("""
## What it means

1. **The profile's shape was the change.** Six named steps, none dominant, is
   not a list of kernels to tune — it is a decomposition to remove. The tool
   made the decomposition visible, and the fix follows from it.
2. **The win is structural, and it scales.** About 2x at 10k rows, 4x at
   1M, and 4.8x at 4M for sum; `std` gains about 1.9x and 3.8x at the first
   two sizes. The larger the call, the more fixed costs the fusion removes.
3. **The tool can show its own before and after.** Two blocks with the same
   label produce the same table shape and an automatic delta, so the
   improvement is measured by the instrument that found it, not by a separate
   benchmark.
4. **Fusing improved accuracy.** The tree reduction's worst error is about
   100x smaller than the cumsum path's. The faster decomposition was also the
   better one numerically. `var`/`std` still use the one-pass
   `E[x^2] - E[x]^2` formula, so a huge mean with a tiny variance remains hard
   for both paths; that is a separate numerical fix.

The earlier version of this page said there was no cheap win, and that was
right: there was no win inside the six-step decomposition. Finding the win
meant changing the decomposition — which is exactly what the attribution was
for.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
client = NotebookClient(nb, timeout=600, kernel_name="python3",
                        resources={"metadata": {"path": str(OUT.parent)}})
client.execute()
nbf.write(nb, str(OUT))
print("wrote", OUT, "with", len(nb.cells), "cells")

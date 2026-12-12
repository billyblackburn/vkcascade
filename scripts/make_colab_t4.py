"""Build the Colab notebook (not executed here: no T4 in this environment)."""
import pathlib

import nbformat as nbf

OUT = pathlib.Path("examples/colab/advisor_t4.ipynb")
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_cell(text.strip(), cell_type="code") if False else nbf.v4.new_code_cell(text.strip()))


md("""
# The same three tables on a T4

This notebook runs the advisor on whatever GPU Colab gives you — normally a
Tesla T4, which is **discrete**: 16 GB of its own memory, and data crosses PCIe
to reach it. The book's numbers come from a Steam Deck, which is **unified**:
one pool of memory, no PCIe.

Same tool, opposite machine. The point of running it is to see which conclusions
survive and which were properties of the hardware.

What to look for:

- **The crossover moves.** A discrete card's fixed cost is higher (PCIe + a
  larger driver submit), so the size where it beats the host should be larger.
- **Transfers dominate the round trip.** On the Deck, a 4 KB round trip was
  ~100 µs of fence wait. On a T4 it should be PCIe latency and bandwidth.
- **`set_async` matters more.** Waiting after every dispatch is worse when the
  dispatch itself is more expensive.
""")

md("## Setup")

code("""
# Colab has no Vulkan loader by default.
!apt-get -qq update >/dev/null 2>&1
!apt-get -qq install -y libvulkan1 vulkan-tools glslang-tools >/dev/null 2>&1

!pip install -q --pre "vkops[all]"
""")

code("""
import numpy as np
import vknumbers as vnp

info = vnp.device_info()
print(info["name"], "|", info["architecture"], "| unified memory:", info["uma"])
print("driver:", info["driver_name"], info["driver_info"])
""")

md("""
## E1 · where does my work belong?

The same measurement as the book's first experiment: waiting, queued, host.
""")

code("""
vnp.advise(sizes=[4_096, 65_536, 262_144, 1_048_576, 4_194_304])
""")

md("""
## E4 · what does moving data cost?

On a discrete card this is the measurement that matters: every array that is not
resident has to cross the bus.
""")

code("""
import time

def median_us(fn, repeats=10):
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); samples.append(time.perf_counter() - t0)
    return float(np.median(samples)) * 1e6

print(f"{'n':>10}  {'readback':>10}  {'upload':>10}  {'round trip':>11}  {'GB/s (rt)':>10}")
for n in (4_096, 262_144, 1_048_576, 4_194_304):
    g = vnp.array(np.random.rand(n).astype(np.float32))
    host = g.to_numpy()
    down = median_us(lambda: g.to_numpy())
    up = median_us(lambda: vnp.array(host))
    both = median_us(lambda: vnp.array(g.to_numpy()))
    print(f"{n:>10,}  {down:>9.1f}u  {up:>9.1f}u  {both:>10.1f}u  {n * 8 / both / 1e3:>9.2f}")
""")

md("""
## The comparison worth keeping

Put this table next to the one on the cover. The UMA table says the host wins
below ~500k elements and the crossing costs ~100 µs; the T4 table should say
something different in both columns. If it does, the book's method worked — the
constants were local, and the method travelled.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["colab"] = {"provenance": []}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(OUT))
print("wrote", OUT)

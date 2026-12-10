"""Scroll cost: pixel shifting vs one cell row."""
import statistics
import time

import vknumbers as vnp

from gpuos import GPUOS, BLACK, LGRAY
from vkterm import VKTerm

os_ = GPUOS(w=1280, h=800, cell=16)
term = VKTerm(1280, 800, scale=2)


def bench(fn, reps=30):
    fn()
    vnp.flush()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        vnp.flush()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def old_scroll():
    os_.scroll(1)


def new_scroll():
    term.line(term.rows - 1, "a new line of text", fg=LGRAY, bg=BLACK)


old_ms = bench(old_scroll)
new_ms = bench(new_scroll)
print(f"pixel scroll (shift_up): {old_ms:7.3f} ms")
print(f"cell row write        : {new_ms:7.3f} ms")
print(f"speedup               : {old_ms / new_ms:6.1f}x")

comp = bench(lambda: term.composite(os_.fb), reps=10)
print(f"composite 1280x800    : {comp:7.3f} ms")


def old_screen():
    os_.clear(BLACK)
    for i in range(30):
        os_.text_at(f"line {i:02d} of a full redraw", 0, i + 2, LGRAY, BLACK)


def new_screen():
    rows = [(f"line {i:02d} of a full redraw", LGRAY, BLACK) for i in range(30)]
    term.set_rows(rows)
    term.composite(os_.fb)


old_full = bench(old_screen, reps=10)
new_full = bench(new_screen, reps=10)
print(f"full redraw, per-row  : {old_full:7.3f} ms")
print(f"full redraw, cells    : {new_full:7.3f} ms")
print(f"redraw speedup        : {old_full / new_full:6.1f}x")

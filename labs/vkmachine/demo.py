"""Run a straight-line program on a million lanes and check it."""
import time

import numpy as np

import vkmachine as vm
from vkmachine import Assembler, Machine, reference_run

OPS = {0: "HALT", 1: "LDI", 2: "ADD", 3: "SUB", 4: "MUL", 5: "FMA", 6: "LD", 7: "ST"}


def build():
    a = Assembler()
    a.ld(0, 0)            # r0 = x
    a.ldi(1, 2.5)
    a.mul(2, 0, 1)        # r2 = 2.5 * x
    a.ldi(3, 1.0)
    a.add(2, 2, 3)        # r2 = 2.5 * x + 1
    a.st(1, 2)            # mem[1] = r2
    a.ldi(4, 0.5)
    a.fma(5, 4, 0, 3)     # r5 = 0.5 * x + 1
    a.st(2, 5)
    a.ldi(6, 7.0)
    a.sub(7, 6, 0)        # r7 = 7 - x
    a.st(3, 7)
    a.halt()
    return a.assemble()


def listing(words, imms):
    print(f"{'pc':>2}  {'op':<4}  operands")
    for i in range(len(words) // vm.WORDS):
        op, a, b, c, d = words[i * vm.WORDS: i * vm.WORDS + vm.WORDS]
        name = OPS.get(int(op), "?")
        if name in ("ADD", "SUB", "MUL"):
            text = f"r{a}, r{b}, r{c}"
        elif name == "FMA":
            text = f"r{a}, r{b}, r{c}, r{d}"
        elif name == "LDI":
            text = f"r{a}, {imms[d]:g}"
        elif name == "LD":
            text = f"r{a}, mem[{d}]"
        elif name == "ST":
            text = f"mem[{a}], r{b}"
        else:
            text = ""
        print(f"{i:>2}  {name:<4}  {text}")


words, imms = build()
listing(words, imms)

LANES = 1 << 20
rng = np.random.default_rng(0)
x = rng.standard_normal(LANES).astype(np.float32)

m = Machine(words, imms, lanes=LANES, stride=4)
m.load(x)
m.run(steps=32)
t0 = time.perf_counter()

# fresh machine so the timing includes the whole program
m = Machine(words, imms, lanes=LANES, stride=4)
m.load(x)
t1 = time.perf_counter()
m.run(steps=32)
t2 = time.perf_counter()

ref_mem, _ = reference_run(words, imms, x)
err = float(np.abs(m.column(1) - ref_mem[:, 1]).max())

print()
print(f"lanes            {LANES:,}")
print(f"instructions     {len(words) // vm.WORDS}")
print(f"upload           {(t1 - t0) * 1e3:6.2f} ms")
print(f"execute          {(t2 - t1) * 1e3:6.2f} ms  (1 dispatch, 32 steps/lane)")
print(f"max |err|        {err:.2e}")
print(f"throughput       {LANES / (t2 - t1) / 1e6:6.1f} M lanes/s")

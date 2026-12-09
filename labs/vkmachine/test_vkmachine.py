"""Checks the GPU machine against a NumPy interpreter."""
import numpy as np

import vkmachine as vm
from vkmachine import Assembler, Machine, reference_run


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
    a.st(2, 5)            # mem[2] = r5
    a.ldi(6, 7.0)
    a.sub(7, 6, 0)        # r7 = 7 - x
    a.st(3, 7)            # mem[3] = r7
    a.halt()
    return a.assemble()


def check(lanes, steps):
    words, imms = build()
    x = np.random.default_rng(0).standard_normal(lanes).astype(np.float32)

    m = Machine(words, imms, lanes=lanes, stride=4)
    m.load(x)
    m.run(steps=steps)

    ref_mem, ref_regs = reference_run(words, imms, x)
    got = m.column(1)
    np.testing.assert_allclose(got, ref_mem[:, 1], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m.column(2), ref_mem[:, 2], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m.column(3), ref_mem[:, 3], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m.registers()[:, 7], ref_regs[:, 7], rtol=1e-5, atol=1e-5)
    print(f"lanes={lanes:<7} steps={steps:<3} max|err|="
          f"{np.abs(got - ref_mem[:, 1]).max():.2e}  OK")


print(f"program: {len(build()[0]) // vm.WORDS} instructions, "
      f"{len(build()[0])} int32 words")
for lanes in (1, 63, 64, 1000):
    for steps in (1, 7, 64):
        check(lanes, steps)
check(1 << 20, 32)

# a dispatch count is part of the lesson
words, imms = build()
m = Machine(words, imms, lanes=4096, stride=4)
m.load(np.ones(4096, dtype=np.float32))
m.run(steps=1)
print("steps=1 dispatch count:", len(words) // vm.WORDS)

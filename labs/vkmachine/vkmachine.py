"""vkmachine: a tiny SPMD bytecode machine whose state lives in VRAM.

The program is an int32 buffer, the immediates a float32 buffer, and every
lane keeps its own eight registers, program counter and halt flag in device
memory. One dispatch advances every lane by `steps` instructions.

This is a teaching machine, not a Python implementation: the instruction set
is straight-line, typed and branch-free on purpose. Divergence is the next
chapter, not this one.
"""

from __future__ import annotations

import numpy as np

import vknumbers as vnp
from vknumbers import global_id_x

# opcodes
HALT = 0
LDI = 1
ADD = 2
SUB = 3
MUL = 4
FMA = 5
LD = 6
ST = 7

WORDS = 5          # op, a, b, c, d
NREGS = 8


@vnp.kernel(local_size=(64, 1, 1))
def step(prog: "int32_buf", imms: "float32_buf", regs: "float32_buf",
         mem: "float32_buf", pcbuf: "int32_buf", done: "int32_buf",
         lanes: int, stride: int, steps: int):
    lane = global_id_x()
    if lane < lanes:
        base = lane * 8
        p = pcbuf[lane]
        n = 0
        while n < steps:
            if done[lane] == 0:
                op = prog[p * 5]
                a = prog[p * 5 + 1]
                b = prog[p * 5 + 2]
                c = prog[p * 5 + 3]
                d = prog[p * 5 + 4]
                if op == 0:
                    done[lane] = 1
                elif op == 1:
                    regs[base + a] = imms[d]
                elif op == 2:
                    regs[base + a] = regs[base + b] + regs[base + c]
                elif op == 3:
                    regs[base + a] = regs[base + b] - regs[base + c]
                elif op == 4:
                    regs[base + a] = regs[base + b] * regs[base + c]
                elif op == 5:
                    regs[base + a] = regs[base + b] * regs[base + c] + regs[base + d]
                elif op == 6:
                    regs[base + a] = mem[lane * stride + d]
                elif op == 7:
                    mem[lane * stride + a] = regs[base + b]
                p = p + 1
            n = n + 1
        pcbuf[lane] = p


class Assembler:
    """Emit fixed-width instructions plus a pool of float immediates."""

    def __init__(self):
        self.words: list[int] = []
        self.imms: list[float] = []
        self.labels: dict[str, int] = {}

    def _imm(self, value: float) -> int:
        self.imms.append(float(value))
        return len(self.imms) - 1

    def _emit(self, op: int, a: int = 0, b: int = 0, c: int = 0, d: int = 0):
        self.words.extend((op, a, b, c, d))

    def ldi(self, rd: int, value: float):
        self._emit(LDI, rd, 0, 0, self._imm(value))

    def add(self, rd: int, ra: int, rb: int):
        self._emit(ADD, rd, ra, rb)

    def sub(self, rd: int, ra: int, rb: int):
        self._emit(SUB, rd, ra, rb)

    def mul(self, rd: int, ra: int, rb: int):
        self._emit(MUL, rd, ra, rb)

    def fma(self, rd: int, ra: int, rb: int, rc: int):
        self._emit(FMA, rd, ra, rb, rc)

    def ld(self, rd: int, addr: int):
        self._emit(LD, rd, 0, 0, addr)

    def st(self, addr: int, rs: int):
        self._emit(ST, addr, rs)

    def halt(self):
        self._emit(HALT)

    def assemble(self):
        return (np.array(self.words, dtype=np.int32),
                np.array(self.imms, dtype=np.float32))


class Machine:
    """A pool of lanes running one straight-line program."""

    def __init__(self, words: np.ndarray, imms: np.ndarray,
                 lanes: int = 1 << 20, stride: int = 4):
        self.lanes, self.stride = lanes, stride
        self.prog = vnp.array(words.astype(np.int32))
        self.imms = vnp.array(imms.astype(np.float32))
        self.regs = vnp.zeros((lanes * NREGS,), dtype="float32")
        self.mem = vnp.zeros((lanes * stride,), dtype="float32")
        self.pc = vnp.zeros((lanes,), dtype="int32")
        self.done = vnp.zeros((lanes,), dtype="int32")
        self.n_instr = len(words) // WORDS

    def load(self, values, addr: int = 0):
        """Upload one column of per-lane memory."""
        arr = np.asarray(values, dtype=np.float32)[: self.lanes]
        m = self.mem.to_numpy().reshape(self.lanes, self.stride)
        m[:, addr] = arr
        self.mem = vnp.array(m.reshape(-1))

    def column(self, addr: int = 0):
        return self.mem.to_numpy().reshape(self.lanes, self.stride)[:, addr]

    def run(self, max_dispatches: int = 64, steps: int = 32):
        grid = (self.lanes + 63) // 64
        for _ in range(max_dispatches):
            step[grid](self.prog, self.imms, self.regs, self.mem,
                       self.pc, self.done, self.lanes, self.stride, steps)
            vnp.flush()
            if self.done.to_numpy().all():
                return
        raise RuntimeError("program did not halt; raise max_dispatches")

    def registers(self):
        return self.regs.to_numpy().reshape(self.lanes, NREGS)


def reference_run(words, imms, x, stride=4):
    """Straight-line NumPy interpreter, for checking the kernel."""
    lanes = len(x)
    regs = np.zeros((lanes, NREGS), dtype=np.float32)
    mem = np.zeros((lanes, stride), dtype=np.float32)
    mem[:, 0] = x
    pc = 0
    while True:
        op, a, b, c, d = words[pc * WORDS: pc * WORDS + WORDS]
        if op == HALT:
            break
        elif op == LDI:
            regs[:, a] = imms[d]
        elif op == ADD:
            regs[:, a] = regs[:, b] + regs[:, c]
        elif op == SUB:
            regs[:, a] = regs[:, b] - regs[:, c]
        elif op == MUL:
            regs[:, a] = regs[:, b] * regs[:, c]
        elif op == FMA:
            regs[:, a] = regs[:, b] * regs[:, c] + regs[:, d]
        elif op == LD:
            regs[:, a] = mem[:, d]
        elif op == ST:
            mem[:, a] = regs[:, b]
        pc += 1
    return mem, regs

"""Path B: a per-pixel stack VM that runs entirely inside a compute shader.

No SPIR-V is compiled per program. Each pixel thread owns a four-deep float
stack and interprets the same bytecode, so the 'shader' is data in VRAM.
"""
from __future__ import annotations

import numpy as np

import vknumbers as vnp
from vknumbers import global_id_x

HALT, PUSHI, PUSHX, PUSHY, PUSHT, ADD, SUB, MUL, SIN, FRC, DUP, OUT = range(12)


@vnp.kernel(local_size=(64, 1, 1))
def vm_run(fb: "uint32_buf", prog: "int32_buf", imms: "float32_buf",
           w: int, h: int, t: float, n: int):
    i = global_id_x()
    if i < n:
        x = float(i % w) / float(w)
        y = float(i // w) / float(h)
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        sp = 0
        pc = 0
        run = 1
        steps = 0
        while run == 1 and steps < 128:
            op = prog[pc * 4]
            a = prog[pc * 4 + 1]
            if op == 0:
                run = 0
            elif op == 1:
                v = imms[a]
                if sp == 0:
                    s0 = v
                elif sp == 1:
                    s1 = v
                elif sp == 2:
                    s2 = v
                else:
                    s3 = v
                sp = sp + 1
            elif op == 2:
                if sp == 0:
                    s0 = x
                elif sp == 1:
                    s1 = x
                elif sp == 2:
                    s2 = x
                else:
                    s3 = x
                sp = sp + 1
            elif op == 3:
                if sp == 0:
                    s0 = y
                elif sp == 1:
                    s1 = y
                elif sp == 2:
                    s2 = y
                else:
                    s3 = y
                sp = sp + 1
            elif op == 4:
                if sp == 0:
                    s0 = t
                elif sp == 1:
                    s1 = t
                elif sp == 2:
                    s2 = t
                else:
                    s3 = t
                sp = sp + 1
            elif op == 5:
                sp = sp - 1
                if sp == 0:
                    s0 = s0 + s1
                elif sp == 1:
                    s1 = s1 + s2
                elif sp == 2:
                    s2 = s2 + s3
            elif op == 6:
                sp = sp - 1
                if sp == 0:
                    s0 = s0 - s1
                elif sp == 1:
                    s1 = s1 - s2
                elif sp == 2:
                    s2 = s2 - s3
            elif op == 7:
                sp = sp - 1
                if sp == 0:
                    s0 = s0 * s1
                elif sp == 1:
                    s1 = s1 * s2
                elif sp == 2:
                    s2 = s2 * s3
            elif op == 8:
                if sp == 1:
                    s0 = sin(s0)
                elif sp == 2:
                    s1 = sin(s1)
                elif sp == 3:
                    s2 = sin(s2)
                elif sp == 4:
                    s3 = sin(s3)
            elif op == 9:
                if sp == 1:
                    s0 = s0 - floor(s0)
                elif sp == 2:
                    s1 = s1 - floor(s1)
                elif sp == 3:
                    s2 = s2 - floor(s2)
                elif sp == 4:
                    s3 = s3 - floor(s3)
            elif op == 10:
                v = s0
                if sp == 1:
                    v = s0
                elif sp == 2:
                    v = s1
                elif sp == 3:
                    v = s2
                elif sp == 4:
                    v = s3
                if sp == 0:
                    s0 = v
                elif sp == 1:
                    s1 = v
                elif sp == 2:
                    s2 = v
                else:
                    s3 = v
                sp = sp + 1
            elif op == 11:
                v = s0
                if sp == 1:
                    v = s0
                elif sp == 2:
                    v = s1
                elif sp == 3:
                    v = s2
                elif sp == 4:
                    v = s3
                rr = 0.5 + 0.5 * cos(6.28318 * (v + 0.0))
                gg = 0.5 + 0.5 * cos(6.28318 * (v + 0.33))
                bb = 0.5 + 0.5 * cos(6.28318 * (v + 0.67))
                fb[i] = ((uint32(255) << 24) | (uint32(int(bb * 255.0)) << 16) |
                         (uint32(int(gg * 255.0)) << 8) | uint32(int(rr * 255.0)))
                run = 0
            pc = pc + 1
            steps = steps + 1


def assemble(program, imms):
    words = []
    for op, a in program:
        words += [op, a, 0, 0]
    return np.array(words, dtype=np.int32), np.array(imms, dtype=np.float32)


def plasma_program():
    imms = [3.0, 4.0, 1.3, 1.5, 0.7, 0.35]
    prog = [
        (PUSHX, 0), (PUSHI, 0), (MUL, 0), (PUSHT, 0), (ADD, 0), (SIN, 0),
        (PUSHY, 0), (PUSHI, 1), (MUL, 0), (PUSHT, 0), (PUSHI, 2), (MUL, 0),
        (SUB, 0), (SIN, 0),
        (MUL, 0),
        (PUSHX, 0), (PUSHY, 0), (ADD, 0), (PUSHI, 3), (MUL, 0),
        (PUSHT, 0), (PUSHI, 4), (MUL, 0), (ADD, 0), (SIN, 0),
        (PUSHI, 5), (MUL, 0), (ADD, 0),
        (OUT, 0),
    ]
    return assemble(prog, imms)


class ShaderVM:
    def __init__(self, program=None, imms=None):
        if program is None:
            words, consts = plasma_program()
        else:
            words, consts = assemble(program, imms)
        self.words, self.consts = words, consts
        self.prog = vnp.array(words)
        self.imms = vnp.array(consts)

    def run(self, fb, w: int, h: int, t: float):
        vm_run[(w * h + 63) // 64](fb, self.prog, self.imms, w, h, float(t), w * h)

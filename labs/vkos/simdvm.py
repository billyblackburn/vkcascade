"""Path B: a per-pixel stack VM that runs entirely inside a compute shader.

No SPIR-V is compiled per program. Each pixel thread owns a four-deep float
stack and interprets the same bytecode, so the 'shader' is data in VRAM.
"""
from __future__ import annotations

import numpy as np

import vknumbers as vnp
from vknumbers import global_id_x

HALT, PUSHI, PUSHX, PUSHY, PUSHT, ADD, SUB, MUL, SIN, FRC, DUP, OUT = range(12)
DIV, COS, ABS, SQRT, PUSHPI = range(12, 17)

NAMES = {
    "HALT": HALT, "PUSHI": PUSHI, "PUSHX": PUSHX, "PUSHY": PUSHY, "PUSHT": PUSHT,
    "ADD": ADD, "SUB": SUB, "MUL": MUL, "SIN": SIN, "FRC": FRC, "DUP": DUP,
    "OUT": OUT, "DIV": DIV, "COS": COS, "ABS": ABS, "SQRT": SQRT, "PUSHPI": PUSHPI,
}


@vnp.kernel(local_size=(64, 1, 1))
def vm_run(fb: "uint32_buf", prog: "int32_buf", imms: "float32_buf",
           w: int, h: int, tt: float, n: int):
    i = global_id_x()
    if i < n:
        x = float(i % w) / float(w)
        y = float(i // w) / float(h)
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        sp = 0
        ip = 0
        run = 1
        steps = 0
        while run == 1 and steps < 128:
            op = prog[ip * 4]
            a = prog[ip * 4 + 1]
            if op == 0:
                run = 0
            elif op == 1:
                v1 = imms[a]
                if sp == 0:
                    s0 = v1
                elif sp == 1:
                    s1 = v1
                elif sp == 2:
                    s2 = v1
                else:
                    s3 = v1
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
                    s0 = tt
                elif sp == 1:
                    s1 = tt
                elif sp == 2:
                    s2 = tt
                else:
                    s3 = tt
                sp = sp + 1
            elif op == 5:
                sp = sp - 1
                if sp == 1:
                    s0 = s0 + s1
                elif sp == 2:
                    s1 = s1 + s2
                elif sp == 3:
                    s2 = s2 + s3
            elif op == 6:
                sp = sp - 1
                if sp == 1:
                    s0 = s0 - s1
                elif sp == 2:
                    s1 = s1 - s2
                elif sp == 3:
                    s2 = s2 - s3
            elif op == 7:
                sp = sp - 1
                if sp == 1:
                    s0 = s0 * s1
                elif sp == 2:
                    s1 = s1 * s2
                elif sp == 3:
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
                vd = s0
                if sp == 1:
                    vd = s0
                elif sp == 2:
                    vd = s1
                elif sp == 3:
                    vd = s2
                elif sp == 4:
                    vd = s3
                if sp == 0:
                    s0 = vd
                elif sp == 1:
                    s1 = vd
                elif sp == 2:
                    s2 = vd
                else:
                    s3 = vd
                sp = sp + 1
            elif op == 12:
                sp = sp - 1
                if sp == 1:
                    s0 = s0 / s1
                elif sp == 2:
                    s1 = s1 / s2
                elif sp == 3:
                    s2 = s2 / s3
            elif op == 13:
                if sp == 1:
                    s0 = cos(s0)
                elif sp == 2:
                    s1 = cos(s1)
                elif sp == 3:
                    s2 = cos(s2)
                elif sp == 4:
                    s3 = cos(s3)
            elif op == 14:
                if sp == 1:
                    s0 = abs(s0)
                elif sp == 2:
                    s1 = abs(s1)
                elif sp == 3:
                    s2 = abs(s2)
                elif sp == 4:
                    s3 = abs(s3)
            elif op == 15:
                if sp == 1:
                    s0 = sqrt(s0)
                elif sp == 2:
                    s1 = sqrt(s1)
                elif sp == 3:
                    s2 = sqrt(s2)
                elif sp == 4:
                    s3 = sqrt(s3)
            elif op == 16:
                if sp == 0:
                    s0 = 3.14159265
                elif sp == 1:
                    s1 = 3.14159265
                elif sp == 2:
                    s2 = 3.14159265
                else:
                    s3 = 3.14159265
                sp = sp + 1
            elif op == 11:
                vo = s0
                if sp == 1:
                    vo = s0
                elif sp == 2:
                    vo = s1
                elif sp == 3:
                    vo = s2
                elif sp == 4:
                    vo = s3
                rr = 0.5 + 0.5 * cos(6.28318 * (vo + 0.0))
                gg = 0.5 + 0.5 * cos(6.28318 * (vo + 0.33))
                bb = 0.5 + 0.5 * cos(6.28318 * (vo + 0.67))
                fb[i] = ((uint32(255) << 24) | (uint32(int(bb * 255.0)) << 16) |
                         (uint32(int(gg * 255.0)) << 8) | uint32(int(rr * 255.0)))
                run = 0
            ip = ip + 1
            steps = steps + 1


def assemble(program, imms):
    words = []
    for op, a in program:
        words += [op, a, 0, 0]
    return np.array(words, dtype=np.int32), np.array(imms, dtype=np.float32)


def assemble_text(text):
    prog = []
    imms = []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        parts = line.split()
        op = NAMES[parts[0].upper()]
        a = 0
        if op == PUSHI:
            imms.append(float(parts[1]))
            a = len(imms) - 1
        prog.append((op, a))
    return assemble(prog, imms)


def plasma_text():
    return """# plasma
PUSHX
PUSHI 18.0
MUL
PUSHT
ADD
SIN
PUSHY
PUSHI 14.0
MUL
PUSHT
SUB
SIN
ADD
PUSHI 0.5
MUL
OUT
"""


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

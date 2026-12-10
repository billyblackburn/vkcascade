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
JMP, JZ, JNZ, LOAD, STORE = range(17, 22)
CALL, RET, TLOAD, LT, GT, EQ, TOUT = range(22, 29)
MIN, MAX, CLAMP, MIX = range(29, 33)
LOADD, STORED = range(33, 35)

NAMES = {
    "HALT": HALT, "PUSHI": PUSHI, "PUSHX": PUSHX, "PUSHY": PUSHY, "PUSHT": PUSHT,
    "ADD": ADD, "SUB": SUB, "MUL": MUL, "SIN": SIN, "FRC": FRC, "DUP": DUP,
    "OUT": OUT, "DIV": DIV, "COS": COS, "ABS": ABS, "SQRT": SQRT, "PUSHPI": PUSHPI,
    "JMP": JMP, "JZ": JZ, "JNZ": JNZ, "LOAD": LOAD, "STORE": STORE,
    "CALL": CALL, "RET": RET, "TLOAD": TLOAD, "LT": LT, "GT": GT, "EQ": EQ, "TOUT": TOUT, "MIN": MIN, "MAX": MAX, "CLAMP": CLAMP, "MIX": MIX, "LOADD": LOADD, "STORED": STORED,
}


@vnp.kernel(local_size=(64, 1, 1))
def vm_run(fb: "uint32_buf", prog: "int32_buf", imms: "float32_buf",
           scratch: "float32_buf", w: int, h: int, tt: float, n: int, budget: int):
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
        while run == 1 and steps < budget:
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
            elif op == 17:
                ip = a - 1
            elif op == 18:
                sp = sp - 1
                vj = s0
                if sp == 1:
                    vj = s1
                elif sp == 2:
                    vj = s2
                elif sp == 3:
                    vj = s3
                if vj == 0.0:
                    ip = a - 1
            elif op == 19:
                sp = sp - 1
                vn = s0
                if sp == 1:
                    vn = s1
                elif sp == 2:
                    vn = s2
                elif sp == 3:
                    vn = s3
                if vn != 0.0:
                    ip = a - 1
            elif op == 20:
                vl = scratch[i * 8 + a]
                if sp == 0:
                    s0 = vl
                elif sp == 1:
                    s1 = vl
                elif sp == 2:
                    s2 = vl
                else:
                    s3 = vl
                sp = sp + 1
            elif op == 21:
                sp = sp - 1
                vs = s0
                if sp == 1:
                    vs = s1
                elif sp == 2:
                    vs = s2
                elif sp == 3:
                    vs = s3
                scratch[i * 8 + a] = vs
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
    labels = {}
    body = []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        if line.endswith(":"):
            labels[line[:-1]] = len(body)
            continue
        body.append(line.split())

    prog = []
    imms = []
    stack = []
    for parts in body:
        name = parts[0].upper()
        if name == "IF":
            stack.append({"if": len(prog), "else": None})
            prog.append([JZ, 0])
        elif name == "ELSE":
            entry = stack[-1]
            entry["else"] = len(prog)
            prog.append([JMP, 0])
            prog[entry["if"]][1] = len(prog)
        elif name == "END":
            entry = stack.pop()
            if entry["else"] is None:
                prog[entry["if"]][1] = len(prog)
            else:
                prog[entry["else"]][1] = len(prog)
        else:
            op = NAMES[name]
            a = 0
            if op == PUSHI:
                imms.append(float(parts[1]))
                a = len(imms) - 1
            elif op in (JMP, JZ, JNZ, CALL):
                a = labels[parts[1]]
            elif op in (LOAD, STORE):
                a = int(parts[1])
            prog.append([op, a])
    return assemble([tuple(x) for x in prog], imms)


def ref_run(words, consts, px, py, tt, budget=512, tensor=None):
    s = [0.0, 0.0, 0.0, 0.0]
    sp = 0
    ip = 0
    steps = 0
    mem = [0.0] * 16
    rs = []
    out = 0.0
    while steps < budget:
        op, a, _b, _c = words[ip * 4: ip * 4 + 4]
        ip += 1
        steps += 1
        if op == 0:
            break
        elif op == 1:
            s[sp] = float(consts[a]); sp += 1
        elif op == 2:
            s[sp] = px; sp += 1
        elif op == 3:
            s[sp] = py; sp += 1
        elif op == 4:
            s[sp] = tt; sp += 1
        elif op in (5, 6, 7, 12):
            sp -= 1
            rhs = s[sp]
            s[sp - 1] = (s[sp - 1] + rhs if op == 5 else
                         s[sp - 1] - rhs if op == 6 else
                         s[sp - 1] * rhs if op == 7 else s[sp - 1] / rhs)
        elif op == 8:
            s[sp - 1] = np.sin(s[sp - 1])
        elif op == 9:
            s[sp - 1] = s[sp - 1] - np.floor(s[sp - 1])
        elif op == 10:
            s[sp] = s[sp - 1]; sp += 1
        elif op == 11:
            out = s[sp - 1]
            break
        elif op == 13:
            s[sp - 1] = np.cos(s[sp - 1])
        elif op == 14:
            s[sp - 1] = abs(s[sp - 1])
        elif op == 15:
            s[sp - 1] = np.sqrt(max(0.0, s[sp - 1]))
        elif op == 16:
            s[sp] = 3.14159265; sp += 1
        elif op == 17:
            ip = a
        elif op == 18:
            sp -= 1
            if s[sp] == 0.0:
                ip = a
        elif op == 19:
            sp -= 1
            if s[sp] != 0.0:
                ip = a
        elif op == 20:
            s[sp] = mem[a]; sp += 1
        elif op == 21:
            sp -= 1
            mem[a] = s[sp]
        elif op == 22:
            if len(rs) >= 8:
                break
            rs.append(ip)
            ip = a
        elif op == 23:
            if rs:
                ip = rs.pop()
        elif op == 24:
            sp -= 1
            ti = int(s[sp])
            tv = 0.0
            if tensor is not None and 0 <= ti < len(tensor):
                tv = float(tensor[ti])
            s[sp] = tv
            sp += 1
        elif op == 25:
            sp -= 1
            s[sp - 1] = 1.0 if s[sp - 1] < s[sp] else 0.0
        elif op == 26:
            sp -= 1
            s[sp - 1] = 1.0 if s[sp - 1] > s[sp] else 0.0
        elif op == 27:
            sp -= 1
            s[sp - 1] = 1.0 if s[sp - 1] == s[sp] else 0.0
        elif op == 28:
            sp -= 1
            if tensor is not None and px < len(tensor):
                tensor[int(px)] = s[sp]
        elif op == 29:
            sp -= 1
            s[sp - 1] = min(s[sp - 1], s[sp])
        elif op == 30:
            sp -= 1
            s[sp - 1] = max(s[sp - 1], s[sp])
        elif op == 31:
            sp -= 2
            s[sp - 1] = max(s[sp], min(s[sp + 1], s[sp - 1]))
        elif op == 32:
            sp -= 2
            s[sp - 1] = s[sp - 1] * (1.0 - s[sp + 1]) + s[sp] * s[sp + 1]
        elif op == 33:
            sp -= 1
            li = int(s[sp])
            s[sp] = mem[li] if 0 <= li < 16 else 0.0
            sp += 1
        elif op == 34:
            sp -= 1
            sv = s[sp]
            sp -= 1
            si = int(s[sp])
            if 0 <= si < 16:
                mem[si] = sv
    return out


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
        self.scratch = None

    def run(self, fb, w: int, h: int, t: float, budget: int = 512):
        n = w * h
        if self.scratch is None or self.scratch.size != n * 8:
            self.scratch = vnp.zeros((n * 8,), dtype="float32")
        vm_run[(n + 63) // 64](fb, self.prog, self.imms, self.scratch,
                               w, h, float(t), n, int(budget))

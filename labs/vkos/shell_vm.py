"""vkOS, but the shell is a bytecode VM running inside a Vulkan kernel.

The program counter, eight registers, cursor, colours, halt flag and the
framebuffer all live in device buffers. One dispatch executes the whole boot
script, branches included. The host uploads the program and reads the frame.
"""
from pathlib import Path

import numpy as np

import vknumbers as vnp
from vknumbers import global_id_x

import gpuos
from gpuos import GPUOS, PALETTE

W, H, CELL = 1280, 800, 16

HALT, CLEAR, AT, COLOR, TEXT, RECT, NL, JMP, SET, DEC, JNZ = range(11)


@vnp.kernel(local_size=(1, 1, 1))
def vm_run(fb: "uint32_buf", glyphs: "uint32_buf", prog: "int32_buf",
           vm: "int32_buf", stride: int, height: int, cell: int, budget: int):
    s = 0
    while s < budget:
        if vm[1] == 0:
            ip = vm[0]
            op = prog[ip]
            if op == 0:                       # HALT
                vm[1] = 1
            elif op == 1:                     # CLEAR color
                fillc = prog[ip + 1]
                i = 0
                while i < stride * height:
                    fb[i] = fillc
                    i = i + 1
                vm[0] = ip + 2
            elif op == 2:                     # AT col row
                vm[2] = prog[ip + 1] * cell
                vm[3] = prog[ip + 2] * cell
                vm[0] = ip + 3
            elif op == 3:                     # COLOR fg bg
                vm[4] = prog[ip + 1]
                vm[5] = prog[ip + 2]
                vm[0] = ip + 3
            elif op == 4:                     # TEXT len chars...
                n = prog[ip + 1]
                k = 0
                while k < n:
                    if vm[2] + cell > stride:
                        vm[2] = 0
                        vm[3] = vm[3] + cell
                    ch = prog[ip + 2 + k]
                    r = 0
                    while r < cell:
                        cix = 0
                        while cix < cell:
                            col = vm[5]
                            if glyphs[ch * cell * cell + r * cell + cix] == 1:
                                col = vm[4]
                            fb[(vm[3] + r) * stride + vm[2] + cix] = col
                            cix = cix + 1
                        r = r + 1
                    vm[2] = vm[2] + cell
                    k = k + 1
                vm[0] = ip + 2 + n
            elif op == 5:                     # RECT x y w h color
                x = prog[ip + 1]
                y = prog[ip + 2]
                w = prog[ip + 3]
                hh = prog[ip + 4]
                rectc = prog[ip + 5]
                yy = 0
                while yy < hh:
                    xx = 0
                    while xx < w:
                        fb[(y + yy) * stride + x + xx] = rectc
                        xx = xx + 1
                    yy = yy + 1
                vm[0] = ip + 6
            elif op == 6:                     # NL
                vm[2] = 0
                vm[3] = vm[3] + cell
                vm[0] = ip + 1
            elif op == 7:                     # JMP addr
                vm[0] = prog[ip + 1]
            elif op == 8:                     # SET reg imm
                vm[6 + prog[ip + 1]] = prog[ip + 2]
                vm[0] = ip + 3
            elif op == 9:                     # DEC reg
                vm[6 + prog[ip + 1]] = vm[6 + prog[ip + 1]] - 1
                vm[0] = ip + 2
            elif op == 10:                    # JNZ reg addr
                if vm[6 + prog[ip + 1]] != 0:
                    vm[0] = prog[ip + 2]
                else:
                    vm[0] = ip + 3
            vm[14] = vm[14] + 1
            s = s + 1
        else:
            s = budget


class Asm:
    def __init__(self):
        self.words = []
        self.labels = {}
        self.fixups = []

    def label(self, name):
        self.labels[name] = len(self.words)

    def clear(self, color):
        self.words += [CLEAR, color]

    def at(self, col, row):
        self.words += [AT, col, row]

    def color(self, fg, bg):
        self.words += [COLOR, fg, bg]

    def text(self, s):
        b = [ord(c) for c in s]
        self.words += [TEXT, len(b)] + b

    def rect(self, x, y, w, h, c):
        self.words += [RECT, x, y, w, h, c]

    def nl(self):
        self.words += [NL]

    def jmp(self, name):
        self.fixups.append((len(self.words) + 1, name))
        self.words += [JMP, -1]

    def set(self, reg, imm):
        self.words += [SET, reg, imm]

    def dec(self, reg):
        self.words += [DEC, reg]

    def jnz(self, reg, name):
        self.fixups.append((len(self.words) + 2, name))
        self.words += [JNZ, reg, -1]

    def halt(self):
        self.words += [HALT]

    def assemble(self):
        for pos, name in self.fixups:
            self.words[pos] = self.labels[name]
        return np.array(self.words, dtype=np.int32)


def build():
    W_ = PALETTE
    a = Asm()
    a.clear(0x000000)
    a.rect(0, 0, W, 40, 0x0000AA)
    a.color(0xFFFFFF, 0x0000AA)
    a.at(1, 1)
    a.text("vkOS 0.1")
    a.at(60, 1)
    a.text("GPU SHELL")
    a.color(0xAAAAAA, 0x000000)
    a.at(0, 3)
    a.text("This console was booted by a bytecode VM inside a Vulkan kernel.")
    a.at(0, 4)
    a.text("Program counter, registers, cursor and framebuffer all live in VRAM.")
    a.at(0, 6)
    a.color(0x55FF55, 0x000000)
    a.text("countdown: ")
    a.set(0, 5)
    a.label("loop")
    a.text(".")
    a.dec(0)
    a.jnz(0, "loop")
    a.text(" done")
    a.nl()
    a.nl()
    a.color(0x55FFFF, 0x000000)
    a.text("one dispatch: clear, text, a rect, and a 5-iteration branch loop.")
    a.halt()
    return a.assemble(), len(a.words)


def main():
    os_ = GPUOS(w=W, h=H, cell=CELL)
    prog, words = build()

    vm = vnp.zeros((16,), dtype="int32")
    pbuf = vnp.array(prog)

    import time
    t0 = time.perf_counter()
    vm_run[1](os_.fb, os_.glyphs, pbuf, vm, W, H, CELL, 5000)
    vnp.flush()
    dt = (time.perf_counter() - t0) * 1e3

    state = vm.to_numpy()
    out = Path(__file__).resolve().parent / "out"
    out.mkdir(exist_ok=True)
    os_.save(str(out / "07_vm.png"))
    print(f"program     {words} int32 words")
    print(f"executed    {int(state[14])} VM instructions on the GPU")
    print(f"halted      {bool(state[1])}")
    print(f"cursor      col {state[2] // CELL}, row {state[3] // CELL}")
    print(f"registers   {state[6:14].tolist()}")
    print(f"dispatch    {dt:.2f} ms")
    print(f"wrote       {out / '07_vm.png'}")


if __name__ == "__main__":
    main()

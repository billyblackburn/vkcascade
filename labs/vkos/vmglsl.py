"""Hand-written GLSL core for the pixel VM.

A 16-deep local stack (dynamic indexing is legal GLSL), per-pixel program
counter, branches and scratch memory. Compiled once through shaderc and
dispatched through vknumbers' SPIR-V loader.
"""
from __future__ import annotations

import struct

import numpy as np

import vknumbers as vnp
from vknumbers.spirv import compile_glsl, load_spirv

SRC = r"""
#version 450
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) buffer FB { uint fb[]; };
layout(set = 0, binding = 1) buffer PROG { int prog[]; };
layout(set = 0, binding = 2) buffer IMMS { float imms[]; };
layout(set = 0, binding = 3) buffer SCRATCH { float scratch[]; };

layout(push_constant) uniform PC {
    int w;
    int h;
    float t;
    int n;
    int budget;
} pc;

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i < pc.n) {
        float st[16];
        for (int k = 0; k < 16; k++) st[k] = 0.0;
        int sp = 0;
        int ip = 0;
        int steps = 0;
        int run = 1;
        float x = float(i % pc.w) / float(pc.w);
        float y = float(i / pc.w) / float(pc.h);
        while (run == 1 && steps < pc.budget) {
            int op = prog[ip * 4];
            int a = prog[ip * 4 + 1];
            ip += 1;
            steps += 1;
            if (op == 0) {
                run = 0;
            } else if (op == 1) {
                if (sp < 15) { st[sp] = imms[a]; sp += 1; }
            } else if (op == 2) {
                if (sp < 15) { st[sp] = x; sp += 1; }
            } else if (op == 3) {
                if (sp < 15) { st[sp] = y; sp += 1; }
            } else if (op == 4) {
                if (sp < 15) { st[sp] = pc.t; sp += 1; }
            } else if (op == 5) {
                sp -= 1; st[sp - 1] += st[sp];
            } else if (op == 6) {
                sp -= 1; st[sp - 1] -= st[sp];
            } else if (op == 7) {
                sp -= 1; st[sp - 1] *= st[sp];
            } else if (op == 8) {
                st[sp - 1] = sin(st[sp - 1]);
            } else if (op == 9) {
                st[sp - 1] = fract(st[sp - 1]);
            } else if (op == 10) {
                if (sp < 15) { st[sp] = st[sp - 1]; sp += 1; }
            } else if (op == 11) {
                float v = st[sp - 1];
                float r = 0.5 + 0.5 * cos(6.28318 * (v + 0.0));
                float g = 0.5 + 0.5 * cos(6.28318 * (v + 0.33));
                float b = 0.5 + 0.5 * cos(6.28318 * (v + 0.67));
                fb[i] = (255u << 24) | (uint(b * 255.0) << 16) |
                        (uint(g * 255.0) << 8) | uint(r * 255.0);
                run = 0;
            } else if (op == 12) {
                sp -= 1; st[sp - 1] /= st[sp];
            } else if (op == 13) {
                st[sp - 1] = cos(st[sp - 1]);
            } else if (op == 14) {
                st[sp - 1] = abs(st[sp - 1]);
            } else if (op == 15) {
                st[sp - 1] = sqrt(max(0.0, st[sp - 1]));
            } else if (op == 16) {
                if (sp < 15) { st[sp] = 3.14159265; sp += 1; }
            } else if (op == 17) {
                ip = a;
            } else if (op == 18) {
                sp -= 1;
                if (st[sp] == 0.0) ip = a;
            } else if (op == 19) {
                sp -= 1;
                if (st[sp] != 0.0) ip = a;
            } else if (op == 20) {
                if (sp < 15) { st[sp] = scratch[i * 16 + a]; sp += 1; }
            } else if (op == 21) {
                sp -= 1;
                scratch[i * 16 + a] = st[sp];
            }
        }
    }
}
"""

_compiled = None


class GLSLVM:
    def __init__(self, words, consts):
        global _compiled
        if _compiled is None:
            _compiled = load_spirv(compile_glsl(SRC), name="vmglsl")
        self.kernel = _compiled
        self.prog = vnp.array(np.asarray(words, dtype=np.int32))
        self.imms = vnp.array(np.asarray(consts, dtype=np.float32))
        self.scratch = None

    def run(self, fb, w: int, h: int, t: float, budget: int = 512):
        n = w * h
        if self.scratch is None or self.scratch.size != n * 16:
            self.scratch = vnp.zeros((n * 16,), dtype="float32")
        push = struct.pack("<iifii", w, h, float(t), n, int(budget))
        self.kernel.dispatch(fb, self.prog, self.imms, self.scratch,
                             grid=(n + 63) // 64, push_constants=push)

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
layout(set = 0, binding = 4) buffer TENSOR { float tensor[]; };
layout(set = 0, binding = 5) buffer RESULTS { float results[]; };

layout(push_constant) uniform PC {
    int w;
    int h;
    float t;
    int n;
    int budget;
    int tensor_n;
    int results_n;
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
        int rs[8];
        for (int k2 = 0; k2 < 8; k2++) rs[k2] = 0;
        int rsp = 0;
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
            } else if (op == 22) {
                if (rsp < 8) { rs[rsp] = ip; rsp += 1; ip = a; }
                else { run = 0; }
            } else if (op == 23) {
                if (rsp > 0) { rsp -= 1; ip = rs[rsp]; }
            } else if (op == 24) {
                sp -= 1;
                int ti = int(st[sp]);
                float tv = 0.0;
                if (ti >= 0 && ti < pc.tensor_n) tv = tensor[ti];
                st[sp] = tv;
                sp += 1;
            } else if (op == 25) {
                sp -= 1;
                st[sp - 1] = (st[sp - 1] < st[sp]) ? 1.0 : 0.0;
            } else if (op == 26) {
                sp -= 1;
                st[sp - 1] = (st[sp - 1] > st[sp]) ? 1.0 : 0.0;
            } else if (op == 27) {
                sp -= 1;
                st[sp - 1] = (st[sp - 1] == st[sp]) ? 1.0 : 0.0;
            } else if (op == 28) {
                sp -= 1;
                if (i < pc.results_n) results[i] = st[sp];
            } else if (op == 29) {
                sp -= 1;
                st[sp - 1] = min(st[sp - 1], st[sp]);
            } else if (op == 30) {
                sp -= 1;
                st[sp - 1] = max(st[sp - 1], st[sp]);
            } else if (op == 31) {
                sp -= 2;
                st[sp - 1] = clamp(st[sp - 1], st[sp], st[sp + 1]);
            } else if (op == 32) {
                sp -= 2;
                st[sp - 1] = mix(st[sp - 1], st[sp], st[sp + 1]);
            } else if (op == 33) {
                sp -= 1;
                int li = int(st[sp]);
                float lv = 0.0;
                if (li >= 0 && li < 16) lv = scratch[i * 16 + li];
                st[sp] = lv;
                sp += 1;
            } else if (op == 34) {
                sp -= 1;
                float sv = st[sp];
                sp -= 1;
                int si = int(st[sp]);
                if (si >= 0 && si < 16) scratch[i * 16 + si] = sv;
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
        self._zero = None

    def run(self, fb, w: int, h: int, t: float, budget: int = 512,
            tensor=None, tensor_n: int = 0, results=None, results_n: int = 0):
        n = w * h
        if self.scratch is None or self.scratch.size != n * 16:
            self.scratch = vnp.zeros((n * 16,), dtype="float32")
        if tensor is None:
            if self._zero is None:
                self._zero = vnp.zeros((1,), dtype="float32")
            tensor = self._zero
            tensor_n = 0
        if results is None:
            if self._zero is None:
                self._zero = vnp.zeros((1,), dtype="float32")
            results = self._zero
            results_n = 0
        push = struct.pack("<iifiiii", w, h, float(t), n, int(budget),
                           int(tensor_n), int(results_n))
        self.kernel.dispatch(fb, self.prog, self.imms, self.scratch, tensor, results,
                             grid=(n + 63) // 64, push_constants=push)

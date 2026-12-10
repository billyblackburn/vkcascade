"""A host-visible dispatch ring and a GPU-side enqueue kernel."""
from __future__ import annotations

import ctypes

import numpy as np

import vknumbers as vnp
from vknumbers.ndarray import ndarray as VkArray

from vkterm import _HostBuf, _L

CAP = 16


@vnp.kernel(local_size=(1, 1, 1))
def ring_push(r: "int32_buf", pkg: int, fn: int, a: int, b: int):
    h = r[0]
    if h < 15:
        r[1 + h * 4] = pkg
        r[2 + h * 4] = fn
        r[3 + h * 4] = a
        r[4 + h * 4] = b
        r[0] = h + 1


class Ring:
    def __init__(self):
        self.n = 1 + CAP * 4
        self._buf = _HostBuf(self.n * 4)
        addr = _L.vkn_buf_host_ptr(self._buf.ptr)
        self.np = np.ctypeslib.as_array(
            (ctypes.c_int32 * self.n).from_address(int(addr)))
        self.v = VkArray(self._buf, (self.n,), "int32")
        self.clear()

    def clear(self):
        self.np[0] = 0

    def push(self, pkg: int, fn: int, a: int = 0, b: int = 0):
        ring_push[1](self.v, int(pkg), int(fn), int(a), int(b))
        vnp.flush()

    def drain(self):
        n = int(self.np[0])
        out = []
        for i in range(min(n, CAP)):
            base = 1 + i * 4
            out.append(tuple(int(x) for x in self.np[base:base + 4]))
        self.np[0] = 0
        return out

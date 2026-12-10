"""vkterm: a VRAM-resident text terminal with scrollback.

Cells are uint32 (glyph, fg, bg, cursor). A ring buffer holds history, two
fixed rows hold the title and footer, and the prompt row is fixed too. The
compositor maps three regions in one pass; scrolling is an index change.
"""
from __future__ import annotations

import ctypes

import numpy as np

import vknumbers as vnp
from vknumbers import _backend as B, global_id_x
from vknumbers.ndarray import ndarray as VkArray

from gpuos import FONT, PALETTE, BLACK, WHITE, BLUE, fill_rect

RING_ROWS = 256

_L = B.lib()
_L.vkn_buf_alloc_host.argtypes = [ctypes.c_size_t]
_L.vkn_buf_alloc_host.restype = ctypes.c_void_p
_L.vkn_buf_host_ptr.argtypes = [ctypes.c_void_p]
_L.vkn_buf_host_ptr.restype = ctypes.c_uint64


class _HostBuf:
    def __init__(self, nbytes: int):
        self.ptr = _L.vkn_buf_alloc_host(nbytes)
        if not self.ptr:
            raise MemoryError("host-visible allocation failed")
        self.nbytes = nbytes


def _font_words():
    words = np.zeros((256,), dtype=np.uint32)
    for ch in range(128):
        lo = 0
        hi = 0
        for r in range(8):
            bits = int(FONT[ch][r])
            if r < 4:
                lo |= bits << (r * 8)
            else:
                hi |= bits << ((r - 4) * 8)
        words[ch * 2] = lo
        words[ch * 2 + 1] = hi
    return words


@vnp.kernel(local_size=(64, 1, 1))
def term_line(cells: "uint32_buf", chars: "int32_buf", n: int, row: int,
              start: int, cols: int, fg: int, bg: int, cursor: int):
    i = global_id_x()
    if i < n:
        cell = chars[i] | (fg << 8) | (bg << 12)
        if i + start == cursor:
            cell = cell | 65536
        cells[row * cols + start + i] = cell


@vnp.kernel(local_size=(64, 1, 1))
def compose(fb: "uint32_buf", fixed_cells: "uint32_buf", ring: "uint32_buf",
            font: "uint32_buf", pal: "uint32_buf",
            w: int, h: int, scale: int, cw: int,
            ring_rows: int, head: int, view: int, pw: int):
    i = global_id_x()
    if i < w * h:
        gx = i % w
        gy = i // w
        cols = pw // cw
        rows = h // cw
        col = gx // cw
        row = gy // cw
        cell = 32
        if gx >= pw:
            cell = 32
        elif row == 0:
            cell = fixed_cells[col]
        elif row == rows - 2:
            cell = fixed_cells[cols + col]
        elif row == rows - 1:
            cell = fixed_cells[2 * cols + col]
        else:
            vis = rows - 3
            idx = head - vis + view + (row - 1)
            if idx >= 0:
                idx = idx % ring_rows
                cell = ring[idx * cols + col]
        ch = cell & 255
        fg = (cell >> 8) & 15
        bg = (cell >> 12) & 15
        if ((cell >> 16) & 1) == 1:
            tmp = fg
            fg = bg
            bg = tmp
        px = (gx % cw) // scale
        py = (gy % cw) // scale
        word = font[ch * 2 + py // 4]
        bit = (word >> ((py % 4) * 8 + px)) & 1
        idx2 = bg
        if bit == 1:
            idx2 = fg
        fb[gy * w + gx] = pal[idx2]


@vnp.kernel(local_size=(1, 1, 1))
def term_input(cells: "uint32_buf", st: "int32_buf", line: "int32_buf",
               events: "int32_buf", row: int, cols: int, fg: int, bg: int):
    n = events[0]
    k = 0
    while k < n:
        e = events[1 + k]
        if e == -2:
            st[2] = 1
            k = n
        else:
            if e == -1:
                if st[0] > 0:
                    st[0] = st[0] - 1
                    cells[row * cols + 2 + st[0]] = 32 | (fg << 8) | (bg << 12)
            else:
                if st[0] < cols - 3:
                    line[st[0]] = e
                    cells[row * cols + 2 + st[0]] = e | (fg << 8) | (bg << 12)
                    st[0] = st[0] + 1
            k = k + 1
    cells[row * cols + 2 + st[0]] = cells[row * cols + 2 + st[0]] | 65536


@vnp.kernel(local_size=(1, 1, 1))
def mark_cursor(ring: "uint32_buf", row: int, col: int, cols: int):
    ring[row * cols + col] = ring[row * cols + col] | 65536


@vnp.kernel(local_size=(1, 1, 1))
def term_reset(st: "int32_buf"):
    st[0] = 0
    st[2] = 0


@vnp.kernel(local_size=(1, 1, 1))
def term_fmt(cells: "uint32_buf", val: "float32_buf", row: int, col: int,
             width: int, cols: int, decimals: int, fg: int, bg: int):
    v = val[0]
    neg = 0
    if v < 0.0:
        neg = 1
        v = 0.0 - v
    scale = 1.0
    d = 0
    while d < decimals:
        scale = scale * 10.0
        d = d + 1
    iv = int(v)
    fv = int((v - float(iv)) * scale + 0.5)
    if fv >= int(scale):
        iv = iv + 1
        fv = 0
    p = col + width - 1
    if decimals > 0:
        k = 0
        while k < decimals:
            cells[row * cols + p] = 48 + fv % 10 | (fg << 8) | (bg << 12)
            fv = fv / 10
            p = p - 1
            k = k + 1
        cells[row * cols + p] = 46 | (fg << 8) | (bg << 12)
        p = p - 1
    if iv == 0:
        cells[row * cols + p] = 48 | (fg << 8) | (bg << 12)
        p = p - 1
    while iv > 0:
        cells[row * cols + p] = 48 + iv % 10 | (fg << 8) | (bg << 12)
        iv = iv / 10
        p = p - 1
    if neg == 1:
        cells[row * cols + p] = 45 | (fg << 8) | (bg << 12)
        p = p - 1
    while p >= col:
        cells[row * cols + p] = 32 | (bg << 12)
        p = p - 1


@vnp.kernel(local_size=(1, 1, 1))
def pick1(dst: "float32_buf", src: "float32_buf", idx: int):
    dst[0] = src[idx]


def extract(arr, index: int):
    out = vnp.zeros((1,), dtype="float32")
    pick1[1](out, arr, int(index))
    return out


class VKTerm:
    def __init__(self, w: int, h: int, scale: int = 2, pane_w: int | None = None):
        self.w, self.h, self.scale = w, h, scale
        self.cw = 8 * scale
        self.pw = int(pane_w or w)
        self.cols = self.pw // self.cw
        self.rows = h // self.cw
        self.fixed_cells = vnp.zeros((3 * self.cols,), dtype="uint32")
        self.ring = vnp.zeros((RING_ROWS * self.cols,), dtype="uint32")
        self.font = vnp.array(_font_words())
        self.pal = vnp.array(PALETTE)
        self.head = 0
        self.view = 0
        self.st = vnp.zeros((4,), dtype="int32")
        self.line_buf = vnp.zeros((256,), dtype="int32")
        self._host = _HostBuf(64 * 4)
        addr = _L.vkn_buf_host_ptr(self._host.ptr)
        self._host_np = np.ctypeslib.as_array(
            (ctypes.c_int32 * 64).from_address(int(addr)))
        self.events = VkArray(self._host, (64,), "int32")
        self.clear()

    # -- layout -----------------------------------------------------
    def clear(self, bg: int = BLACK):
        fill = 32 | (bg << 12)
        fill_rect[((RING_ROWS * self.cols) + 63) // 64](
            self.ring, self.cols, 0, 0, self.cols, RING_ROWS, int(fill))
        fill_rect[((3 * self.cols) + 63) // 64](
            self.fixed_cells, self.cols, 0, 0, self.cols, 3, int(fill))
        self.head = 0
        self.view = 0
        vnp.flush()

    def fixed(self, slot: int, text: str, fg: int = 7, bg: int = BLACK, cursor: int = -1):
        codes = np.frombuffer(text.encode("ascii", "replace"), dtype=np.uint8).astype(np.int32)
        payload = np.zeros((self.cols,), dtype=np.int32)
        n = min(len(codes), self.cols)
        payload[:n] = codes[:n]
        buf = vnp.array(payload)
        term_line[(self.cols + 63) // 64](self.fixed_cells, buf, n, int(slot), 0,
                                          self.cols, int(fg), int(bg), int(cursor))

    def append(self, text: str, fg: int = 7, bg: int = BLACK):
        row = self.head % RING_ROWS
        codes = np.frombuffer(text.encode("ascii", "replace"), dtype=np.uint8).astype(np.int32)
        payload = np.zeros((self.cols,), dtype=np.int32)
        n = min(len(codes), self.cols)
        payload[:n] = codes[:n]
        buf = vnp.array(payload)
        term_line[(self.cols + 63) // 64](self.ring, buf, n, row, 0,
                                          self.cols, int(fg), int(bg), -1)
        self.head += 1
        self.view = 0
        return row

    def number(self, row: int, col: int, width: int, value, decimals: int = 0,
               fg: int = 7, bg: int = BLACK):
        if col >= self.cols:
            return
        width = min(width, self.cols - col)
        if not isinstance(value, vnp.ndarray):
            value = vnp.array(np.array([float(value)], dtype=np.float32))
        elif value.ndim == 0:
            value = value.reshape(1)
        term_fmt[1](self.ring, value, int(row), int(col), int(width),
                    self.cols, int(decimals), int(fg), int(bg))

    def write_ring(self, row: int, text: str, fg: int = 7, bg: int = BLACK):
        codes = np.frombuffer(text.encode("ascii", "replace"), dtype=np.uint8).astype(np.int32)
        payload = np.zeros((self.cols,), dtype=np.int32)
        n = min(len(codes), self.cols)
        payload[:n] = codes[:n]
        buf = vnp.array(payload)
        term_line[(self.cols + 63) // 64](self.ring, buf, n, int(row) % RING_ROWS, 0,
                                          self.cols, int(fg), int(bg), -1)

    def mark_cursor(self, row: int, col: int):
        mark_cursor[1](self.ring, int(row) % RING_ROWS, int(col), self.cols)

    def page(self, delta: int):
        max_back = max(0, self.head - (self.rows - 3))
        self.view = max(0, min(max_back, self.view + delta))
        return self.view

    # -- input ------------------------------------------------------
    def feed(self, events, fg: int = 7, bg: int = BLACK):
        if not events:
            return
        n = min(len(events), 63)
        self._host_np[0] = n
        self._host_np[1:1 + n] = np.asarray(events[:n], dtype=np.int32)
        term_input[1](self.fixed_cells, self.st, self.line_buf, self.events,
                      1, self.cols, int(fg), int(bg))

    def take_command(self):
        if int(self.st.to_numpy()[2]) == 0:
            return None
        n = int(self.st.to_numpy()[0])
        text = "".join(chr(c) for c in self.line_buf.to_numpy()[:n])
        term_reset[1](self.st)
        return text

    def composite(self, fb):
        n = self.w * self.h
        compose[(n + 63) // 64](fb, self.fixed_cells, self.ring, self.font, self.pal,
                                self.w, self.h, self.scale, self.cw,
                                RING_ROWS, self.head, self.view, self.pw)

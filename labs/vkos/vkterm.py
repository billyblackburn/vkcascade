"""vkterm: a VRAM-resident text terminal.

One uint32 per cell (glyph, fg, bg, flags), a 1 KB bit-packed font, and a
single-pass compositor. Text is written a row at a time at absolute positions,
so scrolling costs nothing: no pixel rows are ever copied.
"""
from __future__ import annotations

import ctypes

import numpy as np

import vknumbers as vnp
from vknumbers import _backend as B, global_id_x
from vknumbers.ndarray import ndarray as VkArray

from gpuos import FONT, PALETTE, BLACK, WHITE, BLUE, fill_rect

CELL_FLAG_CURSOR = 1 << 16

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


@vnp.kernel(local_size=(64, 1, 1))
def term_line(cells: "uint32_buf", chars: "int32_buf", n: int, row: int,
              start: int, cols: int, rows: int, head: int, fg: int, bg: int, cursor: int):
    i = global_id_x()
    if i < n:
        cell = chars[i] | (fg << 8) | (bg << 12)
        if i + start == cursor:
            cell = cell | 65536
        cells[((row + head) % rows) * cols + start + i] = cell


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
def term_reset(st: "int32_buf"):
    st[0] = 0
    st[2] = 0


@vnp.kernel(local_size=(64, 1, 1))
def compose(fb: "uint32_buf", cells: "uint32_buf", font: "uint32_buf",
            pal: "uint32_buf", w: int, h: int, scale: int, cw: int):
    i = global_id_x()
    if i < w * h:
        gx = i % w
        gy = i // w
        cols = w // cw
        rows = h // cw
        col = gx // cw
        row = gy // cw
        cell = cells[row * cols + col]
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
        idx = 0
        if ((word >> ((py % 4) * 8 + px)) & 1) == 1:
            idx = fg
        else:
            idx = bg
        fb[gy * w + gx] = pal[idx]


@vnp.kernel(local_size=(1, 1, 1))
def pick1(dst: "float32_buf", src: "float32_buf", idx: int):
    dst[0] = src[idx]


def extract(arr, index: int):
    """Copy one element into its own 1-float buffer (device to device)."""
    out = vnp.zeros((1,), dtype="float32")
    pick1[1](out, arr, int(index))
    return out


class VKTerm:
    def __init__(self, w: int, h: int, scale: int = 2):
        self.w, self.h, self.scale = w, h, scale
        self.cw = 8 * scale
        self.cols = w // self.cw
        self.rows = h // self.cw
        self.cells = vnp.zeros((self.rows * self.cols,), dtype="uint32")
        self.st = vnp.zeros((4,), dtype="int32")
        self.line_buf = vnp.zeros((256,), dtype="int32")
        self._host = _HostBuf(64 * 4)
        addr = _L.vkn_buf_host_ptr(self._host.ptr)
        self._host_np = np.ctypeslib.as_array(
            (ctypes.c_int32 * 64).from_address(int(addr)))
        self.events = VkArray(self._host, (64,), "int32")
        self.font = vnp.array(_font_words())
        self.pal = vnp.array(PALETTE)
        self.clear()

    def clear(self, bg: int = BLACK):
        fill = 32 | (bg << 12)
        fill_rect[((self.rows * self.cols) + 63) // 64](
            self.cells, self.cols, 0, 0, self.cols, self.rows, int(fill))
        vnp.flush()

    def line(self, row: int, text: str, fg: int = 7, bg: int = BLACK, cursor: int = -1):
        codes = np.frombuffer(text.encode("ascii", "replace"), dtype=np.uint8).astype(np.int32)
        payload = np.zeros((self.cols,), dtype=np.int32)
        n = min(len(codes), self.cols)
        payload[:n] = codes[:n]
        buf = vnp.array(payload)
        term_line[(self.cols + 63) // 64](
            self.cells, buf, n, int(row), 0, self.cols, self.rows, 0,
            int(fg), int(bg), int(cursor))


    def feed(self, events, row: int, fg: int = 7, bg: int = BLACK):
        """Queue keystrokes for the GPU line editor. -1 backspace, -2 enter."""
        if not events:
            return
        n = min(len(events), 63)
        self._host_np[0] = n
        self._host_np[1:1 + n] = np.asarray(events[:n], dtype=np.int32)
        term_input[1](self.cells, self.st, self.line_buf, self.events,
                      int(row), self.cols, int(fg), int(bg))

    def take_command(self):
        if int(self.st.to_numpy()[2]) == 0:
            return None
        st = self.st.to_numpy()
        n = int(st[0])
        text = "".join(chr(c) for c in self.line_buf.to_numpy()[:n])
        term_reset[1](self.st)
        return text


    def number(self, row: int, col: int, width: int, value, decimals: int = 0,
               fg: int = 7, bg: int = BLACK):
        if not isinstance(value, vnp.ndarray):
            value = vnp.array(np.array([float(value)], dtype=np.float32))
        elif value.ndim == 0:
            value = value.reshape(1)
        term_fmt[1](self.cells, value, int(row), int(col), int(width),
                    self.cols, int(decimals), int(fg), int(bg))

    def at(self, row: int, text: str, col: int = 0, fg: int = 7, bg: int = BLACK):
        """Write a short string at a column without touching the rest of the row."""
        codes = np.frombuffer(text.encode("ascii", "replace"), dtype=np.uint8).astype(np.int32)
        payload = np.zeros((self.cols,), dtype=np.int32)
        n = min(len(codes), self.cols - col)
        payload[:n] = codes[:n]
        buf = vnp.array(payload)
        term_line[(self.cols + 63) // 64](
            self.cells, buf, n, int(row), int(col), self.cols, self.rows, 0,
            int(fg), int(bg), -1)

    def set_rows(self, rows, bg: int = BLACK, cursor=None):
        arr = np.full((self.rows * self.cols,), 32 | (bg << 12), dtype=np.uint32)
        for r, entry in enumerate(rows):
            if r >= self.rows:
                break
            text, fg, cbg = entry
            base = r * self.cols
            for c, ch in enumerate(text[: self.cols]):
                arr[base + c] = ord(ch) | (fg << 8) | (cbg << 12)
        if cursor is not None:
            r, c = cursor
            if 0 <= r < self.rows and 0 <= c < self.cols:
                arr[r * self.cols + c] |= 1 << 16
        self.cells = vnp.array(arr)
        vnp.flush()

    def composite(self, fb):
        n = self.w * self.h
        compose[(n + 63) // 64](fb, self.cells, self.font, self.pal,
                                self.w, self.h, self.scale, self.cw)

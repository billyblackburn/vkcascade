"""vkterm: a VRAM-resident text terminal.

One uint32 per cell (glyph, fg, bg, flags), a 1 KB bit-packed font, and a
single-pass compositor. Text is written a row at a time at absolute positions,
so scrolling costs nothing: no pixel rows are ever copied.
"""
from __future__ import annotations

import numpy as np

import vknumbers as vnp
from vknumbers import global_id_x

from gpuos import FONT, PALETTE, BLACK, WHITE, BLUE, fill_rect

CELL_FLAG_CURSOR = 1 << 16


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
              cols: int, rows: int, head: int, fg: int, bg: int, cursor: int):
    i = global_id_x()
    if i < cols:
        ch = 32
        if i < n:
            ch = chars[i]
        cell = ch | (fg << 8) | (bg << 12)
        if i == cursor:
            cell = cell | 65536
        cells[((row + head) % rows) * cols + i] = cell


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


class VKTerm:
    def __init__(self, w: int, h: int, scale: int = 2):
        self.w, self.h, self.scale = w, h, scale
        self.cw = 8 * scale
        self.cols = w // self.cw
        self.rows = h // self.cw
        self.cells = vnp.zeros((self.rows * self.cols,), dtype="uint32")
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
            self.cells, buf, n, int(row), self.cols, self.rows, 0,
            int(fg), int(bg), int(cursor))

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

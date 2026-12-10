"""vkOS: a tiny console that lives in VRAM.

Every pixel, glyph and byte of console state sits in a Vulkan device buffer.
The host is only a keyboard and a frame grabber: it uploads a line of text,
dispatches a kernel, and reads the finished framebuffer back for display.

Font: font8x8 by Daniel Hepper (public domain), based on the IBM VGA 8x8 set.
"""

from __future__ import annotations

import numpy as np

import vknumbers as vnp
from vknumbers import global_id_x

# 16-colour EGA-style palette, packed 0x00RRGGBB
_RGB = [
    0x000000, 0x0000AA, 0x00AA00, 0x00AAAA,
    0xAA0000, 0xAA00AA, 0xAA5500, 0xAAAAAA,
    0x555555, 0x5555FF, 0x55FF55, 0x55FFFF,
    0xFF5555, 0xFF55FF, 0xFFFF55, 0xFFFFFF,
]
# Packed 0xAABBGGRR so the buffer bytes are already RGBA: no export conversion.
PALETTE = np.array([
    0xFF000000 | ((c & 0xFF) << 16) | (c & 0xFF00) | ((c >> 16) & 0xFF)
    for c in _RGB
], dtype=np.uint32)

BLACK, BLUE, GREEN, CYAN, RED, MAGENTA, BROWN, LGRAY = range(8)
DGRAY, LBLUE, LGREEN, LCYAN, LRED, LMAGENTA, YELLOW, WHITE = range(8, 16)

_FONT_HEX = (
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000183c3c1818001800363600000000000036367f367f363600"
    "0c3e031e301f0c00006333180c6663001c361c6e3b336e000606030000000000"
    "180c0606060c1800060c1818180c060000663cff3c660000000c0c3f0c0c0000"
    "00000000000c0c060000003f0000000000000000000c0c006030180c06030100"
    "3e63737b6f673e000c0e0c0c0c0c3f001e33301c06333f001e33301c30331e00"
    "383c36337f3078003f031f3030331e001c06031f33331e003f3330180c0c0c00"
    "1e33331e33331e001e33333e30180e00000c0c00000c0c00000c0c00000c0c06"
    "180c0603060c180000003f00003f0000060c1830180c06001e3330180c000c00"
    "3e637b7b7b031e000c1e33333f3333003f66663e66663f003c66030303663c00"
    "1f36666666361f007f46161e16467f007f46161e16060f003c66030373667c00"
    "3333333f333333001e0c0c0c0c0c1e007830303033331e006766361e36666700"
    "0f06060646667f0063777f7f6b63630063676f7b736363001c36636363361c00"
    "3f66663e06060f001e3333333b1e38003f66663e366667001e33070e38331e00"
    "3f2d0c0c0c0c1e003333333333333f0033333333331e0c006363636b7f776300"
    "6363361c1c3663003333331e0c0c1e007f6331184c667f001e06060606061e00"
    "03060c18306040001e18181818181e00081c36630000000000000000000000ff"
    "0c0c18000000000000001e303e336e000706063e66663b0000001e3303331e00"
    "3830303e33336e0000001e333f031e001c36060f06060f0000006e33333e301f"
    "0706366e666667000c000e0c0c0c1e00300030303033331e070666361e366700"
    "0e0c0c0c0c0c1e000000337f7f6b630000001f333333330000001e3333331e00"
    "00003b66663e060f00006e33333e307800003b6e66060f0000003e031e301f00"
    "080c3e0c0c2c18000000333333336e0000003333331e0c000000636b7f7f3600"
    "000063361c36630000003333333e301f00003f190c263f00380c0c070c0c3800"
    "1818180018181800070c0c380c0c07006e3b0000000000000000000000000000"
)

FONT = np.frombuffer(bytes.fromhex(_FONT_HEX), dtype=np.uint8)
FONT = FONT.reshape(128, 8)


def font_atlas(cell: int) -> np.ndarray:
    """Expand the 8x8 bit font into a byte-per-pixel atlas at ``cell`` pixels."""
    if cell % 8:
        raise ValueError("cell must be a multiple of 8")
    bits = ((FONT[:, :, None] >> np.arange(8)[None, None, :]) & 1).astype(np.uint8)
    reps = cell // 8
    if reps > 1:
        bits = np.repeat(np.repeat(bits, reps, axis=1), reps, axis=2)
    return bits.reshape(128, cell, cell)


@vnp.kernel(local_size=(64, 1, 1))
def clear(fb: "uint32_buf", n: int, color: uint32):
    i = global_id_x()
    if i < n:
        fb[i] = color


@vnp.kernel(local_size=(64, 1, 1))
def fill_rect(fb: "uint32_buf", stride: int, x: int, y: int, w: int, h: int, color: uint32):
    g = global_id_x()
    if g < w * h:
        px = x + g % w
        py = y + g // w
        fb[py * stride + px] = color


@vnp.kernel(local_size=(64, 1, 1))
def blit(fb: "uint32_buf", glyphs: "uint32_buf", chars: "int32_buf",
         count: int, cols: int, ox: int, oy: int, stride: int,
         cell: int, fg: uint32, bg: uint32):
    g = global_id_x()
    if g < count:
        ch = chars[g]
        px = ox + (g % cols) * cell
        py = oy + (g // cols) * cell
        r = 0
        while r < cell:
            c = 0
            while c < cell:
                col = bg
                if glyphs[ch * cell * cell + r * cell + c] == 1:
                    col = fg
                fb[(py + r) * stride + px + c] = col
                c = c + 1
            r = r + 1


@vnp.kernel(local_size=(64, 1, 1))
def shift_up(fb: "uint32_buf", n: int, stride: int, rows: int):
    i = global_id_x()
    if i < n:
        fb[i] = fb[i + rows * stride]


@vnp.kernel(local_size=(64, 1, 1))
def mandel(fb: "uint32_buf", pal: "uint32_buf", w: int, h: int,
           cx: float, cy: float, scale: float, iters: int, shift: int):
    g = global_id_x()
    if g < w * h:
        px = g % w
        py = g // w
        x0 = cx + (px - w * 0.5) * scale
        y0 = cy + (py - h * 0.5) * scale
        x = 0.0
        y = 0.0
        k = 0
        while (k < iters) and (x * x + y * y < 4.0):
            xt = x * x - y * y + x0
            y = 2.0 * x * y + y0
            x = xt
            k = k + 1
        if k >= iters:
            fb[g] = pal[0]
        else:
            fb[g] = pal[(k + shift) % 16]


@vnp.kernel(local_size=(64, 1, 1))
def plot_line(fb: "uint32_buf", data: "float32_buf", n: int,
              x0: int, y0: int, w: int, h: int, stride: int, color: uint32):
    i = global_id_x()
    if i < n:
        x = x0 + i * w // n
        y = y0 + h - int(data[i] * h)
        if y < y0:
            y = y0
        if y > y0 + h - 1:
            y = y0 + h - 1
        j = i - 1
        if j < 0:
            j = 0
        yp = y0 + h - int(data[j] * h)
        if yp < y0:
            yp = y0
        if yp > y0 + h - 1:
            yp = y0 + h - 1
        lo = y
        hi = yp
        if y > yp:
            lo = yp
            hi = y
        yy = lo
        while yy <= hi:
            fb[yy * stride + x] = color
            yy = yy + 1


@vnp.kernel(local_size=(64, 1, 1))
def shade_scaled(fb: "uint32_buf", data: "float32_buf",
                 lo: "float32_buf", hi: "float32_buf",
                 gw: int, gh: int, w: int, h: int,
                 x0: int, y0: int, stride: int):
    i = global_id_x()
    if i < w * h:
        px = i % w
        py = i // w
        sx = px * gw // w
        sy = py * gh // h
        v = (data[sy * gw + sx] - lo[0]) / (hi[0] - lo[0] + 1e-9)
        if v < 0.0:
            v = 0.0
        if v > 1.0:
            v = 1.0
        r = 0.0
        g = 0.0
        b = 0.0
        if v < 0.5:
            t1 = v * 2.0
            r = 0.05 + t1 * 0.55
            g = 0.02 + t1 * 0.10
            b = 0.15 + t1 * 0.35
        else:
            t2 = (v - 0.5) * 2.0
            r = 0.60 + t2 * 0.40
            g = 0.12 + t2 * 0.78
            b = 0.50 - t2 * 0.30
        col = uint32(int(r * 255.0)) | (uint32(int(g * 255.0)) << 8) | (uint32(int(b * 255.0)) << 16) | 0xFF000000
        fb[(y0 + py) * stride + x0 + px] = col


class GPUOS:
    """A 16-colour console whose pixels and glyphs live on the GPU."""

    def __init__(self, w: int = 1280, h: int = 800, cell: int = 16,
                 fg: int = LGRAY, bg: int = BLACK, footer_rows: int = 1):
        self.w, self.h, self.cell = w, h, cell
        self.cols, self.rows = w // cell, h // cell
        self.text_rows = self.rows - footer_rows
        self.fb = vnp.zeros((w * h,), dtype="uint32")
        self.glyphs = vnp.array(font_atlas(cell).reshape(-1).astype(np.uint32))
        self.pal = vnp.array(PALETTE)
        self.fg, self.bg = fg, bg
        self.col, self.row = 0, 0
        clear[(w * h + 63) // 64](self.fb, w * h, int(PALETTE[bg]))
        self.flush()

    # -- primitives -------------------------------------------------
    def flush(self):
        vnp.flush()

    def clear(self, bg: int | None = None):
        if bg is not None:
            self.bg = bg
        clear[(self.w * self.h + 63) // 64](self.fb, self.w * self.h, int(PALETTE[self.bg]))
        self.col, self.row = 0, 0

    def rect(self, x: int, y: int, w: int, h: int, color: int):
        n = w * h
        fill_rect[(n + 63) // 64](self.fb, self.w, x, y, w, h, int(PALETTE[color]))

    def box(self, x: int, y: int, w: int, h: int, fg: int, bg: int):
        self.rect(x + 1, y + 1, w - 2, h - 2, bg)
        self.rect(x, y, w, 1, fg)
        self.rect(x, y + h - 1, w, 1, fg)
        self.rect(x, y, 1, h, fg)
        self.rect(x + w - 1, y, 1, h, fg)

    def text_at(self, s: str, col: int, row: int,
                fg: int | None = None, bg: int | None = None):
        fg = self.fg if fg is None else fg
        bg = self.bg if bg is None else bg
        if not s:
            return
        codes = np.frombuffer(s.encode("ascii", "replace"), dtype=np.uint8).astype(np.int32)
        n = len(codes)
        off = 0
        r = row
        c0 = col
        while off < n:
            take = min(self.cols - c0, n - off)
            chunk = vnp.array(codes[off:off + take])
            blit[1](self.fb, self.glyphs, chunk, take, self.cols,
                    c0 * self.cell, r * self.cell, self.w, self.cell,
                    int(PALETTE[fg]), int(PALETTE[bg]))
            off += take
            r += 1
            c0 = 0

    # -- console ----------------------------------------------------
    def scroll(self, rows: int = 1):
        px = rows * self.cell
        top = self.text_rows * self.cell          # footer stays put
        n = self.w * (top - px)
        shift_up[(n + 63) // 64](self.fb, n, self.w, px)
        self.rect(0, top - px, self.w, px, self.bg)
        self.row = self.text_rows - rows

    def newline(self):
        self.col = 0
        self.row += 1
        if self.row >= self.text_rows:
            self.scroll(1)
        self.flush()

    def put(self, s: str = "", fg: int | None = None, bg: int | None = None):
        """Write a block of text, one dispatch per screen row."""
        for line in str(s).split("\n"):
            self.text_at(line, 0, self.row, fg, bg)
            self.col = len(line) % self.cols
            self.row += 1
            if self.row >= self.text_rows:
                self.scroll(1)
        self.flush()

    def prompt(self, text: str = "> ", fg: int | None = None, bg: int | None = None):
        self.text_at(text, 0, self.row, WHITE if fg is None else fg,
                     self.bg if bg is None else bg)
        self.col = len(text)

    def type(self, s: str, fg: int | None = None):
        self.text_at(s, self.col, self.row, self.fg if fg is None else fg)
        self.col += len(s)
        self.flush()


    def shade(self, data, x: int, y: int, w: int, h: int, gw: int, gh: int):
        """Colour a device matrix into the framebuffer; min/max stay on device."""
        lo = vnp.min(data).reshape(1)
        hi = vnp.max(data).reshape(1)
        shade_scaled[(w * h + 63) // 64](
            self.fb, data, lo, hi, gw, gh, w, h, int(x), int(y), self.w)
        self.flush()

    # -- screen capture --------------------------------------------
    def frame(self) -> np.ndarray:
        self.flush()
        raw = self.fb.to_numpy().reshape(self.h, self.w)
        return raw.view(np.uint8).reshape(self.h, self.w, 4)

    def save(self, path: str):
        from PIL import Image
        Image.fromarray(self.frame()).save(path)
        return path



    def plot(self, data, x: int, y: int, w: int, h: int, color: int):
        arr = np.asarray(data, dtype=np.float32).reshape(-1)
        buf = vnp.array(arr)
        n = len(arr)
        plot_line[(n + 63) // 64](self.fb, buf, n, x, y, w, h, self.w, int(PALETTE[color]))
        self.flush()

    def mandelbrot(self, cx: float, cy: float, scale: float,
                   iters: int = 300, shift: int = 0):
        mandel[(self.w * self.h + 63) // 64](
            self.fb, self.pal, self.w, self.h, cx, cy, scale, iters, shift)
        self.flush()

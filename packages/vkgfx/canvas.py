"""vkgfx: GPU raster primitives for charts, plots and consoles.

A ``Canvas`` is a ``uint32`` framebuffer in VRAM (packed ``0x00RRGGBB``).
Rectangles, polylines and heatmaps are drawn by compute kernels, so a chart's
data ink never touches the host. Text stays with the caller: bitmap glyphs on
the GPU for terminals, PIL on top for publication figures.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple, Union

import numpy as np

import vknumbers as vnp
from vknumbers import global_id_x

Color = Union[int, str, Tuple[int, int, int]]


def parse_color(c: Color) -> int:
    """Accept 0xRRGGBB, '#rrggbb' or an (r, g, b) tuple."""
    if isinstance(c, str):
        s = c.lstrip("#")
        if len(s) == 3:
            s = "".join(ch * 2 for ch in s)
        return int(s, 16) & 0xFFFFFF
    if isinstance(c, (tuple, list)):
        r, g, b = (int(v) for v in c[:3])
        return ((r & 0xFF) << 16) | ((g & 0xFF) << 8) | (b & 0xFF)
    return int(c) & 0xFFFFFF

def build_lut(cmap: Sequence[Color], n: int = 256) -> np.ndarray:
    """Interpolate a list of colours into an n-entry RGB lookup table."""
    cols = np.array([[(parse_color(c) >> 16) & 0xFF,
                      (parse_color(c) >> 8) & 0xFF,
                      parse_color(c) & 0xFF] for c in cmap], dtype=np.float32)
    if len(cols) == 1:
        cols = np.repeat(cols, 2, axis=0)
    xs = np.linspace(0.0, len(cols) - 1.0, n)
    lo = np.floor(xs).astype(int)
    hi = np.minimum(lo + 1, len(cols) - 1)
    t = (xs - lo)[:, None]
    rgb = cols[lo] * (1.0 - t) + cols[hi] * t
    rgb = np.clip(rgb, 0, 255).astype(np.uint32)
    return (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]



def resolve_lut(cmap) -> np.ndarray:
    """Accept a colour list, an (n,3) RGB table or a 256-entry packed LUT."""
    if isinstance(cmap, np.ndarray):
        if cmap.ndim == 1 and cmap.size == 256:
            # vkcolormaps packs 0xAABBGGRR; our framebuffer is 0x00RRGGBB
            v = cmap.astype(np.uint32)
            r = v & 0xFF
            g = (v >> 8) & 0xFF
            b = (v >> 16) & 0xFF
            return (r << 16) | (g << 8) | b
        if cmap.ndim == 2 and cmap.shape[1] >= 3:
            rgb = cmap[:, :3].astype(np.uint32)
            return (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    return build_lut(cmap)


@vnp.kernel(local_size=(64, 1, 1))
def fill_rect(fb: "uint32_buf", stride: int, height: int, x: int, y: int,
              w: int, h: int, color: uint32):
    g = global_id_x()
    if g < w * h:
        px = x + g % w
        py = y + g // w
        # A rect may hang off any edge; without this guard a negative x wraps
        # into the previous row and a tall rect writes past the framebuffer.
        if px >= 0 and py >= 0 and px < stride and py < height:
            fb[py * stride + px] = color


@vnp.kernel(local_size=(64, 1, 1))
def line_strip(fb: "uint32_buf", stride: int, height: int,
               xs: "float32_buf", ys: "float32_buf", n: int,
               color: uint32, thick: int):
    i = global_id_x()
    if i < n - 1:
        # Rasterise in integer pixels. Interpolating with `k / steps` in float
        # left holes in the line (two samples landing on one pixel, the next
        # skipped) and could drop the final endpoint altogether.
        x0 = int(xs[i] + 0.5)
        y0 = int(ys[i] + 0.5)
        x1 = int(xs[i + 1] + 0.5)
        y1 = int(ys[i + 1] + 0.5)
        dx = x1 - x0
        dy = y1 - y0
        ax = dx
        if ax < 0:
            ax = -ax
        ay = dy
        if ay < 0:
            ay = -ay
        steps = ax
        if ay > ax:
            steps = ay
        if steps < 1:
            steps = 1
        # Centre the stroke: a 1px line must land on its own pixel.
        hoff = int((thick - 1) / 2)
        k = 0
        while k <= steps:
            # Round, do not truncate: the driver turns the division into a
            # reciprocal multiply, so k/steps lands a hair below the exact
            # value and truncation drops the sample a pixel short.
            fx = dx * k / steps
            if fx < 0.0:
                fx = fx - 0.5
            else:
                fx = fx + 0.5
            fy = dy * k / steps
            if fy < 0.0:
                fy = fy - 0.5
            else:
                fy = fy + 0.5
            px = x0 + int(fx) - hoff
            py = y0 + int(fy) - hoff
            oy = 0
            while oy < thick:
                ox = 0
                while ox < thick:
                    qx = px + ox
                    qy = py + oy
                    if qx >= 0 and qx < stride and qy >= 0 and qy < height:
                        fb[qy * stride + qx] = color
                    ox = ox + 1
                oy = oy + 1
            k = k + 1


@vnp.kernel(local_size=(64, 1, 1))
def line_data(fb: "uint32_buf", stride: int, height: int,
              xs: "float32_buf", ys: "float32_buf", n: int,
              sx: float, ox: float, sy: float, oy: float,
              color: uint32, thick: int):
    i = global_id_x()
    if i < n - 1:
        x0 = int(xs[i] * sx + ox + 0.5)
        y0 = int(ys[i] * sy + oy + 0.5)
        x1 = int(xs[i + 1] * sx + ox + 0.5)
        y1 = int(ys[i + 1] * sy + oy + 0.5)
        dx = x1 - x0
        dy = y1 - y0
        ax = dx
        if ax < 0:
            ax = -ax
        ay = dy
        if ay < 0:
            ay = -ay
        steps = ax
        if ay > ax:
            steps = ay
        if steps < 1:
            steps = 1
        hoff = int((thick - 1) / 2)
        k = 0
        while k <= steps:
            # Round, do not truncate: the driver turns the division into a
            # reciprocal multiply, so k/steps lands a hair below the exact
            # value and truncation drops the sample a pixel short.
            fx = dx * k / steps
            if fx < 0.0:
                fx = fx - 0.5
            else:
                fx = fx + 0.5
            fy = dy * k / steps
            if fy < 0.0:
                fy = fy - 0.5
            else:
                fy = fy + 0.5
            px = x0 + int(fx) - hoff
            py = y0 + int(fy) - hoff
            oy2 = 0
            while oy2 < thick:
                ox2 = 0
                while ox2 < thick:
                    qx = px + ox2
                    qy = py + oy2
                    if qx >= 0 and qx < stride and qy >= 0 and qy < height:
                        fb[qy * stride + qx] = color
                    ox2 = ox2 + 1
                oy2 = oy2 + 1
            k = k + 1


@vnp.kernel(local_size=(64, 1, 1))
def heatmap_cells(fb: "uint32_buf", data: "float32_buf", lut: "uint32_buf",
                  cols: int, rows: int, x0: int, y0: int, cw: int, ch: int,
                  stride: int, vmin: float, vmax: float):
    i = global_id_x()
    if i < cols * rows:
        cx = i % cols
        cy = i // cols
        v = (data[i] - vmin) / (vmax - vmin + 1e-9)
        if v < 0.0:
            v = 0.0
        if v > 1.0:
            v = 1.0
        idx = int(v * 255.0)
        color = lut[idx]
        py = 0
        while py < ch:
            px = 0
            while px < cw:
                fb[(y0 + cy * ch + py) * stride + (x0 + cx * cw + px)] = color
                px = px + 1
            py = py + 1


@vnp.kernel(local_size=(64, 1, 1))
def bin_points(counts: "uint32_buf", xs: "float32_buf", ys: "float32_buf", n: int,
               sx: float, ox: float, sy: float, oy: float,
               gw: int, gh: int):
    i = global_id_x()
    if i < n:
        px = int(xs[i] * sx + ox)
        py = int(ys[i] * sy + oy)
        if px >= 0 and px < gw and py >= 0 and py < gh:
            atomic_add(counts[py * gw + px], 1)


@vnp.kernel(local_size=(64, 1, 1))
def shade_counts(fb: "uint32_buf", counts: "uint32_buf", lut: "uint32_buf",
                 gw: int, gh: int, x0: int, y0: int, stride: int,
                 vmax: float, log_scale: int):
    i = global_id_x()
    if i < gw * gh:
        c = float(counts[i])
        v = c / vmax
        if log_scale == 1:
            v = log(1.0 + c) / log(1.0 + vmax)
        if v < 0.0:
            v = 0.0
        if v > 1.0:
            v = 1.0
        idx = int(v * 255.0)
        fb[(y0 + i // gw) * stride + (x0 + i % gw)] = lut[idx]


@vnp.kernel(local_size=(64, 1, 1))
def stream_plot(fb: "uint32_buf", hist: "float32_buf", start: int, count: int,
                ring: int, x0: int, y0: int, w: int, h: int, stride: int,
                vmin: float, vmax: float, color: uint32, thick: int):
    i = global_id_x()
    if i < count:
        ia = (start + i) % ring
        rng = vmax - vmin
        if rng < 1e-12:
            rng = 1.0
        va = (hist[ia] - vmin) / rng
        if va < 0.0:
            va = 0.0
        if va > 1.0:
            va = 1.0
        ya = y0 + h - int(va * h + 0.5)
        if ya < y0:
            ya = y0
        if ya > y0 + h - 1:
            ya = y0 + h - 1
        xa = x0 + i * (w - 1) // (count - 1)
        if i < count - 1:
            ib = (start + i + 1) % ring
            vb = (hist[ib] - vmin) / rng
            if vb < 0.0:
                vb = 0.0
            if vb > 1.0:
                vb = 1.0
            yb = y0 + h - int(vb * h + 0.5)
            if yb < y0:
                yb = y0
            if yb > y0 + h - 1:
                yb = y0 + h - 1
            xb = x0 + (i + 1) * (w - 1) // (count - 1)
            dx = xb - xa
            dy = yb - ya
            ax = dx
            if ax < 0:
                ax = -ax
            ay = dy
            if ay < 0:
                ay = -ay
            steps = ax
            if ay > ax:
                steps = ay
            if steps < 1:
                steps = 1
            k = 0
            while k <= steps:
                t = k / steps
                px = int(xa + dx * t)
                py = int(ya + dy * t)
                fb[py * stride + px] = color
                k = k + 1


class Canvas:
    """A packed-RGB framebuffer with GPU drawing primitives."""

    def __init__(self, width: int, height: int, bg: Color = 0x1B1728):
        self.w, self.h = int(width), int(height)
        if self.w <= 0 or self.h <= 0:
            raise ValueError(f"canvas size must be positive, got {self.w}x{self.h}")
        self.fb = vnp.zeros((self.w * self.h,), dtype="uint32")
        self.clear(bg)

    # -- lifecycle --------------------------------------------------
    def clear(self, color: Color = 0x000000):
        fill_rect[(self.w * self.h + 63) // 64](
            self.fb, self.w, self.h, 0, 0, self.w, self.h, parse_color(color))

    def flush(self):
        vnp.flush()

    # -- primitives -------------------------------------------------
    def rect(self, x: int, y: int, w: int, h: int, color: Color):
        """Fill a rectangle, clipped to the canvas."""
        if w <= 0 or h <= 0:
            return
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(self.w, int(x) + int(w)), min(self.h, int(y) + int(h))
        if x1 <= x0 or y1 <= y0:
            return
        cw, ch = x1 - x0, y1 - y0
        fill_rect[(cw * ch + 63) // 64](
            self.fb, self.w, self.h, x0, y0, cw, ch, parse_color(color))

    def frame(self, x0: int, y0: int, x1: int, y1: int, color: Color, width: int = 1):
        """PIL-style inclusive bounding box outline."""
        w = x1 - x0 + 1
        h = y1 - y0 + 1
        self.rect(x0, y0, w, width, color)
        self.rect(x0, y1 - width + 1, w, width, color)
        self.rect(x0, y0, width, h, color)
        self.rect(x1 - width + 1, y0, width, h, color)

    def line(self, points: Sequence[Tuple[float, float]], color: Color,
             width: int = 1):
        """Draw a connected polyline; one dispatch per call."""
        pts = [(float(x), float(y)) for x, y in points]
        if len(pts) < 2:
            return
        xs = vnp.array(np.array([p[0] for p in pts], dtype=np.float32))
        ys = vnp.array(np.array([p[1] for p in pts], dtype=np.float32))
        n = len(pts)
        line_strip[(n - 1 + 63) // 64](
            self.fb, self.w, self.h, xs, ys, n, parse_color(color), int(width))

    def polyline(self, xs, ys, color: Color, width: int = 1):
        xs = np.asarray(xs, dtype=np.float32).ravel()
        ys = np.asarray(ys, dtype=np.float32).ravel()
        self.line(list(zip(xs.tolist(), ys.tolist())), color, width)

    def heatmap(self, data, x: int, y: int, w: int, h: int,
                cmap: Sequence[Color], vmin: float | None = None,
                vmax: float | None = None):
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError("heatmap expects a 2-D array")
        rows, cols = arr.shape
        cw = max(1, w // cols)
        ch = max(1, h // rows)
        lut = vnp.array(resolve_lut(cmap))
        lo = float(arr.min()) if vmin is None else float(vmin)
        hi = float(arr.max()) if vmax is None else float(vmax)
        flat = np.ascontiguousarray(arr.reshape(-1))
        buf = vnp.array(flat)
        heatmap_cells[(rows * cols + 63) // 64](
            self.fb, buf, lut, cols, rows, int(x), int(y), cw, ch,
            self.w, lo, hi)


    def strip_data(self, xs, ys, xmin: float, xmax: float, ymin: float, ymax: float,
                   x0: int, y0: int, w: int, h: int, color: Color, width: int = 1):
        """Map data directly to pixels in the kernel: no per-point Python loop."""
        xs = np.asarray(xs, dtype=np.float32).ravel()
        ys = np.asarray(ys, dtype=np.float32).ravel()
        n = min(len(xs), len(ys))
        if n < 2:
            return
        sx = w / (xmax - xmin + 1e-9)
        ox = x0 - xmin * sx
        sy = -h / (ymax - ymin + 1e-9)
        oy = y0 + h + ymin * h / (ymax - ymin + 1e-9)
        xb = vnp.array(xs[:n])
        yb = vnp.array(ys[:n])
        line_data[(n - 1 + 63) // 64](
            self.fb, self.w, self.h, xb, yb, n,
            sx, ox, sy, oy, parse_color(color), int(width))


    def density(self, xs, ys, x0: int, y0: int, w: int, h: int,
                cmap: Sequence[Color], log_scale: bool = True,
                x_range: Tuple[float, float] | None = None,
                y_range: Tuple[float, float] | None = None):
        """Aggregate points into a w x h density field, then colorize it.

        Two kernels: bin with atomics, shade through a 256-entry LUT.
        """
        xs = np.asarray(xs, dtype=np.float32).ravel()
        ys = np.asarray(ys, dtype=np.float32).ravel()
        n = min(len(xs), len(ys))
        if n == 0:
            return
        xmin, xmax = (float(xs[:n].min()), float(xs[:n].max())) if x_range is None else x_range
        ymin, ymax = (float(ys[:n].min()), float(ys[:n].max())) if y_range is None else y_range
        # map the data range onto [0, w-1] x [0, h-1] inclusive
        sx = (w - 1) / (xmax - xmin + 1e-9)
        ox = -xmin * sx
        sy = -(h - 1) / (ymax - ymin + 1e-9)
        oy = (h - 1) + ymin * (h - 1) / (ymax - ymin + 1e-9)

        counts = vnp.zeros((w * h,), dtype="uint32")
        xb = vnp.array(xs[:n])
        yb = vnp.array(ys[:n])
        bin_points[(n + 63) // 64](counts, xb, yb, n, sx, ox, sy, oy, w, h)

        peak = int(counts.to_numpy().max())
        lut = vnp.array(resolve_lut(cmap))
        vmax = float(max(1, peak))
        shade_counts[(w * h + 63) // 64](
            self.fb, counts, lut, w, h, int(x0), int(y0), self.w,
            vmax, 1 if log_scale else 0)
        return peak

    def stream(self, hist, start: int, count: int, x0: int, y0: int, w: int, h: int,
               color: Color, vmin: float, vmax: float, width: int = 1):
        """Plot a ring buffer that is already in VRAM; nothing is uploaded."""
        ring = int(np.prod(hist.shape)) if hasattr(hist, "shape") else len(hist)
        count = max(0, min(int(count), ring))
        if count < 2:
            return
        stream_plot[(count + 63) // 64](
            self.fb, hist, int(start) % ring, count, ring,
            int(x0), int(y0), int(w), int(h), self.w,
            float(vmin), float(vmax), parse_color(color), int(width))
    # -- export -----------------------------------------------------
    def to_numpy(self) -> np.ndarray:
        self.flush()
        raw = self.fb.to_numpy().reshape(self.h, self.w)
        rgba = np.empty((self.h, self.w, 4), dtype=np.uint8)
        rgba[..., 0] = (raw >> 16) & 0xFF
        rgba[..., 1] = (raw >> 8) & 0xFF
        rgba[..., 2] = raw & 0xFF
        rgba[..., 3] = 255
        return rgba

    def to_pil(self):
        from PIL import Image
        return Image.fromarray(self.to_numpy())

    def save(self, path: str):
        self.to_pil().save(path)
        return path

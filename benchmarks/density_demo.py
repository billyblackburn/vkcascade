"""Render a 1M-point Lorenz trajectory as a GPU density field."""
import numpy as np
from PIL import Image, ImageDraw

import vkgfx
import vkcolormaps as vkc


def lorenz(n=1_000_000, dt=0.004, seed=1):
    x, y, z = 0.1, 0.0, 20.0
    s, r, b = 10.0, 28.0, 8.0 / 3.0
    xs = np.empty(n, dtype=np.float32)
    ys = np.empty(n, dtype=np.float32)
    for i in range(n):
        xs[i] = x
        ys[i] = z
        x, y, z = (x + s * (y - x) * dt,
                   y + (x * (r - z) - y) * dt,
                   z + (x * y - b * z) * dt)
    return xs, ys


W, H = 1100, 620
xs, ys = lorenz()
canvas = vkgfx.Canvas(W, H, bg=0x05040A)
peak = canvas.density(xs, ys, 0, 0, W, H, vkc.get_lut_u32("fire"), log_scale=True)

img = canvas.to_pil()
d = ImageDraw.Draw(img)
d.text((16, 12), f"Lorenz attractor  |  {len(xs):,} points  |  Vulkan compute  |  peak {peak} hits/cell",
       fill="#F4EEE4")
img.save("/tmp/opencode/density_lorenz.png")
print("peak", peak, "-> /tmp/opencode/density_lorenz.png")

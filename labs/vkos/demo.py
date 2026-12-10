"""Boot vkOS at 1280x800 (Steam Deck) and capture screens."""
import time
from pathlib import Path

from PIL import Image

import gpuos
from gpuos import (
    GPUOS, BLACK, BLUE, GREEN, CYAN, RED, MAGENTA, BROWN, LGRAY,
    DGRAY, LBLUE, LGREEN, LCYAN, LRED, LMAGENTA, YELLOW, WHITE,
)

W, H, CELL = 1280, 800, 16
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

os_ = GPUOS(w=W, h=H, cell=CELL, fg=LGRAY, bg=BLACK)
COLS, ROWS = os_.cols, os_.rows
print(f"console: {W}x{H}, {CELL}px cells -> {COLS} cols x {ROWS} rows")

t_boot = time.perf_counter()

# ---------------------------------------------------------------- boot
os_.clear(BLACK)
os_.rect(0, 0, W, 40, BLUE)
os_.text_at("vkOS 0.1", 1, 1, WHITE, BLUE)
os_.text_at("KHRONOS INSIDE", COLS - 15, 1, LCYAN, BLUE)
os_.row = 3

os_.put("vkOS boot: Python AST -> SPIR-V -> Vulkan compute")
os_.put("")
os_.put("[ ok ] loading font8x8 public-domain glyph set", GREEN)
os_.put("[ ok ] allocating 1280x800x32 framebuffer in VRAM", GREEN)
os_.put("[ ok ] building a 16x16 byte-per-pixel glyph atlas", GREEN)
os_.put("[ ok ] compiling kernels with shaderc", GREEN)
os_.put("")
os_.put("  kernel            spir-v bytes", DGRAY)
for name, k in (("clear", gpuos.clear), ("fill_rect", gpuos.fill_rect),
                ("blit", gpuos.blit), ("shift_up", gpuos.shift_up),
                ("mandel", gpuos.mandel)):
    os_.put(f"  {name:<18}{len(k.spirv_bytes):>6}")
os_.put("")
os_.put(f"[ ok ] device: {gpuos.vnp.device_name()}", GREEN)
os_.put("[ ok ] one dispatch per text row, pixels never touch the host", GREEN)
os_.put("")
os_.put("Type 'help' for commands.", CYAN)

os_.rect(0, os_.row * CELL, CELL, CELL, LGRAY)
os_.flush()
os_.save(str(OUT / "01_boot.png"))
print(f"boot: {(time.perf_counter()-t_boot)*1e3:.0f} ms")

# ---------------------------------------------------------------- shell
os_.rect(0, os_.row * CELL, CELL, CELL, BLACK)
os_.prompt("> ")
os_.type("help", WHITE)
os_.newline()
for text, color in [
    ("  help      this list", LGRAY),
    ("  uname     what am I running on", LGRAY),
    ("  mem       buffers resident in VRAM", LGRAY),
    ("  mandel    mandelbrot, computed on the GPU", LGRAY),
    ("  panic     do not type this", LRED),
]:
    os_.put(text, color)

os_.put("")
os_.prompt("> ")
os_.type("uname", WHITE)
os_.newline()
os_.put(f"  vkOS 0.1 / Vulkan 1.4 / {gpuos.vnp.device_name()}", CYAN)
os_.put("  host process: keyboard + frame grabber only", DGRAY)
os_.put("")
os_.prompt("> ")
os_.type("mem", WHITE)
os_.newline()
os_.put(f"  framebuffer   {W*H*4/1024/1024:>8.2f} MB  resident", LGRAY)
os_.put(f"  glyph atlas   {os_.glyphs.size*4/1024:>8.2f} KB  resident", LGRAY)
os_.put(f"  palette       {os_.pal.size*4:>8} B   resident", LGRAY)
os_.put("")

# status line
os_.rect(0, (ROWS - 1) * CELL, W, CELL, BLUE)
os_.text_at("vkOS 0.1  |  1280x800  |  16 colours  |  everything resident",
            1, ROWS - 1, LCYAN, BLUE)
os_.text_at("READY", COLS - 6, ROWS - 1, WHITE, BLUE)
os_.flush()
os_.save(str(OUT / "02_shell.png"))


# ---------------------------------------------------------------- vkops
import numpy as np
import vknumbers as vnp

os_.put("")
os_.prompt("> ")
os_.type("bench")
os_.newline()
os_.put("  running the toolkit's kernels under the console ...", DGRAY)

rng = np.random.default_rng(0)
N = 4_000_000
host = rng.standard_normal(N).astype(np.float32)
x = vnp.array(host)
vnp.flush()
t0 = time.perf_counter()
vgpu_sum = float(np.asarray(vnp.sum(x).to_numpy()))
vnp.flush()
t1 = time.perf_counter()
os_.put(f"  sum {N//1_000_000}M f32        {(t1-t0)*1e3:6.2f} ms   -> {vgpu_sum:,.1f}")

n = 1024
a_host = rng.standard_normal((n, n)).astype(np.float32)
b_host = rng.standard_normal((n, n)).astype(np.float32)
a, b = vnp.array(a_host), vnp.array(b_host)
c = a @ b
vnp.flush()
t0 = time.perf_counter()
c = a @ b
vnp.flush()
t1 = time.perf_counter()
dt = t1 - t0
err = float(np.abs(c.to_numpy() - (a_host @ b_host)).max())
os_.put(f"  matmul {n}x{n}       {dt*1e3:6.2f} ms   {2*n**3/dt/1e9:,.0f} GFLOPS")
os_.put(f"  verified vs numpy    max |err| = {err:.2e}", GREEN)
os_.put("")
os_.put("  same device, same context, console still resident.", CYAN)
os_.flush()
os_.save(str(OUT / "03_vkops.png"))


# ---------------------------------------------------------------- notebook cell
os_.put("")
os_.prompt("> ")
os_.type("py vnp.ones(4_000_000).sum()")
os_.newline()
t0 = time.perf_counter()
total = float(np.asarray(vnp.ones((4_000_000,), dtype="float32").sum().to_numpy()))
vnp.flush()
t1 = time.perf_counter()
os_.put(f"  Out: {total:,.1f}", GREEN)
os_.put(f"  [cell ran in {(t1-t0)*1e3:.1f} ms; output drawn by blit]", DGRAY)
os_.put("")
os_.put("  A notebook cell is host Python; the answer is computed on", CYAN)
os_.put("  the GPU and printed here by a kernel. Same protocol,", CYAN)
os_.put("  different display surface.", CYAN)
os_.flush()
os_.save(str(OUT / "04_python.png"))

# ---------------------------------------------------------------- mandel
t0 = time.perf_counter()
os_.mandelbrot(-0.6, 0.0, 0.0027, iters=300, shift=3)
t1 = time.perf_counter()
os_.rect(0, 0, W, 40, BLACK)
os_.text_at("mandelbrot  |  1280x800  |  300 iterations  |  1 dispatch",
            1, 1, LGREEN, BLACK)
os_.text_at(f"{(t1-t0)*1e3:.1f} ms", COLS - 8, 1, YELLOW, BLACK)
os_.save(str(OUT / "05_mandel.png"))
print(f"mandel 1280x800: {(t1-t0)*1e3:.1f} ms")

# ---------------------------------------------------------------- zoom gif
cx, cy = -0.743643887037151, 0.13182590420533
scale = 0.0027
frames = []
for i in range(10):
    os_.mandelbrot(cx, cy, scale, iters=250, shift=i)
    os_.rect(0, 0, W, 40, BLACK)
    os_.text_at(f"zoom {i+1:02d}  scale {scale:.3e}", 1, 1, LCYAN, BLACK)
    frames.append(Image.fromarray(os_.frame()))
    scale *= 0.65
frames[0].save(str(OUT / "zoom.gif"), save_all=True, append_images=frames[1:],
               duration=110, loop=0, optimize=True)
print("wrote", OUT)

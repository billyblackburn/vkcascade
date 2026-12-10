# vkos — a console that lives in VRAM

The fun end of vkops: a 1280×800, 16-colour console where every pixel is a
Vulkan compute dispatch. Not a product, and not an OS in the TempleOS sense —
a demonstration that a framebuffer, a glyph atlas and a bytecode interpreter
can all live on the card.

## Files

| File | What it does |
|---|---|
| `gpuos.py` | Console, palette, 8×8 font atlas, kernels (`clear`, `fill_rect`, `blit`, `shift_up`, `mandel`, `plot_line`) |
| `shell_vm.py` | A bytecode VM whose PC, registers, cursor and halt flag are device buffers; one dispatch runs the boot script |
| `demo.py` | Boot + shell + Mandelbrot screenshots, saved to `out/` |
| `present.py` | Native window on a real Vulkan swapchain — copies the framebuffer straight into the swapchain image |
| `sdl_window.py` | Fallback window: SDL texture upload (one copy, no swapchain) |
| `stream.py` | Localhost MJPEG server, for viewing in a browser |

## Run

```bash
cd <repo>

# screenshots (no window needed)
PYTHONPATH=packages:labs/vkos pixi run python labs/vkos/demo.py

# the VM shell screenshot
PYTHONPATH=packages:labs/vkos pixi run python labs/vkos/shell_vm.py

# zero-copy window (requires a Wayland/X11 session)
PYTHONPATH=packages:labs/vkos pixi run python labs/vkos/present.py

# fallback window / browser stream
PYTHONPATH=packages:labs/vkos pixi run python labs/vkos/sdl_window.py
PYTHONPATH=packages:labs/vkos pixi run python labs/vkos/stream.py   # http://127.0.0.1:8765/
```

## What runs where

- **GPU:** framebuffer, glyph atlas, palette, console state, the Mandelbrot,
  the VM's program counter and registers, and in `present.py` the copy into the
  swapchain image.
- **Host:** dispatch loop, the text that gets printed, PNG capture, the MJPEG
  encoder, and — in `sdl_window.py` — one texture upload per frame.

The honest phrase is **GPU-resident, host-driven**: every pixel comes from a
compute dispatch, but the control loop is still Python.

## Measured (Steam Deck, RADV Vangogh)

| | |
|---|---|
| Mandelbrot 1280×800, 260 iters | ~2-3 ms per dispatch |
| Boot text | ~34 ms (one dispatch per row) |
| `frame()` on the old RGBA conversion | 18.6 ms |
| `frame()` as a zero-copy view | 3.1 ms |
| MJPEG stream | ~75 fps render, ~60 fps delivery |
| Swapchain present | no readback, no texture upload |

## Known issue

Process teardown after a swapchain run trips a glibc mutex assertion in the
runtime's atexit path. `present.py` calls `vkn_present_shutdown()` and then
`os._exit(0)`; the underlying ordering bug is still open.

Font: [font8x8](https://github.com/dhepper/font8x8) by Daniel Hepper (public
domain), based on the IBM VGA 8×8 set.

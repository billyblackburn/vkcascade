# vkos — a console that lives in VRAM

A VRAM-first hobby console: text cells, a glyph font, a ring of history, a
filesystem, and a per-pixel bytecode machine all live on the card. Built on
Vulkan compute through vkops — no graphics pipeline, no CUDA.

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
| `vkterm.py` | Cells, 1 KB font, ring scrollback, device line editor |
| `vkfs.py` | VRAM filesystem: 32 inodes, 1 MB slab, device-side cat |
| `slots.py` | Named tensor slots with a device-side table |
| `ring.py` | Host-visible dispatch ring the GPU writes into |
| `simdvm.py` | Path B: a per-pixel bytecode VM (12 opcodes, 4-deep stack) |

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

## The shell (`present.py`)

`present.py` opens on a GPU shell. Type a command, press Enter; Esc returns from
a visual mode.

| Command | Action |
|---|---|
| `help` | List commands |
| `help <command>` | Explain one command (`help matmul`, `help dot`) |
| `clear` | Clear the screen |
| `mandel` | Animated Mandelbrot |
| `matmul M K N` | Arbitrary vkops matmul (default 512×512), timed, with `C[0,:4]` and `sum(C)` |
| `dot` | Fixed 2×2 example: `[[1,2],[3,4]] @ [[5,6],[7,8]]` |
| `gram` | Heatmap of the last result (dark = min, bright = max) |
| `bench` | Time a 512×512 matmul |
| `sum` | Time a 4M-element reduction |
| `fps` | Current frame rate |
| `telemetry` | Toggle the frame-time chart |
| `reset` | Reset the Mandelbrot view |
| `slot NAME` | Register the last matmul as a named tensor slot |
| `slots` | List tensor slots |
| `inspect NAME` | Show a slot full screen |
| `enqueue NAME` | Queue an inspect request from the GPU |
| `reload` | Hot-compile a generated shader and swap it in |
| `pane` | Split the terminal with a live slot view |
| `edit NAME` | Full-screen editor; arrows, Enter, Backspace, Esc saves |
| `quit` | Exit |

In the Mandelbrot view: **wheel** zooms, **drag** pans, **Esc** returns.
In the shell: **PageUp/PageDown** scroll history; `VKOS_SCROLL=n` scripts it.

Environment: `VKOS_SECONDS=n` runs for n seconds and prints the frame rate;
`VKOS_CMD="bench;fps"` runs commands at startup; `VKOS_SNAPSHOT=path.png` saves
the last frame; `--gram` opens in the matrix view.

The window is resizable: a size change reallocates the console at the new
pixel size and recreates the swapchain, so the framebuffer and the image always
share an extent. `VKOS_SECONDS=n` runs for n seconds and prints the frame rate.

The `g` view never reads the matrix back: `vnp.min`/`vnp.max` return device
scalars, and `shade_scaled` maps the matrix into the framebuffer on the card.

## VRAM text mode (`VKOS_TERM=1`)

Instead of blitting glyphs per string, the shell composes one `uint32` per
character cell (glyph, fg, bg, cursor flag) and a single-pass compositor turns
cells + a 1 KB bit-packed font into pixels. Measured with `term_bench.py`:

| | |
|---|---|
| full redraw, per-row glyph blits | 8.34 ms |
| full redraw, cells + compositor | **0.91 ms** (9.2×) |
| compositor 1280×800 | 0.57 ms |
| pixel scroll vs one cell row | 0.31 ms vs 0.20 ms |

History lives in a **256-row cell ring**; the title, prompt and footer are fixed
rows, and the compositor maps the three regions in one pass. `PageUp`/`PageDown`
move the view without touching a pixel of text.

With `VKOS_TERM=1` the **line editor also runs on the card**: SDL keystrokes are
queued as events, `term_input` appends/backspaces characters and moves the
cursor inside the cells buffer, and Enter sets a ready flag. The host reads back
only the finished 80-byte command and executes it.

Numbers from device tensors are formatted **on the card**: `term_fmt` writes
integers and fixed-point floats straight into cells, and `extract` copies a
single element into its own buffer. `matmul` therefore prints `C[0,:4]` and
`sum(C)` without reading them back.

The compositor is one dispatch per frame. Command parsing still happens on the
host — that part is deliberately deferred: a single-lane parser is the slowest,
hardest-to-debug piece of the plan, and it would not improve the measured costs.

Events land in a **`HOST_VISIBLE | HOST_COHERENT` ring** allocated with
`vkn_buf_alloc_host`; the GPU reads them directly, so there is no per-frame
upload. The ring is mapped straight into a NumPy view on the host side.

## vkfs (VRAM filesystem)

A 1 MB device buffer holds a 32-entry inode table and a byte slab. Files live
in VRAM; `cat` copies bytes from the slab straight into terminal cells with a
kernel, so the content is never read back.

```
> write notes.txt hello from vram
> ls
  notes.txt                 15 B
> cat notes.txt
hello from vram
> rm notes.txt
```

`cat` wraps across rows and honours newlines. `save`/`load` snapshot the whole
buffer to `out/vkfs.npz`; the inode table is scanned on the host for `ls`.

## Beyond graphics

The VM is not graphics-specific: lanes are elements and `x`/`y` are just
normalised lane coordinates. `TOUT` writes per-lane results into a tensor slot,
and other kernels handle the cross-lane part. `pi` runs a 512×512 grid
quadrature in the VM, writes 0/1 per lane, sums it with vknumbers and prints:

```
> pi
  pi ~ 3.1411   (grid 512x512, 205,857 inside)
```

What the VM still cannot do on its own: reductions, atomics or shuffles (those
are separate kernels), dynamic indexing beyond scratch, and pointer-based
memory. Those are ISA additions, not a different design.

## The language (`.vkos`)

An infix language compiles to the VM's bytecode: `let`, assignment, `if/else`
(including `else if`), `while`, `fn` definitions with `return`, `store`, the
stdlib (`sin/cos/abs/sqrt/fract`, `min/max/clamp/mix`), and `tensor(i)` to read
the active slot, with `x`, `y`, `t` as built-ins. Variables live in per-pixel
scratch; `fn` calls use the VM's `CALL`/`RET` and get their own slot prefix.

```
fn wave(a) { return sin(a) * 0.5; }
out clamp(wave(x * 12.0 + t), -0.4, 0.4) + 0.5;
```

Eight return addresses are allowed; a ninth call halts the lane rather than
corrupting the stack. `store expr;` writes each lane's value into a results
tensor; the host reduces it with vknumbers. Summing `x * 2` over 512×256 lanes gives 130,816, exactly
`height × (width - 1)`.

```
# Julia orbit trap, in vkos
let cx = -0.8;
let cy = 0.156;
let zx = x * 3.0 - 1.5;
let zy = y * 3.0 - 1.5;
let i = 0.0;

while (i < 64.0) {
  let xt = zx * zx - zy * zy + cx;
  zy = 2.0 * zx * zy + cy;
  zx = xt;
  i = i + 1.0;
  if (zx * zx + zy * zy > 4.0) {
    i = 64.0;
  }
}

out i * 0.02 + zx * 0.1;
```

```
> lang julia.vkos
```

`gram.vkos` shows the data-reading side:

```
let v = tensor(x * 200000.0);
if (v > 100.0) { out 1.0; }
else if (v > 10.0) { out 0.66; }
else { out 0.25 + y * 0.5; }
```

That program is 69 bytecode instructions and runs at ~28 fps at 1280×800;
the lighter plasma holds 60. `plasma.vm`, `loop.vm`, `tensor.vm` and
`julia.vkos` are seeded in vkfs.

## Path B: the per-pixel bytecode VM

`vm` runs a program where **every pixel interprets the same bytecode**. The
program is an int32 buffer in VRAM; no SPIR-V is compiled per program. Twenty-eight opcodes including branches (`JMP/JZ/JNZ`), comparisons
(`LT/GT/EQ`), calls (`CALL/RET` with an eight-deep return stack), scratch
memory (`LOAD/STORE`, sixteen floats per pixel) and `TLOAD`, which reads the
current tensor slot. The assembler turns `IF/ELSE/END` into forward jumps, so
structured programs stay uniform when they can. The core is hand-written GLSL
(`vmglsl.py`): a 16-deep local stack with dynamic indexing, compiled once
through shaderc and dispatched via `vknumbers.spirv`. Dynamic indexing spills
the stack to private memory, so the GLSL core runs the plasma at **2.7 ms**
per 1280×800 frame versus 1.2 ms for the older register-based kernel — the
trade for a deeper stack and simpler semantics. Each thread has its own program counter,
so divergent loops are correct — and pay for their divergence. A step budget
(default 512) stops runaway programs. A NumPy reference interpreter
(`ref_run`) matches the GPU on a loop whose trip count depends on `x`.

Programs are text in vkfs (`plasma.vm`, `loop.vm`), assembled on load:

```
> vmrun plasma.vm
```

- 28-instruction plasma program: **1.2 ms per 1280×800 frame**
- No branches, loops, memory reads or uniforms beyond x, y and phase
- Output is a cosine palette of the top of stack

## Repo kernels in the shell

| Command | What runs |
|---|---|
| `matmul M K N` | vknumbers matmul |
| `chol` | vknumbers.linalg Cholesky, 256×256, shaded |
| `pagerank` | vkgraph fused PageRank, 20k nodes |
| `sum` | 4M-element reduction |
| `vmrun FILE` | the per-pixel bytecode VM |

Measured in-OS: Cholesky 256² renders its factor; PageRank on 20k nodes takes
~22 ms.

## Editor

`edit <file>` opens a full-screen editor over the terminal ring. The text never
lives in a host string: `edit_key` shifts cells for insert and delete, the
compositor inverts the cursor cell, and a resize copies the ring device to
device. `Esc` runs `fs_save_cells`, which writes the rows into the vkfs slab
without a readback — the edit buffer never touches the host.

## Tensor slots, dispatch ring, panes, hot reload

- **TensorSlot** — a named registry with a device-side table (name, kind,
  shape). `slot demo` captures the last matmul; `inspect demo` shades it.
- **Dispatch ring** — a `HOST_VISIBLE` ring the GPU writes into. `enqueue demo`
  has a kernel push `{pkg, fn, slot}`; the host drains it and dispatches the
  matching pre-compiled pipeline. The GPU cannot submit work itself, so the
  host remains the submitter.
- **Panes** — `pane` narrows the terminal to 58% and draws a live slot heatmap
  in the remaining area; the compositor only writes the left pane.
- **Path A** — a `shader.py` kernel source lives in vkfs and is seeded at
  startup. `append shader.py ...` edits it line by line, `compile shader.py`
  reads it **from VRAM**, compiles to SPIR-V on the host and swaps the pipeline.
  There is no full-screen editor yet; editing is line-oriented.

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

## Teardown order

Destroy the window (and its Wayland surface), free the buffers, shut the
Vulkan device down, and only then call `SDL_Quit()`. Closing the display first
leaves Mesa with a dead Wayland connection during device teardown and trips a
glibc thread-priority assertion. `present.py` and `sdl_window.py` follow that
order; no `os._exit` is needed.

Font: [font8x8](https://github.com/dhepper/font8x8) by Daniel Hepper (public
domain), based on the IBM VGA 8×8 set.

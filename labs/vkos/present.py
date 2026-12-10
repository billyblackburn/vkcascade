"""vkOS on a real Vulkan swapchain, with an interactive GPU shell.

Typed commands run on the host and draw through the same compute kernels; the
frames never leave the card. Resizing rebuilds the console and the swapchain.
"""
import ctypes
import math
import os
import sys
import time

import numpy as np
import vkgraph

import vknumbers as vnp
from vknumbers import _backend as B

from gpuos import GPUOS, BLACK, BLUE, GREEN, CYAN, LCYAN, LGRAY, DGRAY, LGREEN, WHITE
from vkterm import VKTerm, extract
from vkfs import VKFS
from slots import Slots
from ring import Ring
from simdvm import ShaderVM, assemble_text, plasma_text, plasma_program
from vmglsl import GLSLVM
from lang import compile_source

USE_TERM = os.environ.get("VKOS_TERM") == "1"
USE_INPUT = USE_TERM

CELL, BAR, FOOT = 16, 40, 32

SDL_WINDOWPOS_CENTERED = 0x2FFF0000
SDL_WINDOW_SHOWN = 0x4
SDL_WINDOW_RESIZABLE = 0x20
SDL_WINDOW_VULKAN = 0x10000000
SDL_INIT_VIDEO = 0x20
SDL_QUIT = 0x100
SDL_WINDOWEVENT = 0x200
SDL_WINDOWEVENT_RESIZED = 5
SDL_WINDOWEVENT_SIZE_CHANGED = 6
SDL_KEYDOWN = 0x300
SDL_TEXTINPUT = 0x303
SDLK_ESCAPE, SDLK_RETURN, SDLK_BACKSPACE = 27, 13, 8
SDLK_PAGEUP, SDLK_PAGEDOWN = 0x4000004B, 0x4000004E
SDL_MOUSEMOTION = 0x400
SDL_MOUSEBUTTONDOWN = 0x401
SDL_MOUSEBUTTONUP = 0x402
SDL_MOUSEWHEEL = 0x403

L = B.lib()
L.vkn_present_instance.restype = ctypes.c_uint64
L.vkn_present_init.argtypes = [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32]
L.vkn_present_init.restype = ctypes.c_int
L.vkn_present_frame.argtypes = [ctypes.c_uint64]
L.vkn_present_frame.restype = ctypes.c_int
L.vkn_present_recreate.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
L.vkn_present_recreate.restype = ctypes.c_int
L.vkn_present_shutdown.restype = None
L.vkn_present_format.restype = ctypes.c_uint32
L.vkn_present_error.restype = ctypes.c_char_p
L.vkn_buf_vk_handle.argtypes = [ctypes.c_void_p]
L.vkn_buf_vk_handle.restype = ctypes.c_uint64
L.vkn_shutdown.restype = None

sdl = ctypes.CDLL("libSDL2-2.0.so.0")
sdl.SDL_Init.argtypes = [ctypes.c_uint32]
sdl.SDL_CreateWindow.restype = ctypes.c_void_p
sdl.SDL_CreateWindow.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_uint32]
sdl.SDL_Vulkan_CreateSurface.argtypes = [ctypes.c_void_p, ctypes.c_uint64,
                                         ctypes.POINTER(ctypes.c_uint64)]
sdl.SDL_Vulkan_CreateSurface.restype = ctypes.c_int
sdl.SDL_Vulkan_GetDrawableSize.argtypes = [ctypes.c_void_p,
                                           ctypes.POINTER(ctypes.c_int),
                                           ctypes.POINTER(ctypes.c_int)]
sdl.SDL_SetWindowMinimumSize.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
sdl.SDL_SetWindowSize.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
sdl.SDL_StartTextInput.argtypes = [ctypes.c_void_p]
sdl.SDL_DestroyWindow.argtypes = [ctypes.c_void_p]
sdl.SDL_Quit.argtypes = []


def drawable_size():
    w = ctypes.c_int()
    h = ctypes.c_int()
    sdl.SDL_Vulkan_GetDrawableSize(win, ctypes.byref(w), ctypes.byref(h))
    return max(640, w.value), max(400, h.value)


sdl.SDL_Init(SDL_INIT_VIDEO)
W, H = 1280, 800
win = sdl.SDL_CreateWindow(b"vkOS - shell", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                           W, H, SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_VULKAN)
if not win:
    raise SystemExit("SDL_CreateWindow failed")
sdl.SDL_SetWindowMinimumSize(win, 640, 400)
sdl.SDL_StartTextInput(win)

os_ = GPUOS(w=W, h=H, cell=CELL)
def new_term(width, height, old=None):
    t = VKTerm(width, height, scale=2,
               pane_w=int(width * 0.58) if pane_on else width)
    if old is not None:
        t.copy_from(old)
        return t
    for line in history:
        if isinstance(line, tuple):
            fs.cat_into(t, line[1])
        else:
            t.append(line, LGRAY)
    for idx, vals, dec in overlay:
        for j, v in enumerate(vals):
            t.number(idx % 256, 11 + j * 9, 8, v, dec, WHITE)
    return t
fs = VKFS()
slots = Slots()
ring = Ring()
PI_SRC = '''
PUSHX
PUSHI 0.5
SUB
DUP
MUL
PUSHY
PUSHI 0.5
SUB
DUP
MUL
ADD
PUSHI 0.25
LT
TOUT
'''
shader_mod = None
_pw, _pc = plasma_program()
vm_shader = GLSLVM(_pw, _pc)
vm_results = None
edit = {"file": None, "lines": [], "row": 0, "col": 0, "first": 0}
handle = L.vkn_buf_vk_handle(os_.fb._buf.ptr)

GW = GH = 512
GLABEL = "512x512"
_freq = np.linspace(1.0, 40.0, GW, dtype=np.float32)
_t = np.linspace(0.0, 2.0 * np.pi, GW, dtype=np.float32)
_a = vnp.array(np.sin(np.outer(_freq, _t)).astype(np.float32))
GRAM = _a @ _a.T
vnp.flush()

_bufs = {}


def bench_matmul(n=512):
    if "a" not in _bufs:
        rng = np.random.default_rng(0)
        _bufs["a"] = vnp.array(rng.standard_normal((n, n)).astype(np.float32))
        _bufs["b"] = vnp.array(rng.standard_normal((n, n)).astype(np.float32))
    t0 = time.perf_counter()
    _bufs["c"] = _bufs["a"] @ _bufs["b"]
    vnp.flush()
    return (time.perf_counter() - t0) * 1e3


def bench_sum(n=4_000_000):
    if "x" not in _bufs:
        _bufs["x"] = vnp.ones((n,), dtype="float32")
    t0 = time.perf_counter()
    _bufs["s"] = vnp.sum(_bufs["x"])
    vnp.flush()
    return (time.perf_counter() - t0) * 1e3


mode = "gram" if "--gram" in sys.argv else "shell"
log = ["vkOS 0.1  -  type 'help'", ""]
cmdline = ""
dirty = True
pending_input = []
history = []
pane_on = os.environ.get("VKOS_PANE") == "1"
overlay = []

if USE_TERM:
    term = new_term(W, H)
m_cx, m_cy, m_scale = -0.6, 0.0, 0.0035
dragging = False
telemetry = False
CHART_H = 140
frame_times = []


def chrome(title, footer, right=""):
    os_.rect(0, 0, W, BAR, BLUE)
    os_.text_at("vkOS 0.1", 1, 1, WHITE, BLUE)
    os_.text_at(title, 12, 1, LCYAN, BLUE)
    os_.rect(0, H - FOOT, W, FOOT, BLUE)
    os_.text_at(footer, 1, os_.rows - 2, WHITE, BLUE)
    if right:
        os_.text_at(right, os_.cols - len(right) - 1, os_.rows - 2, LCYAN, BLUE)


def emit(text: str, fg: int = LGRAY):
    history.append(text)
    del history[:-512]
    if USE_TERM:
        return term.append(text, fg)
    log.append(text)
    return len(log) - 1


def emit_lines(lines):
    for line in lines:
        emit(line)


def draw_shell():
    global dirty
    if USE_TERM:
        term.fixed(0, " vkOS 0.1   GPU SHELL  |  RING SCROLLBACK".ljust(term.cols),
                   WHITE, BLUE)
        term.fixed(1, "> " + ("" if USE_INPUT else cmdline), WHITE, BLACK,
                   cursor=(-1 if USE_INPUT else 2 + len(cmdline)))
        term.fixed(2, "enter: run   esc: visual   pgup/pgdn: history".ljust(term.cols),
                   WHITE, BLUE)
        term.composite(os_.fb)
        if pane_on:
            os_.rect(term.pw, 0, 1, H, DGRAY)
            os_.shade(GRAM, term.pw + 1, 0, W - term.pw - 1, H, GW, GH)
        os_.flush()
        dirty = False
        return
    os_.clear(BLACK)
    chrome("GPU SHELL  |  ZERO-COPY FRAMES", "enter: run   esc: visual   type quit")
    os_.row = 3
    for line in log[-(os_.rows - (16 if telemetry else 7)):]:
        os_.put(line)
    os_.text_at("> " + cmdline, 0, os_.row, WHITE, BLACK)
    os_.flush()
    dirty = False


def edit_open(name):
    if fs.find(name) is None:
        return False
    edit["file"] = name
    edit["first"] = term.head
    fs.cat_into(term, name)
    edit["n"] = max(1, term.head - edit["first"])
    term.reset_cursor(0, 0)
    r, c = term.cursor_state()
    term.cursor = (edit["first"] + r, c)
    return True


def edit_render():
    r, c = term.cursor_state()
    term.cursor = (edit["first"] + r, c)
    term.fixed(0, f" EDIT {edit['file']} ".ljust(term.cols), WHITE, BLUE)
    term.fixed(1, f" line {r + 1}/{edit['n']}   col {c} ".ljust(term.cols), WHITE, BLUE)
    term.fixed(2, " esc: save+quit   arrows: move   enter: next line".ljust(term.cols),
               LCYAN, BLUE)
    term.composite(os_.fb)
    os_.flush()


def edit_save():
    global mode
    ok = fs.save_cells(term, edit["file"], edit["first"], edit["n"])
    term.head = edit["first"] + edit["n"]
    term.cursor = (-1, -1)
    mode = "shell"
    emit(f"  saved {edit['file']}" if ok else "  save failed")


def draw_gram():
    os_.shade(GRAM, 0, BAR, W, H - BAR - FOOT, GW, GH)
    chrome(f"{GLABEL}  |  SHADED FROM VRAM",
           "esc: shell   m: mandelbrot", "no readback")
    os_.flush()


def draw_mandel(t):
    os_.mandelbrot(m_cx, m_cy, m_scale, iters=260, shift=int(t * 10) % 16)
    chrome("MANDELBROT  |  ZERO-COPY PRESENT",
           "wheel: zoom   drag: pan   esc: shell", "no readback")
    os_.flush()


def draw_chart():
    if not telemetry or len(frame_times) < 2:
        return
    y0 = H - FOOT - CHART_H
    os_.rect(0, y0, W, CHART_H, BLACK)
    os_.rect(0, y0, W, 1, DGRAY)
    data = np.array(frame_times[-240:], dtype=np.float32)
    hi = max(1.0, float(data.max()))
    os_.plot(data / hi, 8, y0 + 4, W - 16, CHART_H - 8, LGREEN)


HELP = {
    "matmul": [
        "matmul M K N  multiplies A (MxK) by B (KxN) on the GPU.",
        "  One number means square: 'matmul 4' is two random 4x4 matrices.",
        "  Inputs are random (seed 0); the command does not read any file.",
        "  C[i,j] = sum over k of A[i,k]*B[k,j].",
        "  Prints: shape, time, C[0,:4] (first row), sum(C).",
        "  Use 'dot' for a fixed 2x2 example with an exact answer.",
    ],
    "dot": [
        "dot multiplies two fixed 2x2 matrices on the GPU and prints all four",
        "  entries, so you can check the arithmetic by hand:",
        "  [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]].",
    ],
    "gram": [
        "gram shades the last matmul result as a heatmap (dark = min, bright = max).",
        "  Random matrices look like noise; a structured matrix shows structure.",
    ],
}



def _inspect(name, arr, rows, cols):
    global GRAM, GW, GH, GLABEL, mode
    GRAM, GW, GH, GLABEL = arr, cols, rows, name
    mode = "gram"
    draw_gram()


SHADER_SRC = """import vknumbers as vnp
from vknumbers import global_id_x
@vnp.kernel(local_size=(64, 1, 1))
def fill(fb: "uint32_buf", w: int, h: int, phase: int):
    i = global_id_x()
    if i < w * h:
        x = i % w
        y = i // w
        v = ((x >> 4) + (y >> 4) + phase + __SEED__) & 3
        c = (uint32(255) << 24) | (uint32(16) << 16) | (uint32(16) << 8) | uint32(16)
        if v == 0:
            c = (uint32(255) << 24) | (uint32(48) << 16) | (uint32(16) << 8) | uint32(64)
        elif v == 1:
            c = (uint32(255) << 24) | (uint32(64) << 16) | (uint32(48) << 8) | uint32(16)
        elif v == 2:
            c = (uint32(255) << 24) | (uint32(16) << 16) | (uint32(32) << 8) | uint32(48)
        fb[i] = c
"""


def read_fs_text(name: str):
    e = fs.find(name)
    if e is None:
        return None
    nwords = (e["size"] + 3) // 4
    raw = fs.fs[e["off"]: e["off"] + nwords].to_numpy().tobytes()[: e["size"]]
    return raw.decode("ascii", "replace")


def _compile_fs(name: str):
    global shader_mod, mode
    import importlib.util
    src = read_fs_text(name)
    if src is None:
        raise FileNotFoundError(name)
    seed = int(time.time()) % 97
    src = src.replace("__SEED__", str(seed))
    path = f"/tmp/vkos_compiled_{seed}.py"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(src)
    spec = importlib.util.spec_from_file_location(f"vkos_compiled_{seed}", path)
    mod = importlib.util.module_from_spec(spec)
    t0 = time.perf_counter()
    spec.loader.exec_module(mod)
    ms = (time.perf_counter() - t0) * 1e3
    shader_mod = mod
    mode = "shader"
    mod.fill[(W * H + 63) // 64](os_.fb, W, H, 0)
    os_.flush()
    return ms


def _reload_shader():
    global shader_mod, mode
    import importlib.util
    seed = int(time.time()) % 97
    path = f"/tmp/vkos_shader_{seed}.py"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(SHADER_SRC.replace("__SEED__", str(seed)))
    spec = importlib.util.spec_from_file_location(f"vkos_shader_{seed}", path)
    mod = importlib.util.module_from_spec(spec)
    t0 = time.perf_counter()
    spec.loader.exec_module(mod)
    ms = (time.perf_counter() - t0) * 1e3
    shader_mod = mod
    mode = "shader"
    mod.fill[(W * H + 63) // 64](os_.fb, W, H, 0)
    os_.flush()
    return ms


def run_command(cmd):
    global mode, running, dirty, log, telemetry, m_cx, m_cy, m_scale, GRAM, GW, GH, GLABEL, pane_on, term, vm_shader, vm_results
    cmd = cmd.strip()
    if not cmd:
        return
    emit("> " + cmd)
    parts = cmd.split()
    name = parts[0].lower()
    if name == "help" and len(parts) > 1 and parts[1].lower() in HELP:
        emit_lines(["  " + line for line in HELP[parts[1].lower()]])
    elif name == "help":
        emit_lines([
            "  help          this list",
            "  clear         clear the screen",
            "  mandel        animated mandelbrot",
            "  matmul M K N  random A(MxK) @ B(KxN) on the GPU; 'help matmul'",
            "  dot           a fixed 2x2 example with an exact answer",
            "  gram          heatmap of the last result (dark=min, bright=max)",
            "  bench         time a 512x512 matmul",
            "  sum           time a 4M-element reduction",
            "  fps           current frame rate",
            "  telemetry     toggle the frame-time chart",
            "  reset         reset the mandelbrot view",
            "  write N T     store text T in vkfs as file N",
            "  ls            list vkfs",
            "  cat N         print a vkfs file",
            "  rm N          delete a vkfs file",
            "  slot NAME     register the last matmul as NAME",
            "  slots         list tensor slots",
            "  inspect NAME  view a slot full screen",
            "  enqueue NAME  queue an inspect request from the GPU",
            "  reload        hot-compile a shader and run it",
            "  vm            run the built-in per-pixel VM program",
            "  vmrun N       assemble and run bytecode from vkfs",
            "  lang N        compile and run a .vkos program from vkfs",
            "  pi            monte-carlo pi with the VM as a compute engine",
            "  chol          GPU Cholesky of a 256x256 matrix, shaded",
            "  pagerank      fused PageRank on a 20k-node graph",
            "  pane          toggle the terminal/slot split",
            "  append N T    append a line of text to a vkfs file",
            "  compile N     compile a kernel source file from vkfs",
            "  save / load   snapshot or restore vkfs",
            "  edit N        full-screen editor (esc saves)",
            "  quit          exit",
        ])
    elif name == "clear":
        log.clear()
        history.clear()
        overlay.clear()
        if USE_TERM:
            term.clear()
            emit("vkOS 0.1  -  type 'help'")
        overlay.clear()
    elif name == "mandel":
        mode = "mandel"
    elif name == "write":
        if len(parts) < 3:
            emit("  usage: write <name> <text>")
        else:
            ok = fs.write(parts[1], " ".join(parts[2:]))
            emit(f"  wrote {parts[1]}" if ok else "  vkfs: no free inode or slab full")
    elif name == "ls":
        entries = fs.table()
        if not entries:
            emit("  (empty)")
        for e in entries:
            emit(f"  {e['name']:<24}{e['size']:>7} B")
    elif name == "cat":
        if len(parts) < 2:
            emit("  usage: cat <name>")
        elif fs.find(parts[1]) is None:
            emit(f"  no such file: {parts[1]}")
        elif USE_TERM:
            fs.cat_into(term, parts[1])
            history.append(("cat", parts[1]))
        else:
            e = fs.find(parts[1])
            nwords = (e["size"] + 3) // 4
            raw = fs.fs[e["off"]: e["off"] + nwords].to_numpy().tobytes()[: e["size"]]
            emit("  " + raw.decode("ascii", "replace"))
    elif name == "rm":
        if len(parts) < 2 or not fs.rm(parts[1]):
            emit(f"  no such file: {parts[1] if len(parts) > 1 else ''}")
        else:
            emit(f"  removed {parts[1]}")
    elif name == "slot":
        if len(parts) < 2:
            emit("  usage: slot <name>")
        elif not slots.add(parts[1], GRAM):
            emit("  no free slot")
        else:
            emit(f"  registered {parts[1]}  {GW}x{GH}")
    elif name == "slots":
        rows = slots.table()
        if not rows:
            emit("  (no slots)")
        for e in rows:
            emit(f"  [{e['idx']}] {e['name']:<16}{e['cols']}x{e['rows']}")
    elif name == "inspect":
        if len(parts) < 2:
            emit("  usage: inspect <name>")
        else:
            entry = slots.get(parts[1])
            if entry is None:
                emit(f"  no such slot: {parts[1]}")
            else:
                _inspect(entry["name"], entry["arr"], entry["rows"], entry["cols"])
    elif name == "enqueue":
        if len(parts) < 2 or slots.get(parts[1]) is None:
            emit("  usage: enqueue <slot>")
        else:
            e = slots.get(parts[1])
            idx = next(k for k, v in slots.items.items() if v is e)
            ring.push(1, 1, idx)
            emit(f"  queued inspect {parts[1]} from the GPU")
    elif name == "append":
        if len(parts) < 3:
            emit("  usage: append <file> <text>")
        else:
            old = read_fs_text(parts[1]) or ""
            fs.rm(parts[1])
            ok = fs.write(parts[1], (old + "\n" + " ".join(parts[2:])).strip("\n"))
            emit(f"  appended to {parts[1]}" if ok else "  append failed")
    elif name == "edit":
        if len(parts) < 2:
            emit("  usage: edit <file>")
        elif USE_TERM and edit_open(parts[1]):
            mode = "edit"
        else:
            emit(f"  cannot edit: {parts[1]}")
    elif name == "compile":
        target = parts[1] if len(parts) > 1 else "shader.py"
        try:
            ms = _compile_fs(target)
            emit(f"  compiled {target} from VRAM in {ms:.1f} ms")
        except Exception as exc:
            emit(f"  compile failed: {exc}")
    elif name == "save":
        fs.save("/home/deck/.cache/vk/work/vkcascade/labs/vkos/out/vkfs.npz")
        emit("  saved vkfs")
    elif name == "load":
        ok = fs.load("/home/deck/.cache/vk/work/vkcascade/labs/vkos/out/vkfs.npz")
        emit("  loaded vkfs" if ok else "  no snapshot")
    elif name == "vm":
        mode = "vm"
    elif name == "pi":
        side = 512
        n = side * side
        words, consts = assemble_text(PI_SRC)
        vm = GLSLVM(words, consts)
        res = vnp.zeros((n,), dtype="float32")
        dummy = vnp.zeros((1,), dtype="uint32")
        vm.run(dummy, side, side, 0.0, tensor=res, tensor_n=n)
        total = float(np.asarray(vnp.sum(res).to_numpy()))
        emit(f"  pi ~ {4.0 * total / n:.4f}   (grid {side}x{side}, {int(total):,} inside)")
    elif name == "lang":
        target = parts[1] if len(parts) > 1 else "julia.vkos"
        src = read_fs_text(target)
        if src is None:
            emit(f"  no such file: {target}")
        else:
            try:
                words, consts = compile_source(src)
                vm_shader = GLSLVM(words, consts)
                mode = "vm"
                if any(int(words[k]) == 28 for k in range(0, len(words), 4)):
                    n = W * H
                    vm_results = vnp.zeros((n,), dtype="float32")
                    dummy = vnp.zeros((1,), dtype="uint32")
                    vm_shader.run(dummy, W, H, 0.0, tensor=GRAM, tensor_n=GW * GH,
                                  results=vm_results, results_n=n)
                    vnp.flush()
                    total = float(np.asarray(vnp.sum(vm_results).to_numpy()))
                    emit(f"  store: sum {total:,.1f} over {n:,} lanes")
                else:
                    vm_results = None
            except Exception as exc:
                emit(f"  compile failed: {exc}")
    elif name == "vmrun":
        target = parts[1] if len(parts) > 1 else "plasma.vm"
        src = read_fs_text(target)
        if src is None:
            emit(f"  no such file: {target}")
        else:
            try:
                words, consts = assemble_text(src)
                vm_shader = GLSLVM(words, consts)
                mode = "vm"
            except Exception as exc:
                emit(f"  assemble failed: {exc}")
    elif name == "chol":
        n = 256
        rng = np.random.default_rng(0)
        B = rng.standard_normal((n, n)).astype(np.float32)
        A = (B @ B.T + np.eye(n, dtype=np.float32) * n).astype(np.float32)
        a = vnp.array(A)
        t0c = time.perf_counter()
        L = vnp.linalg.cholesky(a)
        vnp.flush()
        ms = (time.perf_counter() - t0c) * 1e3
        GRAM, GW, GH = L, n, n
        GLABEL = "cholesky 256"
        mode = "gram"
        draw_gram()
        emit(f"  cholesky 256x256: {ms:.2f} ms")
    elif name == "pagerank":
        n = 20000
        edges = [(i, (i + 1) % n) for i in range(n)]
        edges += [(i, (i * 7 + 3) % n) for i in range(n)]
        g = vkgraph.Graph(n, edges, directed=True)
        t0p = time.perf_counter()
        ranks = g.pagerank()
        vnp.flush()
        ms = (time.perf_counter() - t0p) * 1e3
        emit(f"  pagerank {n} nodes: {ms:.1f} ms")
    elif name == "pane":
        pane_on = not pane_on
        if USE_TERM:
            term = new_term(W, H, old=term)
        emit("  pane " + ("on" if pane_on else "off"))
    elif name == "reload":
        try:
            ms = _reload_shader()
            emit(f"  compiled + swapped shader in {ms:.1f} ms")
        except Exception as exc:
            emit(f"  shader compile failed: {exc}")
    elif name == "gram":
        mode = "gram"
        draw_gram()
        return
    elif name == "dot":
        a = vnp.array(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        b = vnp.array(np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32))
        c = (a @ b).to_numpy()
        emit("  A=[[1,2],[3,4]]   B=[[5,6],[7,8]]")
        emit(f"  A@B=[[{c[0,0]:.0f}, {c[0,1]:.0f}], [{c[1,0]:.0f}, {c[1,1]:.0f}]]")
    elif name == "matmul":
        dims = [int(x) for x in parts[1:] if x.isdigit()]
        m = dims[0] if dims else 512
        k = dims[1] if len(dims) > 1 else m
        n = dims[2] if len(dims) > 2 else k
        m = max(2, min(4096, m))
        k = max(2, min(4096, k))
        n = max(2, min(4096, n))
        rng = np.random.default_rng(0)
        a = vnp.array(rng.standard_normal((m, k)).astype(np.float32))
        b = vnp.array(rng.standard_normal((k, n)).astype(np.float32))
        t0m = time.perf_counter()
        c = a @ b
        vnp.flush()
        ms = (time.perf_counter() - t0m) * 1e3
        GRAM, GW, GH = c, n, m
        GLABEL = f"{m}x{k} @ {k}x{n}"
        gflops = 2.0 * m * k * n / (ms * 1e6)
        log.append(f"  A random {m}x{k}  @  B random {k}x{n}   (seed 0)")
        emit(f"  {m}x{k} @ {k}x{n}   {ms:7.2f} ms   {gflops:6.0f} GFLOPS")
        i1 = len(history)
        r1 = emit("  C[0,:4]")
        r2 = emit("  sum(C)")
        if USE_TERM:
            vals = [extract(c, j) for j in range(4)]
            total = vnp.sum(c)
            for j, v in enumerate(vals):
                term.number(r1, 11 + j * 9, 8, v, 3, WHITE)
            term.number(r2, 11, 9, total, 1, WHITE)
            overlay.append((i1, vals, 3))
            overlay.append((i1 + 1, [total], 1))
        else:
            head_vals = c[0, :4].to_numpy()
            total = float(np.asarray(vnp.sum(c).to_numpy()))
            log.append("  C[0,:4]  " + "  ".join(f"{v:7.2f}" for v in head_vals))
            log.append(f"  sum(C)   {total:,.1f}")
    elif name == "bench":
        ms = bench_matmul()
        log.append(f"  matmul 512x512   {ms:6.2f} ms")
    elif name == "sum":
        ms = bench_sum()
        log.append(f"  sum 4M f32       {ms:6.2f} ms")
    elif name == "fps":
        emit(f"  {fps:5.1f} fps")
    elif name == "telemetry":
        telemetry = not telemetry
        emit("  telemetry " + ("on" if telemetry else "off"))
    elif name == "reset":
        m_cx, m_cy, m_scale = -0.6, 0.0, 0.0035
        emit("  view reset")
    elif name in ("quit", "exit"):
        running = False
    else:
        log.append(f"  unknown command: {name}")
    dirty = True


def rebuild(width, height):
    global os_, term, handle, W, H, dirty
    if width == W and height == H:
        return True
    os_ = GPUOS(w=width, h=height, cell=CELL)
    if USE_TERM:
        term = new_term(width, height, old=term)
    handle = L.vkn_buf_vk_handle(os_.fb._buf.ptr)
    W, H = width, height
    if L.vkn_present_recreate(width, height) != 0:
        print("recreate failed:", L.vkn_present_error().decode(), flush=True)
        return False
    dirty = True
    if mode == "gram":
        draw_gram()
    elif mode == "mandel":
        draw_mandel(time.time() - t0)
    return True


inst = L.vkn_present_instance()
surface = ctypes.c_uint64(0)
if not sdl.SDL_Vulkan_CreateSurface(win, inst, ctypes.byref(surface)):
    raise SystemExit("SDL_Vulkan_CreateSurface failed: " + sdl.SDL_GetError().decode())

rc = L.vkn_present_init(surface.value, W, H)
if rc != 0:
    raise SystemExit(f"present init failed ({rc}): " + L.vkn_present_error().decode())
print("swapchain format:", hex(L.vkn_present_format()), flush=True)

event = ctypes.create_string_buffer(64)
running = True
limit = float(os.environ.get("VKOS_SECONDS", "0") or 0)
resize_test = bool(os.environ.get("VKOS_TEST_RESIZE"))
tested = False
frames = 0
t0 = time.time()
last = t0
fps = 60.0

_edit_test = os.environ.get("VKOS_EDIT")
if _edit_test and USE_TERM:
    _name, _text = (_edit_test.split(":", 1) + [""])[:2]
    if fs.find(_name) is None:
        fs.write(_name, "base")
    if edit_open(_name):
        for _ch in _text:
            term.edit(ord(_ch))
        edit_save()

if fs.find("shader.py") is None:
    fs.write("shader.py", SHADER_SRC)
if fs.find("plasma.vm") is None:
    fs.write("plasma.vm", plasma_text())
if fs.find("array.vkos") is None:
    fs.write("array.vkos", """let tab[4];
tab[0] = 0.1;
tab[1] = 0.4;
tab[2] = 0.7;
tab[3] = 0.95;
out tab[x * 3.999];
""")
if fs.find("store.vkos") is None:
    fs.write("store.vkos", """# write one value per lane; the host reduces the results
store x * 2.0;
out x;
""")
if fs.find("gram.vkos") is None:
    fs.write("gram.vkos", """# sample the tensor slot, with an else-if chain
let v = tensor(x * 200000.0);
if (v > 100.0) {
  out 1.0;
} else if (v > 10.0) {
  out 0.66;
} else {
  out 0.25 + y * 0.5;
}
""")
if fs.find("julia.vkos") is None:
    fs.write("julia.vkos", """# Julia orbit trap, in vkos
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
""")
if fs.find("tensor.vm") is None:
    fs.write("tensor.vm", """PUSHX
PUSHI 200000.0
MUL
TLOAD
OUT
""")
if fs.find("loop.vm") is None:
    fs.write("loop.vm", """PUSHX
PUSHI 6.0
MUL
DUP
FRC
SUB
PUSHI 1.0
ADD
loop:
PUSHI 1.0
SUB
DUP
JNZ loop
PUSHX
ADD
OUT
""")

if USE_TERM:
    for line in log:
        history.append(line)
        term.append(line, LGRAY)

for cmd in filter(None, os.environ.get("VKOS_CMD", "").split(";")):
    run_command(cmd)

if USE_TERM:
    _scroll = int(os.environ.get("VKOS_SCROLL", "0") or 0)
    if _scroll:
        term.page(_scroll)

for line in filter(None, os.environ.get("VKOS_TYPE", "").split(";")):
    if USE_INPUT:
        term.feed([ord(c) for c in line] + [-2], term.rows - 2)
        typed = term.take_command()
        if typed:
            run_command(typed)

if mode == "gram":
    draw_gram()
else:
    draw_shell()

while running:
    while sdl.SDL_PollEvent(event):
        etype = ctypes.cast(event, ctypes.POINTER(ctypes.c_uint32))[0]
        if etype == SDL_QUIT:
            running = False
        elif etype == SDL_WINDOWEVENT:
            sub = ctypes.cast(event, ctypes.POINTER(ctypes.c_uint8))[12]
            if sub in (SDL_WINDOWEVENT_RESIZED, SDL_WINDOWEVENT_SIZE_CHANGED):
                w, h = drawable_size()
                rebuild(w, h)
        elif etype == SDL_KEYDOWN:
            sym = ctypes.cast(event, ctypes.POINTER(ctypes.c_int32))[5]
            if mode == "edit":
                if sym == SDLK_ESCAPE:
                    edit_save()
                elif sym == SDLK_BACKSPACE:
                    term.edit(-1)
                elif sym == SDLK_RETURN:
                    term.edit(-2)
                elif sym == 1073741904:
                    term.edit(-3)
                elif sym == 1073741903:
                    term.edit(-4)
                elif sym == 1073741905:
                    term.edit(-5)
                elif sym == 1073741906:
                    term.edit(-6)
            elif sym == SDLK_ESCAPE:
                if mode != "shell":
                    mode = "shell"
                    dirty = True
            elif mode == "shell":
                if USE_TERM and sym == SDLK_PAGEUP:
                    term.page(1)
                elif USE_TERM and sym == SDLK_PAGEDOWN:
                    term.page(-1)
                elif sym == SDLK_RETURN:
                    if USE_INPUT:
                        pending_input.append(-2)
                    else:
                        run_command(cmdline)
                        cmdline = ""
                        dirty = True
                elif sym == SDLK_BACKSPACE:
                    if USE_INPUT:
                        pending_input.append(-1)
                    else:
                        cmdline = cmdline[:-1]
                        dirty = True
        elif etype == SDL_TEXTINPUT and mode == "edit":
            txt = ctypes.string_at(ctypes.addressof(event) + 12, 32).split(b"\0")[0]
            for ch in txt.decode("utf-8", "ignore"):
                if 32 <= ord(ch) < 127:
                    term.edit(ord(ch))
        elif etype == SDL_TEXTINPUT and mode == "shell":
            txt = ctypes.string_at(ctypes.addressof(event) + 12, 32).split(b"\0")[0]
            if USE_INPUT:
                pending_input.extend(ord(c) for c in txt.decode("utf-8", "ignore") if 32 <= ord(c) < 127)
            else:
                cmdline += txt.decode("utf-8", "ignore")
                dirty = True
        elif etype == SDL_MOUSEWHEEL and mode == "mandel":
            wy = ctypes.cast(event, ctypes.POINTER(ctypes.c_int32))[5]
            m_scale = max(1e-9, min(0.02, m_scale * (0.85 ** wy)))
        elif etype == SDL_MOUSEMOTION and mode == "mandel" and dragging:
            xrel = ctypes.cast(event, ctypes.POINTER(ctypes.c_int32))[7]
            yrel = ctypes.cast(event, ctypes.POINTER(ctypes.c_int32))[8]
            m_cx -= xrel * m_scale
            m_cy += yrel * m_scale
        elif etype == SDL_MOUSEBUTTONDOWN and mode == "mandel":
            dragging = True
        elif etype == SDL_MOUSEBUTTONUP:
            dragging = False

    now = time.time()
    dt = max(now - last, 1e-3)
    last = now
    fps = 0.9 * fps + 0.1 / dt
    frame_times.append(dt * 1e3)
    del frame_times[:-240]
    t = now - t0

    if USE_INPUT and pending_input:
        term.feed(pending_input, term.rows - 2)
        cmd = term.take_command()
        if cmd is not None:
            run_command(cmd)
            dirty = True
        pending_input.clear()

    if resize_test and not tested and t > 1.0:
        sdl.SDL_SetWindowSize(win, 1000, 600)
        tested = True

    reqs = ring.drain()
    for pkg, fn, a, _b in reqs:
        if pkg == 1 and fn == 1 and a in slots.items:
            e = slots.items[a]
            _inspect(e["name"], e["arr"], e["rows"], e["cols"])

    if mode == "edit":
        edit_render()
    elif mode == "mandel":
        draw_mandel(t)
    elif mode == "shader" and shader_mod is not None:
        shader_mod.fill[(W * H + 63) // 64](os_.fb, W, H, int(t * 4) % 16)
        os_.flush()
    elif mode == "vm" and vm_shader is not None:
        vm_shader.run(os_.fb, W, H, t, tensor=GRAM, tensor_n=GW * GH,
                      results=vm_results, results_n=(W * H if vm_results is not None else 0))
        os_.flush()
    elif mode == "shell" and (USE_TERM or dirty):
        draw_shell()
    draw_chart()

    frames += 1
    if limit and t >= limit:
        running = False

    rc = L.vkn_present_frame(handle)
    if rc == 1:
        w, h = drawable_size()
        rebuild(w, h)
        rc = L.vkn_present_frame(handle)
    if rc != 0:
        print("present:", rc, L.vkn_present_error().decode(), flush=True)
        break

snap = os.environ.get("VKOS_SNAPSHOT")
if snap:
    os_.save(snap)
    print("snapshot:", snap, flush=True)

elapsed = time.time() - t0
print(f"frames {frames} in {elapsed:.1f}s = {frames / max(elapsed, 1e-3):.1f} fps", flush=True)

L.vkn_present_shutdown()
sdl.SDL_DestroyWindow(win)
del os_
import gc; gc.collect()
L.vkn_shutdown()
sdl.SDL_Quit()

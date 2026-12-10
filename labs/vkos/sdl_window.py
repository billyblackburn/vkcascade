"""Open vkOS in a native SDL2 window (texture upload, not WSI yet)."""
import ctypes
import ctypes.util
import math
import time

import numpy as np

from vknumbers import _backend as B

from gpuos import GPUOS, BLUE, LCYAN, WHITE

W, H, CELL, BAR, FOOT = 1280, 800, 16, 40, 32
SDL_WINDOWPOS_CENTERED = 0x2FFF0000
SDL_WINDOW_SHOWN = 0x00000004
SDL_INIT_VIDEO = 0x00000020
SDL_QUIT = 0x100
SDL_PIXELFORMAT_ABGR8888 = 0x06752004   # bytes in memory: R, G, B, A
SDL_RENDERER_ACCELERATED = 0x2


def load_sdl():
    for name in ("libSDL2-2.0.so.0", "libSDL2.so", "libSDL2.dylib", "SDL2.dll"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    found = ctypes.util.find_library("SDL2")
    if found:
        return ctypes.CDLL(found)
    raise SystemExit("SDL2 not found")


sdl = load_sdl()
sdl.SDL_Init.argtypes = [ctypes.c_uint32]
sdl.SDL_CreateWindow.restype = ctypes.c_void_p
sdl.SDL_CreateWindow.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_uint32]
sdl.SDL_CreateRenderer.restype = ctypes.c_void_p
sdl.SDL_CreateRenderer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
sdl.SDL_CreateTexture.restype = ctypes.c_void_p
sdl.SDL_CreateTexture.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int]
sdl.SDL_UpdateTexture.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
sdl.SDL_RenderClear.argtypes = [ctypes.c_void_p]
sdl.SDL_RenderCopy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
sdl.SDL_RenderPresent.argtypes = [ctypes.c_void_p]

sdl.SDL_Init(SDL_INIT_VIDEO)
win = sdl.SDL_CreateWindow(b"vkOS - live", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                           W, H, SDL_WINDOW_SHOWN)
if not win:
    raise SystemExit("SDL_CreateWindow failed: " + sdl.SDL_GetError().decode())
ren = sdl.SDL_CreateRenderer(win, -1, SDL_RENDERER_ACCELERATED)
tex = sdl.SDL_CreateTexture(ren, SDL_PIXELFORMAT_ABGR8888, 1, W, H)

os_ = GPUOS(w=W, h=H, cell=CELL)
COLS, ROWS = os_.cols, os_.rows

os_.clear(0)
os_.rect(0, 0, W, BAR, BLUE)
os_.text_at("vkOS 0.1", 1, 1, WHITE, BLUE)
os_.text_at("NATIVE WINDOW  |  SDL2", COLS - 21, 1, LCYAN, BLUE)

event = ctypes.create_string_buffer(64)
running = True
t0 = time.time()
last = t0
fps = 60.0

while running:
    while sdl.SDL_PollEvent(event):
        if ctypes.cast(event, ctypes.POINTER(ctypes.c_uint32))[0] == SDL_QUIT:
            running = False

    now = time.time()
    dt = max(now - last, 1e-3)
    last = now
    fps = 0.9 * fps + 0.1 / dt
    t = now - t0

    scale = 0.0035 * math.exp(-1.1 * (0.5 + 0.5 * math.sin(t * 0.25)))
    os_.mandelbrot(-0.6, 0.0, scale, iters=260, shift=int(t * 10) % 16)

    os_.rect(0, 0, W, BAR, BLUE)
    os_.text_at("vkOS 0.1", 1, 1, WHITE, BLUE)
    os_.text_at("MANDELBROT  |  ALL PIXELS ON THE CARD", 30, 1, LCYAN, BLUE)
    os_.rect(0, H - FOOT, W, FOOT, BLUE)
    os_.text_at(f"live  {fps:4.1f} fps   scale {scale:.6f}", 1, ROWS - 2, LCYAN, BLUE)
    os_.text_at("close the window to quit", COLS - 27, ROWS - 2, WHITE, BLUE)

    frame = os_.frame()
    sdl.SDL_UpdateTexture(tex, None, frame.ctypes.data, W * 4)
    sdl.SDL_RenderClear(ren)
    sdl.SDL_RenderCopy(ren, tex, None, None)
    sdl.SDL_RenderPresent(ren)

sdl.SDL_DestroyWindow(win)
del os_
import gc; gc.collect()
L = B.lib()
L.vkn_shutdown.restype = None
L.vkn_shutdown()
sdl.SDL_Quit()

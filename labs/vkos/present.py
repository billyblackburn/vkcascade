"""vkOS on a real Vulkan swapchain: no readback, no texture upload.

The window is resizable: a size change rebuilds the console at the new pixel
size and recreates the swapchain to match, so the framebuffer and the image
stay the same extent.
"""
import ctypes
import math
import os
import sys
import time

import numpy as np

import vknumbers as vnp
from vknumbers import _backend as B

from gpuos import GPUOS, BLUE, LCYAN, WHITE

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
SDLK_ESCAPE, SDLK_Q, SDLK_M, SDLK_G = 27, 113, 109, 103
SDLK_F = 102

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
sdl.SDL_DestroyWindow.argtypes = [ctypes.c_void_p]
sdl.SDL_Quit.argtypes = []


def drawable_size():
    w = ctypes.c_int()
    h = ctypes.c_int()
    sdl.SDL_Vulkan_GetDrawableSize(win, ctypes.byref(w), ctypes.byref(h))
    return max(320, w.value), max(240, h.value)


sdl.SDL_Init(SDL_INIT_VIDEO)
W, H = 1280, 800
win = sdl.SDL_CreateWindow(b"vkOS - swapchain", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                           W, H, SDL_WINDOW_SHOWN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_VULKAN)
if not win:
    raise SystemExit("SDL_CreateWindow failed")
sdl.SDL_SetWindowMinimumSize(win, 640, 400)

os_ = GPUOS(w=W, h=H, cell=CELL)
handle = L.vkn_buf_vk_handle(os_.fb._buf.ptr)

# one structured matrix, computed once on the card
N_GRAM = 512
_freq = np.linspace(1.0, 40.0, N_GRAM, dtype=np.float32)
_t = np.linspace(0.0, 2.0 * np.pi, N_GRAM, dtype=np.float32)
_a = vnp.array(np.sin(np.outer(_freq, _t)).astype(np.float32))
GRAM = _a @ _a.T
vnp.flush()

mode = "gram" if "--gram" in sys.argv else "mandel"


def chrome(title, footer, right=""):
    os_.rect(0, 0, W, BAR, BLUE)
    os_.text_at("vkOS 0.1", 1, 1, WHITE, BLUE)
    os_.text_at(title, 30, 1, LCYAN, BLUE)
    os_.rect(0, H - FOOT, W, FOOT, BLUE)
    os_.text_at(footer, 1, os_.rows - 2, WHITE, BLUE)
    if right:
        os_.text_at(right, os_.cols - len(right) - 1, os_.rows - 2, LCYAN, BLUE)


def draw_gram():
    os_.shade(GRAM, 0, BAR, W, H - BAR - FOOT, N_GRAM, N_GRAM)
    chrome("VKOPS MATMUL 512x512  |  SHADED FROM VRAM",
           "g: gram   m: mandelbrot   q: quit", "no readback")
    os_.flush()


def draw_mandel(t):
    scale = 0.0035 * math.exp(-1.1 * (0.5 + 0.5 * math.sin(t * 0.25)))
    os_.mandelbrot(-0.6, 0.0, scale, iters=260, shift=int(t * 10) % 16)
    chrome("MANDELBROT  |  ZERO-COPY PRESENT",
           "m: mandelbrot   g: matmul   q: quit", "no readback")
    os_.flush()


def rebuild(width, height):
    """Reallocate the console at the new pixel size and recreate the swapchain."""
    global os_, handle, W, H
    if width == W and height == H:
        return True
    os_ = GPUOS(w=width, h=height, cell=CELL)
    handle = L.vkn_buf_vk_handle(os_.fb._buf.ptr)
    W, H = width, height
    if L.vkn_present_recreate(width, height) != 0:
        print("recreate failed:", L.vkn_present_error().decode(), flush=True)
        return False
    if mode == "gram":
        draw_gram()
    else:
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

if mode == "gram":
    draw_gram()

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
            if sym in (SDLK_ESCAPE, SDLK_Q):
                running = False
            elif sym == SDLK_G:
                mode = "gram"
                draw_gram()
            elif sym == SDLK_M:
                mode = "mandel"

    now = time.time()
    dt = max(now - last, 1e-3)
    last = now
    fps = 0.9 * fps + 0.1 / dt
    t = now - t0

    if resize_test and not tested and t > 1.0:
        sdl.SDL_SetWindowSize(win, 1000, 600)
        tested = True

    if mode == "mandel":
        draw_mandel(t)
    elif frames == 0:
        draw_gram()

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

elapsed = time.time() - t0
print(f"frames {frames} in {elapsed:.1f}s = {frames / max(elapsed, 1e-3):.1f} fps", flush=True)

L.vkn_present_shutdown()
sdl.SDL_DestroyWindow(win)          # destroys the Wayland surface
del os_                             # free buffers before the device
import gc; gc.collect()
L.vkn_shutdown()                    # device + instance, while the display lives
sdl.SDL_Quit()

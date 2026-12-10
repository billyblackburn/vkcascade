"""vkOS on a real Vulkan swapchain: no readback, no texture upload."""
import ctypes
import math
import os
import sys
import time

import numpy as np

import vknumbers as vnp
from vknumbers import _backend as B

import gpuos
from gpuos import GPUOS, BLUE, LCYAN, WHITE

W, H, CELL, BAR, FOOT = 1280, 800, 16, 40, 32

SDL_WINDOWPOS_CENTERED = 0x2FFF0000
SDL_WINDOW_SHOWN = 0x4
SDL_WINDOW_VULKAN = 0x10000000
SDL_INIT_VIDEO = 0x20
SDL_QUIT = 0x100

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

sdl = ctypes.CDLL("libSDL2-2.0.so.0")
sdl.SDL_Init.argtypes = [ctypes.c_uint32]
sdl.SDL_CreateWindow.restype = ctypes.c_void_p
sdl.SDL_CreateWindow.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_uint32]
sdl.SDL_Vulkan_CreateSurface.argtypes = [ctypes.c_void_p, ctypes.c_uint64,
                                         ctypes.POINTER(ctypes.c_uint64)]
sdl.SDL_Vulkan_CreateSurface.restype = ctypes.c_int
sdl.SDL_GetWindowSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
                                  ctypes.POINTER(ctypes.c_int)]

sdl.SDL_Init(SDL_INIT_VIDEO)
win = sdl.SDL_CreateWindow(b"vkOS - swapchain", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                           W, H, SDL_WINDOW_SHOWN | SDL_WINDOW_VULKAN)
if not win:
    raise SystemExit("SDL_CreateWindow failed")

os_ = GPUOS(w=W, h=H, cell=CELL)
os_.clear(0)
os_.rect(0, 0, W, BAR, BLUE)
os_.text_at("vkOS 0.1", 1, 1, WHITE, BLUE)
os_.text_at("VULKAN SWAPCHAIN", os_.cols - 17, 1, LCYAN, BLUE)
os_.flush()

cols = os_.cols
inst = L.vkn_present_instance()
surface = ctypes.c_uint64(0)
ok = sdl.SDL_Vulkan_CreateSurface(win, inst, ctypes.byref(surface))
if not ok:
    raise SystemExit("SDL_Vulkan_CreateSurface failed: " + sdl.SDL_GetError().decode())

rc = L.vkn_present_init(surface.value, W, H)
if rc != 0:
    raise SystemExit(f"present init failed ({rc}): " + L.vkn_present_error().decode())

print("swapchain format:", hex(L.vkn_present_format()))

handle = L.vkn_buf_vk_handle(os_.fb._buf.ptr)

SDL_KEYDOWN = 0x300
SDLK_ESCAPE, SDLK_Q, SDLK_M, SDLK_G = 27, 113, 109, 103

mode = "gram" if "--gram" in sys.argv else "mandel"
N_GRAM = 512


def draw_gram():
    freq = np.linspace(1.0, 40.0, N_GRAM, dtype=np.float32)
    t = np.linspace(0.0, 2.0 * np.pi, N_GRAM, dtype=np.float32)
    a = vnp.array(np.sin(np.outer(freq, t)).astype(np.float32))
    g = a @ a.T
    vnp.flush()
    os_.shade(g, 0, BAR, W, H - BAR - FOOT, N_GRAM, N_GRAM)
    os_.rect(0, 0, W, BAR, BLUE)
    os_.text_at("vkOS 0.1", 1, 1, WHITE, BLUE)
    os_.text_at("VKOPS MATMUL 512x512  |  SHADED FROM VRAM", 30, 1, LCYAN, BLUE)
    os_.rect(0, H - FOOT, W, FOOT, BLUE)
    os_.text_at("g: gram   m: mandelbrot   q: quit", 1, os_.rows - 2, WHITE, BLUE)
    os_.text_at("no readback", cols - 12, os_.rows - 2, LCYAN, BLUE)
    os_.flush()


event = ctypes.create_string_buffer(64)
running = True
if mode == "gram":
    draw_gram()
t0 = time.time()
last = t0
fps = 60.0
cols = os_.cols

while running:
    while sdl.SDL_PollEvent(event):
        etype = ctypes.cast(event, ctypes.POINTER(ctypes.c_uint32))[0]
        if etype == SDL_QUIT:
            running = False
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

    if mode == "mandel":
        scale = 0.0035 * math.exp(-1.1 * (0.5 + 0.5 * math.sin(t * 0.25)))
        os_.mandelbrot(-0.6, 0.0, scale, iters=260, shift=int(t * 10) % 16)
        os_.rect(0, 0, W, BAR, BLUE)
        os_.text_at("vkOS 0.1", 1, 1, WHITE, BLUE)
        os_.text_at("MANDELBROT  |  ZERO-COPY PRESENT", 30, 1, LCYAN, BLUE)
        os_.rect(0, H - FOOT, W, FOOT, BLUE)
        os_.text_at(f"live  {fps:4.1f} fps   g: matmul   q: quit", 1, os_.rows - 2, LCYAN, BLUE)
        os_.text_at("no readback", cols - 12, os_.rows - 2, LCYAN, BLUE)
        os_.flush()

    rc = L.vkn_present_frame(handle)
    if rc == 1:
        w = ctypes.c_int()
        hgt = ctypes.c_int()
        sdl.SDL_GetWindowSize(win, ctypes.byref(w), ctypes.byref(hgt))
        if L.vkn_present_recreate(w.value, hgt.value) == 0:
            rc = L.vkn_present_frame(handle)
    if rc != 0:
        print("present:", rc, L.vkn_present_error().decode())
        break

L.vkn_present_shutdown()
sdl.SDL_DestroyWindow(win)          # destroys the Wayland surface
del os_                             # free buffers before the device
import gc; gc.collect()
L.vkn_shutdown.restype = None
L.vkn_shutdown()                    # device + instance, while the display lives
sdl.SDL_Quit()

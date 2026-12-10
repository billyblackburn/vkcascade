"""Serve vkOS as a live MJPEG stream on localhost (browser fallback)."""
import io
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

from gpuos import (GPUOS, BLACK, BLUE, GREEN, CYAN, DGRAY, LCYAN, WHITE)

W, H, CELL = 1280, 800, 16
BAR, FOOT = 40, 32

os_ = GPUOS(w=W, h=H, cell=CELL)
COLS, ROWS = os_.cols, os_.rows

latest = {"jpeg": None}
lock = threading.Lock()
running = {"ok": True}


def chrome():
    os_.rect(0, 0, W, BAR, BLUE)
    os_.text_at("vkOS 0.1", 1, 1, WHITE, BLUE)
    os_.text_at("VULKAN COMPUTE", COLS - 15, 1, LCYAN, BLUE)
    os_.rect(0, H - FOOT, W, FOOT, BLUE)


def publish(fps):
    img = Image.frombuffer("RGB", (W, H), os_.frame(), "raw", "RGBX", 0, 1)
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=82)
    with lock:
        latest["jpeg"] = b.getvalue()


def render_loop():
    os_.clear(BLACK)
    chrome()
    os_.row = 3
    os_.put("vkOS boot: Python AST -> SPIR-V -> Vulkan compute")
    os_.put("")
    os_.put("[ ok ] 1280x800x32 framebuffer resident in VRAM", GREEN)
    os_.put("[ ok ] 80x50 text grid, 16 colours", GREEN)
    os_.put("[ ok ] glyph atlas and palette on the card", GREEN)
    os_.put("")
    os_.put("[ ok ] device: AMD Custom GPU 0405 (RADV VANGOGH)", GREEN)
    os_.put("[ ok ] host = keyboard + frame grabber", DGRAY)
    os_.put("")
    os_.put("starting live desktop ...", CYAN)

    t0 = time.time()
    while time.time() - t0 < 2.0:
        publish(30.0)
        time.sleep(1 / 60)

    cx, cy = -0.6, 0.0
    fps = 60.0
    last = time.time()
    while running["ok"]:
        now = time.time()
        dt = max(now - last, 1e-3)
        last = now
        fps = 0.9 * fps + 0.1 * (1.0 / dt)
        t = now - t0
        scale = 0.0035 * math.exp(-1.1 * (0.5 + 0.5 * math.sin(t * 0.25)))
        os_.mandelbrot(cx, cy, scale, iters=260, shift=int(t * 10) % 16)

        os_.rect(0, 0, W, BAR, BLUE)
        os_.text_at("vkOS 0.1", 1, 1, WHITE, BLUE)
        os_.text_at("MANDELBROT  |  ALL PIXELS ON THE CARD", 30, 1, LCYAN, BLUE)
        os_.rect(0, H - FOOT, W, FOOT, BLUE)
        os_.text_at(f"live  {fps:4.1f} fps   scale {scale:.6f}   shift {int(t*10)%16:2d}",
                    1, ROWS - 2, LCYAN, BLUE)
        os_.text_at("streamed from VRAM", COLS - 20, ROWS - 2, WHITE, BLUE)

        publish(fps)


PAGE = f"""<!doctype html><meta charset="utf-8"><title>vkOS</title>
<body style="margin:0;background:#05040A;color:#F4EEE4;font:13px system-ui">
<div style="padding:10px 14px">vkOS 0.1 &mdash; live Mandelbrot, every pixel from a Vulkan compute dispatch</div>
<img src="/stream" style="display:block;margin:0 14px 14px;border:1px solid #3A3158;width:calc(100% - 28px);max-width:1280px;height:auto">
</body>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/":
            body = PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with lock:
                        jpg = latest["jpeg"]
                    if jpg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode())
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                    time.sleep(1 / 60)
            except (BrokenPipeError, ConnectionResetError):
                return
        self.send_error(404)


if __name__ == "__main__":
    threading.Thread(target=render_loop, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("serving http://127.0.0.1:8765/", flush=True)
    server.serve_forever()

"""A training loop whose chart never leaves the GPU.

Loss history lives in a VRAM ring buffer. A chart kernel reads that buffer and
draws into the same canvas every few steps; the host only issues dispatches.
Readbacks are disabled for the whole loop with a hard failure, so "no transfers"
is enforced, not claimed.

At the end the same framebuffer is exported as a PNG and as a self-contained
HTML page, and the intermediate frames were snapshotted device-to-device.
"""
from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import vkgfx
import vknumbers as vnp
from vknumbers import global_id_x

W, H = 900, 300
RING = 1024
STEPS = 600
N = 200_000
LR = 0.005

OUT = Path(__file__).resolve().parent / "out"


@vnp.kernel(local_size=(64, 1, 1))
def predict(out: "float32_buf", x: "float32_buf", w0: "float32_buf",
            w1: "float32_buf", n: int):
    i = global_id_x()
    if i < n:
        out[i] = w0[0] + w1[0] * x[i]


@vnp.kernel(local_size=(1, 1, 1))
def sgd(w0: "float32_buf", w1: "float32_buf", g0: "float32_buf",
        g1: "float32_buf", lr: float):
    w0[0] = w0[0] - lr * g0[0]
    w1[0] = w1[0] - lr * g1[0]


@vnp.kernel(local_size=(1, 1, 1))
def record(hist: "float32_buf", idx: int, src: "float32_buf"):
    hist[idx] = src[0]


@vnp.kernel(local_size=(64, 1, 1))
def copy_buf(dst: "uint32_buf", src: "uint32_buf", n: int):
    i = global_id_x()
    if i < n:
        dst[i] = src[i]


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    x_np = rng.standard_normal(N).astype(np.float32)
    y_np = (3.2 * x_np + 1.7 + 0.1 * rng.standard_normal(N)).astype(np.float32)

    x = vnp.array(x_np)
    y = vnp.array(y_np)
    pred = vnp.zeros((N,), dtype="float32")
    w0 = vnp.zeros((1,), dtype="float32")
    w1 = vnp.zeros((1,), dtype="float32")
    hist = vnp.zeros((RING,), dtype="float32")

    canvas = vkgfx.Canvas(W, H, bg=0x0B0A12)
    px, py, pw, ph = 48, 36, W - 88, H - 84
    canvas.frame(px - 1, py - 1, px + pw, py + ph, 0x3A3158)

    # --- hard guard: any host readback during the loop is a failure
    from vknumbers.ndarray import ndarray as VkArray

    real_to_numpy = VkArray.to_numpy

    def blocked(*a, **k):
        raise AssertionError("host readback attempted inside the training loop")

    VkArray.to_numpy = blocked

    frames = []
    t0 = time.perf_counter()
    for step in range(STEPS):
        predict[(N + 63) // 64](pred, x, w0, w1, N)
        err = pred - y
        loss = vnp.mean(err * err)
        g0 = vnp.mean(err) * 2.0
        g1 = vnp.mean(err * x) * 2.0
        sgd[1](w0, w1, g0.reshape(1), g1.reshape(1), LR)
        record[1](hist, step % RING, loss.reshape(1))

        if step % 10 == 0:
            count = min(step + 1, RING)
            start = (step - count + 1) % RING
            canvas.rect(px, py, pw, ph, 0x0B0A12)
            for g in range(1, 4):
                canvas.rect(px, py + g * ph // 4, pw, 1, 0x1E1830)
            canvas.stream(hist, start, count, px, py, pw, ph, 0x72F1B8, 0.0, 15.0)

        if step in (STEPS // 12, STEPS // 4, STEPS // 2, STEPS - 1):
            snap = vnp.zeros((W * H,), dtype="uint32")
            copy_buf[(W * H + 63) // 64](snap, canvas.fb, W * H)
            vnp.flush()
            frames.append((step, snap))

    vnp.flush()
    loop_s = time.perf_counter() - t0
    VkArray.to_numpy = real_to_numpy

    # --- readback is allowed again
    final_loss = float(np.asarray(vnp.mean((pred - y) ** 2).to_numpy()))
    w0v, w1v = float(np.asarray(w0.to_numpy()[0])), float(np.asarray(w1.to_numpy()[0]))

    img = canvas.to_pil()
    d = ImageDraw.Draw(img)
    d.text((16, 12), "linear regression  |  loss per step  |  history and chart resident in VRAM",
           fill="#F4EEE4")
    d.text((16, 12 + 14), f"final  y = {w1v:.3f} x + {w0v:.3f}   loss {final_loss:.4f}",
           fill="#8AB4F8")
    img.save(OUT / "loss.png")

    # device-to-device snapshots, exported only after the loop
    encoded = []
    for step, buf in frames:
        tmp = vkgfx.Canvas(W, H, bg=0)
        tmp.fb = buf
        frame_img = tmp.to_pil()
        fd = ImageDraw.Draw(frame_img)
        fd.text((16, 12), f"step {step + 1:>3}  |  loss {final_loss:.4f} (final)", fill="#F4EEE4")
        b = io.BytesIO()
        frame_img.save(b, format="PNG")
        encoded.append(base64.b64encode(b.getvalue()).decode("ascii"))

    html = [
        "<!doctype html><meta charset='utf-8'><title>vkops live chart</title>",
        "<body style='margin:0;background:#0B0A12;color:#F4EEE4;font:13px system-ui'>",
        f"<p style='padding:12px 16px 0'>Same framebuffer, three surfaces. "
        f"{STEPS} steps, {len(frames)} device-side snapshots, zero host readbacks during the run.</p>",
        "<img id='f' style='width:900px;margin:8px 16px;border:1px solid #3A3158'>",
        "<script>const f=['" + "','".join(encoded) + "'];let i=0;"
        "const el=document.getElementById('f');el.src='data:image/png;base64,'+f[0];"
        "setInterval(()=>{i=(i+1)%f.length;el.src='data:image/png;base64,'+f[i];},700);</script>",
        "</body>",
    ]
    (OUT / "live.html").write_text("\n".join(html), encoding="utf-8")

    print(f"steps            {STEPS}")
    print(f"chart frames     {STEPS // 10}")
    print(f"snapshots        {len(frames)} (device-to-device)")
    print(f"host readbacks   0 (guarded)")
    print(f"loop wall time   {loop_s * 1e3:.0f} ms")
    print(f"final model      y = {w1v:.3f} x + {w0v:.3f}")
    print(f"final loss       {final_loss:.4f}")
    print(f"wrote            {OUT/'loss.png'}")
    print(f"wrote            {OUT/'live.html'}")


if __name__ == "__main__":
    main()

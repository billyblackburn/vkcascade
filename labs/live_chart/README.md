# live_chart — a chart that never leaves the device

A 600-step linear-regression loop where the loss history lives in a VRAM ring
buffer and the chart is drawn from that buffer by a compute kernel. The host
issues dispatches and nothing else.

## What it demonstrates

1. **No transfers.** `to_numpy()` is replaced with a function that raises for
   the whole loop. If anything tried to read a device buffer, the run would
   fail. It completes with `host readbacks 0`.
2. **One buffer, several surfaces.** The same canvas is exported as
   `out/loss.png` and as a self-contained `out/live.html` (frames embedded as
   data URIs, cycled by a few lines of JavaScript). The console from the vkOS
   experiments consumes the same buffer separately.
3. **Vulkan everywhere.** Runs on the Steam Deck's Vangogh APU with no CUDA,
   ROCm or graphics pipeline — only compute dispatches.

## Run

```bash
cd <repo>
PYTHONPATH=packages:labs/live_chart pixi run python labs/live_chart/live.py
```

## Measured (Steam Deck, RADV Vangogh)

| | |
|---|---|
| steps | 600 |
| chart frames | 60 (one every 10 steps) |
| device-side snapshots | 4 |
| host readbacks during the loop | 0 (enforced) |
| loop wall time | 4.7 s |
| final model | y = 3.192x + 1.696 (true: 3.2x + 1.7) |
| final loss | 0.0101 (noise floor 0.01) |

## Files

- `live.py` — kernels (`predict`, `sgd`, `record`, `copy_buf`) and the loop.
- `out/loss.png` — final frame.
- `out/live.html` — the same frames through a browser surface.

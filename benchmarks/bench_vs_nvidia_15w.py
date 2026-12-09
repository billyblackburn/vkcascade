"""Repeatable Vulkan GPU benchmark comparing vkcascade (15W Vulkan) vs. NVIDIA Jetson Orin Nano 8GB (15W Strict FP32 CUDA).

Run with:
    PYTHONPATH=packages pixi run python benchmarks/bench_vs_nvidia_15w.py
"""

from __future__ import annotations

import time
import vknumbers as vnp
import vktensors as vt


def main() -> None:
    info = vnp.device_info()
    api_ver = info.get("effective_api_version") or info.get("api_version") or "unknown"
    drv_name = info.get("driver_name") or info.get("backend", "vulkan")
    drv_info = info.get("driver_info") or ""
    drv_tag = f"{drv_name} ({drv_info})" if drv_info else str(drv_name)
    print(f"Device        : {vnp.device_name()} (Vulkan {api_ver}, {drv_tag})")
    print("Reference Peer: NVIDIA Jetson Orin Nano 8GB (15W TDP, Strict FP32 CUDA cores / no Tensor Cores, 1.28 TFLOPS, 68 GB/s LPDDR5)")
    print("=" * 108)

    # 1. FP32 Square GEMM: Eager vs Persistent vnp.Graph (single-submit ggml_cgraph)
    print("\n[1/4] FP32 Square GEMM (Eager vs vnp.Graph single-submit ggml_cgraph)")
    for n, chain, reps in [(1024, 10, 10), (2048, 5, 5), (4096, 2, 3)]:
        a = vnp.random.randn(n, n) * 0.02
        b = vnp.random.randn(n, n) * 0.02
        bt = b.T

        # Eager
        for _ in range(2):
            _ = a @ bt
        t0 = time.perf_counter()
        e_reps = max(3, reps)
        for _ in range(e_reps):
            ce = a @ bt
        _ = ce[0, 0].item()
        ms_e = (time.perf_counter() - t0) * 1000.0 / e_reps
        gf_e = (2.0 * (n ** 3)) / (ms_e / 1000.0) / 1e9

        # Persistent vnp.Graph
        ws = [vnp.random.randn(n, n) * 0.02 for _ in range(chain)]
        g = vnp.Graph()
        cur = g.input(a)
        for w in ws:
            cur = cur @ g.input(w.T)
        (out_g,) = g.compile(cur)
        for _ in range(2):
            g.run()
        t0 = time.perf_counter()
        for _ in range(reps):
            g.run()
        _ = out_g[0, 0].item()
        ms_g = (time.perf_counter() - t0) * 1000.0 / (reps * chain)
        gf_g = (2.0 * (n ** 3)) / (ms_g / 1000.0) / 1e9

        print(f"  N={n:4d} | Eager: {ms_e:7.2f} ms ({gf_e:6.1f} GFLOPS) | vnp.Graph: {ms_g:7.2f} ms ({gf_g:6.1f} GFLOPS)")

    # 2. Memory Bandwidth: STREAM Triad & Fused MSE Reduction (16.7M f32)
    print("\n[2/4] Memory Bandwidth via Automatic Kernel Fusion (with vnp.fuse():)")
    N_BW = 16_777_216
    a = vnp.random.randn(N_BW)
    b = vnp.random.randn(N_BW)
    with vnp.fuse():
        out = a + 2.0 * b
    with vnp.fuse():
        m = vnp.mean((a - b) ** 2)
    vnp.flush()

    t0 = time.perf_counter()
    for _ in range(15):
        with vnp.fuse():
            out = a + 2.0 * b
    _ = out[0].item()
    bw_ms = (time.perf_counter() - t0) * 1000.0 / 15
    bw_gbs = (3 * N_BW * 4 / 1e9) / (bw_ms / 1000.0)

    t0 = time.perf_counter()
    for _ in range(15):
        with vnp.fuse():
            m = vnp.mean((a - b) ** 2)
    _ = m.item()
    red_ms = (time.perf_counter() - t0) * 1000.0 / 15
    red_gbs = (2 * N_BW * 4 / 1e9) / (red_ms / 1000.0)
    print(f"  STREAM Triad (16.7M f32): {bw_ms:6.2f} ms -> {bw_gbs:5.1f} GB/s")
    print(f"  Fused MSE    (16.7M f32): {red_ms:6.2f} ms -> {red_gbs:5.1f} GB/s (0 intermediate VRAM)")

    # 3. Async SPIR-V Command-Buffer Batching (with vnp.batch():)
    print("\n[3/4] Async SPIR-V Command-Buffer Batching (50 chained dispatches, 65K f32)")
    del a, b, out
    vnp.empty_cache()
    x = vnp.random.randn(65536)
    with vnp.fuse():
        _ = vnp.relu(x + 0.01)

    t0 = time.perf_counter()
    cur_s = x
    for _ in range(50):
        with vnp.fuse():
            cur_s = vnp.relu(cur_s + 0.01)
    _ = cur_s[0].item()
    dt_sync = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    cur_b = x
    with vnp.batch():
        for _ in range(50):
            with vnp.fuse():
                cur_b = vnp.relu(cur_b + 0.01)
    _ = cur_b[0].item()
    dt_batch = (time.perf_counter() - t0) * 1000.0
    print(f"  Sync (50 fences): {dt_sync:6.2f} ms | vnp.batch() (1 submit): {dt_batch:6.2f} ms ({dt_sync / dt_batch:.2f}x faster)")

    # 4. 4-Layer MLP Inference: Eager vktensors vs vt.compile(model)
    print("\n[4/4] 4-Layer MLP Inference (784->512->256->128->10, LayerNorm+GELU, B=256)")
    model = vt.nn.Sequential(
        vt.nn.Linear(784, 512), vt.nn.LayerNorm(512), vt.nn.GELU(),
        vt.nn.Linear(512, 256), vt.nn.LayerNorm(256), vt.nn.GELU(),
        vt.nn.Linear(256, 128), vt.nn.GELU(),
        vt.nn.Linear(128, 10),
    )
    compiled = vt.compile(model)
    X = vt.Tensor(vnp.random.randn(256, 784))

    with vt.no_grad():
        for _ in range(5):
            _ = model(X)
            _ = compiled(X)
        t0 = time.perf_counter()
        for _ in range(100):
            ye = model(X)
        _ = ye.data[0, 0].item()
        ms_eager = (time.perf_counter() - t0) * 1000.0 / 100

        t0 = time.perf_counter()
        for _ in range(100):
            yc = compiled(X)
        _ = yc.data[0, 0].item()
        ms_comp = (time.perf_counter() - t0) * 1000.0 / 100

    print(
        f"  Eager: {ms_eager:6.2f} ms ({256 / (ms_eager / 1000):,.0f} samp/s) | "
        f"vt.compile(): {ms_comp:6.2f} ms ({256 / (ms_comp / 1000):,.0f} samp/s) -> {ms_eager / ms_comp:.2f}x faster!"
    )


if __name__ == "__main__":
    main()

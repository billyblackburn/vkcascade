#!/usr/bin/env python3
"""Inspect your Vulkan GPU hardware specs & run a 1-second compute/bandwidth check.

Inspired by modular/mojo-gpu-puzzles' scripts/gpu_specs.py, tailored for any
Vulkan 1.3+ GPU (Steam Deck, AMD APU, Intel iGPU/Arc, older Radeon/NVIDIA, MoltenVK).

Usage:
    pixi run gpu-specs
    # or:
    PYTHONPATH=packages python scripts/gpu_specs.py
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

# Ensure packages/ is importable when invoked directly
_PKGS = Path(__file__).resolve().parent.parent / "packages"
if str(_PKGS) not in sys.path:
    sys.path.insert(0, str(_PKGS))

import numpy as np
import vknumpy as vnp


def _parse_vulkaninfo() -> Dict[str, str]:
    """Query Vulkan compute limits from `vulkaninfo` if installed."""
    info: Dict[str, str] = {}
    if not shutil.which("vulkaninfo"):
        return info

    try:
        out = subprocess.check_output(
            ["vulkaninfo"], text=True, stderr=subprocess.DEVNULL, timeout=10
        )
    except Exception:
        return info

    patterns = {
        "api_version": r"apiVersion\s*=\s*([^\n]+)",
        "driver_name": r"driverName\s*=\s*([^\n]+)",
        "driver_info": r"driverInfo\s*=\s*([^\n]+)",
        "device_type": r"deviceType\s*=\s*([^\n]+)",
        "subgroup_size": r"subgroupSize\s*=\s*(\d+)",
        "shared_mem_bytes": r"maxComputeSharedMemorySize\s*=\s*(\d+)",
        "max_wg_invocations": r"maxComputeWorkGroupInvocations\s*=\s*(\d+)",
        "max_wg_size_x": r"maxComputeWorkGroupSize:\s*count\s*=\s*3\s*\n\s*(\d+)",
        "max_push_const": r"maxPushConstantsSize\s*=\s*(\d+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, out)
        if m:
            info[key] = m.group(1).strip()
    return info


@vnp.kernel(local_size=256)
def _bw_copy(a, out, n: int):
    i = global_id_x()
    if i < n:
        out[i] = a[i] + 1.0


def _quick_benchmarks() -> Dict[str, float]:
    """Run a ~1-second Vulkan GPU compute (GEMM) + memory bandwidth sanity check."""
    res: Dict[str, float] = {}

    # 1. FP32 1024x1024 GEMM (2 * N^3 FLOPs) via ggml-vulkan
    n = 1024
    rng = np.random.default_rng(0)
    a = vnp.array(rng.standard_normal((n, n)).astype(np.float32))
    b = vnp.array(rng.standard_normal((n, n)).astype(np.float32))
    _ = (a @ b).to_numpy()  # warmup

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    _ = float(c[0, 0])  # sync
    dt = (time.perf_counter() - t0) / iters
    res["gemm_ms"] = dt * 1000.0
    res["gemm_gflops"] = (2.0 * n * n * n) / (dt * 1e9)

    # 2. 4M-element SPIR-V memory bandwidth test (read 4B + write 4B = 8B/elem)
    m = 4_000_000
    x = vnp.ones((m,), dtype=np.float32)
    y = vnp.zeros((m,), dtype=np.float32)
    grid = (m + 255) // 256
    _bw_copy[grid](x, y, m)
    _ = float(y[0])  # warmup

    bw_iters = 20
    t0 = time.perf_counter()
    for _ in range(bw_iters):
        _bw_copy[grid](x, y, m)
    _ = float(y[0])  # sync
    dt_bw = (time.perf_counter() - t0) / bw_iters
    res["bw_ms"] = dt_bw * 1000.0
    res["bw_gbs"] = (m * 8.0) / (dt_bw * 1e9)
    return res


def main() -> None:
    dev = vnp.device_info()
    vk = _parse_vulkaninfo() if "api_version" not in dev else {}
    bench = _quick_benchmarks()

    total_gb = float(dev.get("total_memory_mb", 0.0)) / 1024.0
    free_gb = float(dev.get("free_memory_mb", 0.0)) / 1024.0
    shared_bytes = int(dev.get("shared_memory_bytes") or vk.get("shared_mem_bytes") or 65536)
    shared_kb = shared_bytes / 1024.0
    subgroup = int(dev.get("subgroup_size") or vk.get("subgroup_size") or 32)
    min_sg = int(dev.get("min_subgroup_size") or subgroup)
    max_sg = int(dev.get("max_subgroup_size") or subgroup)
    max_wg = dev.get("max_workgroup_invocations") or vk.get("max_wg_invocations")
    max_pc = dev.get("max_push_constants_size") or vk.get("max_push_const")

    caps = dev.get("capabilities", {}) if isinstance(dev.get("capabilities"), dict) else {}
    cm = caps.get("VK_KHR_cooperative_matrix", {})
    dp4a = caps.get("dp4a", {})
    vma = dev.get("vma", {}) if isinstance(dev.get("vma"), dict) else {}

    line = "=" * 66
    print(f"\n{line}")
    print("  vkcascade · Vulkan GPU Hardware & Performance Specs")
    print(line)
    print(f"  Device Name         : {dev.get('name', 'Unknown')}")
    if "vendor" in dev:
        print(f"  Vendor / Arch       : {dev['vendor']} · {dev.get('architecture', 'Unknown')} ({dev.get('vendor_id', '')})")
    api_tag = "Vulkan 1.4" if dev.get("vulkan_1_4") else "Vulkan 1.3+"
    print(f"  Backend             : {dev.get('backend', 'ggml-vulkan')} ({api_tag})")
    dev_type = dev.get("device_type") or vk.get("device_type")
    if dev_type:
        print(f"  Device Type         : {str(dev_type).upper()}")
    api_ver = dev.get("api_version") or vk.get("api_version")
    if api_ver:
        print(f"  Vulkan API Version  : {api_ver}")
    drv_name = dev.get("driver_name") or vk.get("driver_name")
    drv_info = dev.get("driver_info") or vk.get("driver_info")
    if drv_name:
        drv = f"{drv_name} ({drv_info})" if drv_info else str(drv_name)
        print(f"  Driver              : {drv}")
    if dev.get("allocator") == "vma":
        vma_mb = float(vma.get("block_bytes", 0)) / (1024.0 * 1024.0)
        print(
            f"  VRAM Allocator      : AMD VMA ({vma.get('block_count', 0)} blocks, "
            f"{vma.get('allocation_count', 0)} allocs, {vma_mb:.2f} MB committed)"
        )
    else:
        print(f"  VRAM Allocator      : {dev.get('allocator', 'ggml')}")
    print(f"  Host OS / Arch      : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"  GPU Memory (VRAM)   : {total_gb:.2f} GB total  |  {free_gb:.2f} GB free  (UMA={dev.get('uma', False)}, ReBAR={dev.get('rebar', False)})")
    print("-" * 66)
    print("  Hardware Matrix & Dot-Product Capabilities (NVIDIA / AMD / Intel)")
    if cm.get("supported"):
        shapes = cm.get("shapes", [])
        shape_tags = []
        for s in shapes[:4]:
            shape_tags.append(f"{s['m']}x{s['n']}x{s['k']}({s['a']}->{s['result']})")
        extra = f" +{len(shapes) - 4} more" if len(shapes) > 4 else ""
        rt_state = "active" if cm.get("enabled") else "FP32 parity mode (VKNUMPY_FAST_FP16=0)"
        print(f"  Cooperative Matrix  : YES [{', '.join(shape_tags)}{extra}] ({rt_state})")
    else:
        ext_tag = "ext present, not HW-accelerated" if cm.get("extension") else "not supported"
        print(f"  Cooperative Matrix  : NO ({ext_tag})")
    if dp4a.get("supported"):
        modes = [k for k, flag in (("s8x4", "signed_4x8"), ("u8x4", "unsigned_4x8"), ("mixed8x4", "mixed_4x8")) if dp4a.get(flag)]
        print(f"  DP4a (Int8 DotProd) : YES [{', '.join(modes)}]")
    else:
        print("  DP4a (Int8 DotProd) : NO")
    print(f"  Precision Support   : FP16={dev.get('fp16_compute', False)}, INT8={dev.get('int8_compute', False)}, BF16={dev.get('bf16_compute', False)}")
    vk14 = caps.get("vulkan_1_4", {}) if isinstance(caps.get("vulkan_1_4"), dict) else {}
    cext = caps.get("compute_extensions", {}) if isinstance(caps.get("compute_extensions"), dict) else {}
    if vk14 or cext:
        push_str = (
            f"YES (max={dev.get('max_push_descriptors', vk14.get('max_push_descriptors', 0))})"
            if dev.get("push_descriptor")
            else "NO"
        )
        m56 = f"M5={bool(vk14.get('maintenance5_enabled'))}/M6={bool(vk14.get('maintenance6_enabled'))}"
        sgr = bool(vk14.get("shader_subgroup_rotate"))
        af32 = bool(cext.get("atomic_float32_add"))
        print(f"  Vulkan 1.4 Compute  : PushDesc={push_str}, {m56}, SubgroupRotate={sgr}, AtomicF32={af32}")
    print("-" * 66)
    print("  Compute & Workgroup Limits (used in Part II GPU Puzzles & vktorch)")
    sg_range = f" (min={min_sg}, max={max_sg})" if min_sg != max_sg else ""
    print(f"  Wavefront / Subgroup: {subgroup} threads{sg_range}")
    print(f"  Shared Memory / WG  : {shared_kb:.0f} KB  (fast on-chip 'cutting board')")
    if max_wg:
        print(f"  Max Threads / WG    : {max_wg}")
    if max_pc:
        print(f"  Max Push Constants  : {max_pc} bytes")
    print("-" * 66)
    print("  Live 1-Second Vulkan GPU Sanity Benchmark")
    print(f"  FP32 GEMM (1024x1024): {bench['gemm_ms']:6.2f} ms  ->  {bench['gemm_gflops']:7.1f} GFLOPS")
    print(f"  SPIR-V Mem Bandwidth : {bench['bw_ms']:6.2f} ms  ->  {bench['bw_gbs']:7.1f} GB/s  (4M float32)")
    print("-" * 66)
    print("  Tips for Following Along in the Book:")
    print(f"  • Pick local_size multiples of {subgroup} (e.g. 64, 128, 256) in Part II GPU Puzzles.")
    print(f"  • Fused SPIR-V kernels (LayerNorm/RMSNorm/Softmax) use up to {shared_kb:.0f} KB shared mem.")
    print(f"{line}\n")


if __name__ == "__main__":
    main()

"""Device inspection and RMM/PyTorch-style Vulkan VRAM profiling utilities for vknumbers."""

from __future__ import annotations

import ctypes
import gc
import time
from contextlib import contextmanager
from typing import Iterator

from ._backend import (
    VknDeviceCapabilitiesC,
    VknDeviceSummaryC,
    VknVmaBufferInfoC,
    VknVmaStatsC,
    _handle,
    _mem_tracker,
    lib,
    raw_lib,
    run_device_reset_hooks,
)

_MB = 1024 * 1024

_DEVICE_TYPE_MAP = {
    0: "other",
    1: "integrated",
    2: "discrete",
    3: "virtual",
    4: "cpu",
}

_COMPONENT_TYPE_MAP = {
    0: "fp16",
    1: "fp32",
    2: "fp64",
    3: "int8",
    4: "int16",
    5: "int32",
    6: "int64",
    7: "uint8",
    8: "uint16",
    9: "uint32",
    10: "uint64",
    1000141000: "bf16",
    1000491002: "fp8_e4m3",
    1000491003: "fp8_e5m2",
    1000672000: "fp6_e2m3",
    1000672001: "fp6_e3m2",
    1000672002: "fp4_e2m1",
    1000672003: "fp8_e8m0",
    1000672004: "mxint8",
}


def _decode_vk_version(ver: int) -> str:
    if not ver:
        return "0.0.0"
    major = (ver >> 22) & 0x7F
    minor = (ver >> 12) & 0x3FF
    patch = ver & 0xFFF
    return f"{major}.{minor}.{patch}"


def _format_component_type(comp_id: int) -> str:
    return _COMPONENT_TYPE_MAP.get(int(comp_id), f"type_{int(comp_id)}")


def _format_device_capabilities(
    caps: VknDeviceCapabilitiesC,
    vma: VknVmaStatsC | None = None,
) -> dict[str, object]:
    """Decode C VknDeviceCapabilities and VknVmaStats structs into Python dicts."""
    shapes = []
    n_shapes = min(int(caps.coopmat_shape_count), len(caps.coopmat_shapes))
    for i in range(n_shapes):
        s = caps.coopmat_shapes[i]
        shapes.append(
            {
                "m": int(s.m),
                "n": int(s.n),
                "k": int(s.k),
                "a": _format_component_type(s.a_type),
                "b": _format_component_type(s.b_type),
                "c": _format_component_type(s.c_type),
                "result": _format_component_type(s.result_type),
                "saturating": bool(s.saturating),
            }
        )

    vma_active = bool(vma.active) if vma is not None else bool(caps.vma_active)
    vma_dict: dict[str, object] = {
        "active": vma_active,
        "block_count": int(vma.block_count) if vma is not None else 0,
        "allocation_count": int(vma.allocation_count) if vma is not None else 0,
        "block_bytes": int(vma.block_bytes) if vma is not None else 0,
        "allocation_bytes": int(vma.allocation_bytes) if vma is not None else 0,
        "total_allocs": int(vma.total_allocs) if vma is not None else 0,
        "total_frees": int(vma.total_frees) if vma is not None else 0,
    }

    coopmat_supported = bool(caps.coopmat_supported)
    dp4a_supported = bool(caps.dp4a_supported)

    return {
        "vendor": caps.vendor_name.decode("utf-8", errors="replace"),
        "vendor_id": f"0x{int(caps.vendor_id):04x}",
        "device_id": f"0x{int(caps.device_id):04x}",
        "device_type": _DEVICE_TYPE_MAP.get(int(caps.device_type), "other"),
        "architecture": caps.architecture.decode("utf-8", errors="replace"),
        "api_version": _decode_vk_version(int(caps.api_version)),
        "effective_api_version": _decode_vk_version(int(caps.effective_api_version)),
        "vulkan_1_3": bool(caps.vk13_enabled),
        "vulkan_1_4": bool(caps.vk14_enabled),
        "max_push_descriptors": int(caps.max_push_descriptors),
        "driver_name": caps.driver_name.decode("utf-8", errors="replace"),
        "driver_info": caps.driver_info.decode("utf-8", errors="replace"),
        "subgroup_size": int(caps.subgroup_size),
        "min_subgroup_size": int(caps.min_subgroup_size),
        "max_subgroup_size": int(caps.max_subgroup_size),
        "shared_memory_bytes": int(caps.max_compute_shared_memory_size),
        "max_workgroup_invocations": int(caps.max_compute_workgroup_invocations),
        "max_push_constants_size": int(caps.max_push_constants_size),
        "uma": bool(caps.uma),
        "rebar": bool(caps.rebar),
        "buffer_device_address": bool(caps.buffer_device_address),
        "allocator": "vma" if vma_active else "ggml",
        "vma": vma_dict,
        "fp16_compute": bool(caps.fp16_compute),
        "int8_compute": bool(caps.int8_compute),
        "bf16_compute": bool(caps.bf16_compute),
        "fp64_compute": bool(caps.fp64_compute),
        "int64_compute": bool(caps.int64_compute),
        "fp8_compute": bool(caps.fp8_compute),
        "push_descriptor": bool(caps.push_descriptor_enabled),
        "shader_atomic_float": bool(caps.shader_atomic_float32_add),
        "cooperative_matrix": coopmat_supported,
        "dp4a": dp4a_supported,
        "capabilities": {
            "vulkan_1_3": {
                "enabled": bool(caps.vk13_enabled),
                "synchronization2": bool(caps.synchronization2),
                "maintenance4": bool(caps.maintenance4),
                "subgroup_size_control": bool(caps.subgroup_size_control),
                "compute_full_subgroups": bool(caps.compute_full_subgroups),
                "timeline_semaphore": bool(caps.timeline_semaphore),
            },
            "vulkan_1_4": {
                "enabled": bool(caps.vk14_enabled),
                "max_push_descriptors": int(caps.max_push_descriptors),
                "push_descriptor": bool(caps.push_descriptor),
                "push_descriptor_enabled": bool(caps.push_descriptor_enabled),
                "maintenance5": bool(caps.maintenance5),
                "maintenance5_enabled": bool(caps.maintenance5_enabled),
                "maintenance6": bool(caps.maintenance6),
                "maintenance6_enabled": bool(caps.maintenance6_enabled),
                "shader_subgroup_rotate": bool(caps.shader_subgroup_rotate),
                "shader_subgroup_rotate_clustered": bool(caps.shader_subgroup_rotate_clustered),
                "shader_float_controls2": bool(caps.shader_float_controls2),
                "shader_expect_assume": bool(caps.shader_expect_assume),
                "host_image_copy": bool(caps.host_image_copy),
                "pipeline_robustness": bool(caps.pipeline_robustness),
                "global_priority_query": bool(caps.global_priority_query),
            },
            "compute_extensions": {
                "fp64": bool(caps.fp64_compute),
                "int64": bool(caps.int64_compute),
                "int64_atomics": bool(caps.int64_atomics),
                "fp8": bool(caps.fp8_compute),
                "fp8_coopmat": bool(caps.fp8_coopmat),
                "atomic_float32_add": bool(caps.shader_atomic_float32_add),
                "atomic_float16_add": bool(caps.shader_atomic_float16_add),
                "atomic_float32_minmax": bool(caps.shader_atomic_float32_minmax),
                "atomic_float64_add": bool(caps.shader_atomic_float64_add),
                "shader_64bit_indexing": bool(caps.shader_64bit_indexing),
                "coopmat_maintenance1": bool(caps.coopmat_maintenance1),
                "cooperative_vector": bool(caps.cooperative_vector),
                "maximal_reconvergence": bool(caps.shader_maximal_reconvergence),
                "quad_control": bool(caps.shader_quad_control),
                "compute_shader_derivatives": bool(caps.compute_shader_derivatives),
                "shader_clock": bool(caps.shader_clock),
                "workgroup_memory_explicit_layout": bool(caps.workgroup_memory_explicit_layout),
                "descriptor_heap": bool(caps.descriptor_heap),
                "shader_object": bool(caps.shader_object),
                "device_generated_commands": bool(caps.device_generated_commands),
                "external_memory": bool(caps.external_memory),
            },
            "VK_KHR_cooperative_matrix": {
                "supported": coopmat_supported,
                "extension": bool(caps.coopmat_ext),
                "enabled": bool(caps.coopmat_enabled),
                "coopmat2": bool(caps.coopmat2_ext),
                "maintenance1": bool(caps.coopmat_maintenance1),
                "fp16_f32": bool(caps.coopmat_fp16_f32),
                "fp16_f16": bool(caps.coopmat_fp16_f16),
                "bf16_f32": bool(caps.coopmat_bf16_f32),
                "int8_int32": bool(caps.coopmat_int8_int32),
                "shapes": shapes,
            },
            "dp4a": {
                "supported": dp4a_supported,
                "extension": bool(caps.dp4a_ext),
                "feature": bool(caps.dp4a_feature),
                "enabled": bool(caps.dp4a_enabled),
                "signed_4x8": bool(caps.dp4a_signed),
                "unsigned_4x8": bool(caps.dp4a_unsigned),
                "mixed_4x8": bool(caps.dp4a_mixed),
                "signed_8": bool(caps.dp4a_8bit_signed),
                "unsigned_8": bool(caps.dp4a_8bit_unsigned),
            },
        },
    }


def device_count() -> int:
    """Return the number of available Vulkan compute GPUs without creating a VkDevice."""
    l = raw_lib()
    return max(0, int(l.vkn_device_count()))


def list_devices() -> list[dict[str, object]]:
    """Enumerate available Vulkan GPUs and their properties without creating logical devices."""
    l = raw_lib()
    n = int(l.vkn_device_count())
    if n <= 0:
        err = l.vkn_last_error().decode("utf-8", errors="replace")
        if err:
            raise RuntimeError(err)
        return []
    arr = (VknDeviceSummaryC * n)()
    got = int(l.vkn_list_device_info(arr, n))
    if got < 0:
        err = l.vkn_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"vkn_list_device_info failed: {err}")
    out: list[dict[str, object]] = []
    for i in range(got):
        item = arr[i]
        total_b = int(item.total_memory_bytes)
        free_b = int(item.free_memory_bytes)
        out.append(
            {
                "index": int(item.index),
                "name": item.name.decode("utf-8", errors="replace"),
                "vendor": item.vendor_name.decode("utf-8", errors="replace"),
                "vendor_id": f"0x{int(item.vendor_id):04x}",
                "device_id": f"0x{int(item.device_id):04x}",
                "device_type": _DEVICE_TYPE_MAP.get(int(item.device_type), "other"),
                "architecture": item.architecture.decode("utf-8", errors="replace"),
                "api_version": _decode_vk_version(int(item.api_version)),
                "driver_name": item.driver_name.decode("utf-8", errors="replace"),
                "total_memory_mb": round(total_b / _MB, 2),
                "free_memory_mb": round(free_b / _MB, 2),
                "uma": bool(item.uma),
                "rebar": bool(item.rebar),
                "is_active": bool(item.is_active),
            }
        )
    return out


def current_device() -> int:
    """Return the active (or selected) Vulkan device index."""
    return int(raw_lib().vkn_get_device())


def set_device(idx: int) -> None:
    """Select the active Vulkan device index (reinitializing cleanly if already active)."""
    l = raw_lib()
    idx_i = int(idx)
    # A parked buffer belongs to the device it was allocated on, so the pool has
    # to go before switching or the switch is refused for "live buffers".
    from ._backend import clear_buffer_pool
    clear_buffer_pool()
    if idx_i < 0:
        raise ValueError(f"Device index must be non-negative, got {idx}")
    cnt = int(l.vkn_device_count())
    if cnt <= 0 or idx_i >= cnt:
        rc = int(l.vkn_set_device(idx_i))
        err = l.vkn_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"set_device({idx_i}) failed (rc={rc}): {err}")
    if _handle._initialized and idx_i == int(l.vkn_get_device()):
        return
    if _handle._initialized:
        run_device_reset_hooks()
        gc.collect()
    rc = int(l.vkn_set_device(idx_i))
    if rc != 0:
        if rc != -2:
            _handle._initialized = False
        err = l.vkn_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"set_device({idx_i}) failed (rc={rc}): {err}")


def is_vulkan_available() -> bool:
    """Return True if vknumbers is executing on a Vulkan GPU via ggml-vulkan."""
    return bool(lib().vkn_is_vulkan())


def device_name() -> str:
    """Return the active ggml backend device name."""
    return lib().vkn_device_name().decode("utf-8", errors="replace")


def buffer_info(arr) -> dict[str, int | float | bool | str]:
    """Report where one GPU array's allocation actually lives.

    On a discrete card, a buffer that is not device-local is read across the
    bus. This is the diagnostic for that: memory type, heap, property flags,
    and how much of the heap budget is in use.

        >>> info = vnp.buffer_info(a)
        >>> info["device_local"]
        True
    """
    from .ndarray import ndarray as _ndarray

    if isinstance(arr, _ndarray):
        buf = arr._buf
        array_offset = int(arr._offset)
        array_bytes = int(arr.nbytes)
    else:
        buf = arr
        array_offset = 0
        array_bytes = int(getattr(buf, "nbytes", 0))

    info = VknVmaBufferInfoC()
    rc = lib().vkn_buf_memory_info(ctypes.c_void_p(buf.ptr), ctypes.byref(info))
    if rc != 0:
        raise RuntimeError(f"vkn_buf_memory_info failed (rc={rc})")

    device_local = bool(info.is_device_local)
    host_visible = bool(info.is_host_visible)
    if device_local and host_visible:
        placement = "device-local, host-visible"
    elif device_local:
        placement = "device-local"
    elif host_visible:
        placement = "host-visible"
    else:
        placement = "other"

    return {
        "placement": placement,
        "memory_type": int(info.memory_type_index),
        "heap": int(info.heap_index),
        "device_local": device_local,
        "host_visible": host_visible,
        "host_coherent": bool(info.is_host_coherent),
        "host_cached": bool(info.is_host_cached),
        "mapped": bool(info.is_mapped),
        "allocation_bytes": int(info.allocation_size),
        "allocation_offset": int(info.allocation_offset),
        "array_offset": array_offset,
        "array_bytes": array_bytes,
        "heap_bytes": int(info.heap_size),
        "heap_usage_bytes": int(info.heap_usage),
        "heap_budget_bytes": int(info.heap_budget),
        "flags": int(info.flags),
    }


def memory_info() -> dict[str, int | float | str]:
    """Return device VRAM and live Vulkan buffer allocation diagnostics."""
    l = lib()
    free = int(l.vkn_device_free_memory())
    total = int(l.vkn_device_total_memory())
    vma = VknVmaStatsC()
    l.vkn_vma_stats(ctypes.byref(vma))
    from ._backend import parked_bytes

    snap = _mem_tracker.snapshot()
    parked = parked_bytes()
    return {
        "free": free,
        "total": total,
        "allocated": max(0, snap["allocated"] - parked),
        "reserved": snap["allocated"],
        "parked": parked,
        "peak": snap["peak"],
        "live_buffers": snap["live_buffers"],
        "total_allocs": snap["total_allocs"],
        "total_frees": snap["total_frees"],
        "upload_bytes": snap["upload_bytes"],
        "download_bytes": snap["download_bytes"],
        "allocated_mb": round(max(0, snap["allocated"] - parked) / _MB, 3),
        "reserved_mb": round(snap["allocated"] / _MB, 3),
        "parked_mb": round(parked / _MB, 3),
        "peak_mb": round(snap["peak"] / _MB, 3),
        "free_mb": round(free / _MB, 2),
        "total_mb": round(total / _MB, 2),
        "allocator": "vma" if vma.active else "ggml",
        "vma_blocks": int(vma.block_count),
        "vma_allocations": int(vma.allocation_count),
        "vma_block_bytes": int(vma.block_bytes),
        "vma_allocation_bytes": int(vma.allocation_bytes),
    }


def memory_allocated() -> int:
    """Return live Vulkan VRAM bytes held by arrays the caller can still reach.

    Buffers parked in the reuse pool are excluded, the way torch.cuda separates
    ``memory_allocated`` from ``memory_reserved``.
    """
    from ._backend import parked_bytes

    return max(0, int(_mem_tracker.snapshot()["allocated"]) - parked_bytes())


def memory_reserved() -> int:
    """Return every Vulkan VRAM byte the process holds, including the reuse pool."""
    return int(_mem_tracker.snapshot()["allocated"])


def max_memory_allocated() -> int:
    """Return peak Vulkan VRAM bytes allocated since startup or last reset."""
    return int(_mem_tracker.snapshot()["peak"])


def reset_peak_memory_stats() -> None:
    """Reset the peak Vulkan VRAM high-water mark to current live usage."""
    _mem_tracker.reset_peak()


def empty_cache() -> int:
    """Release pooled buffers and collect unreferenced ones, returning bytes freed."""
    from ._backend import clear_buffer_pool

    before = memory_reserved()
    clear_buffer_pool()
    gc.collect()
    after = memory_reserved()
    return max(0, before - after)


def memory_summary() -> str:
    """Return a formatted Vulkan VRAM summary table (like torch.cuda.memory_summary)."""
    m = memory_info()
    alloc_str = (
        f"AMD VMA ({m['vma_blocks']} blocks, {m['vma_allocations']:,} allocs, "
        f"{int(m['vma_block_bytes']) / _MB:.2f} MB reserved)"
        if m["allocator"] == "vma"
        else "ggml-vulkan"
    )
    lines = [
        f"=== Vulkan VRAM Summary ({device_name()}) ===",
        f"  Allocator      : {alloc_str}",
        f"  Live Allocated : {m['allocated_mb']:8.3f} MB ({m['live_buffers']:,} buffers)",
        f"  Cached (pool)  : {m['parked_mb']:8.3f} MB",
        f"  Reserved       : {m['reserved_mb']:8.3f} MB",
        f"  Peak Allocated : {m['peak_mb']:8.3f} MB",
        f"  Device Free    : {m['free_mb']:8.2f} MB / {m['total_mb']:.2f} MB",
        f"  Alloc / Free   : {m['total_allocs']:,} / {m['total_frees']:,}",
        f"  H2D / D2H Copy : {m['upload_bytes'] / _MB:8.3f} MB up / {m['download_bytes'] / _MB:8.3f} MB down",
    ]
    return "\n".join(lines)


@contextmanager
def profile_memory(label: str = "", *, verbose: bool = False) -> Iterator[dict[str, float | int]]:
    """Context manager measuring Vulkan VRAM delta, peak, allocations, and H2D/D2H transfers."""
    start = _mem_tracker.snapshot()
    prev_peak = start["peak"]
    _mem_tracker.reset_peak()
    t0 = time.perf_counter()
    report: dict[str, float | int] = {}
    try:
        yield report
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        end = _mem_tracker.snapshot()
        # Preserve global peak if earlier peak was higher
        with _mem_tracker._lock:
            if prev_peak > _mem_tracker.peak_bytes:
                _mem_tracker.peak_bytes = prev_peak
        report.update(
            {
                "label": label,
                "elapsed_ms": round(elapsed_ms, 3),
                "delta_bytes": end["allocated"] - start["allocated"],
                "delta_mb": round((end["allocated"] - start["allocated"]) / _MB, 3),
                "peak_bytes": end["peak"],
                "peak_mb": round(end["peak"] / _MB, 3),
                "allocs": end["total_allocs"] - start["total_allocs"],
                "frees": end["total_frees"] - start["total_frees"],
                "upload_mb": round((end["upload_bytes"] - start["upload_bytes"]) / _MB, 3),
                "download_mb": round((end["download_bytes"] - start["download_bytes"]) / _MB, 3),
            }
        )
        if verbose:
            tag = f"[{label}] " if label else ""
            print(
                f"{tag}VRAM delta={report['delta_mb']:+.3f} MB | peak={report['peak_mb']:.3f} MB | "
                f"allocs={report['allocs']} | H2D={report['upload_mb']:.3f} MB | "
                f"D2H={report['download_mb']:.3f} MB | {report['elapsed_ms']:.2f} ms"
            )


def device_info() -> dict[str, object]:
    """Return a summary dictionary of the active vknumbers backend device and hardware capabilities."""
    l = lib()
    mem = memory_info()
    caps = VknDeviceCapabilitiesC()
    vma = VknVmaStatsC()
    rc = l.vkn_device_capabilities(ctypes.byref(caps))
    l.vkn_vma_stats(ctypes.byref(vma))

    info: dict[str, object] = {
        "backend": "ggml-vulkan" if is_vulkan_available() else "ggml-cpu",
        "vulkan": is_vulkan_available(),
        "device_index": current_device(),
        "name": device_name(),
        "free_memory_mb": mem["free_mb"],
        "total_memory_mb": mem["total_mb"],
        "allocated_memory_mb": mem["allocated_mb"],
        "peak_memory_mb": mem["peak_mb"],
    }
    if rc == 0:
        info.update(_format_device_capabilities(caps, vma))
    return info

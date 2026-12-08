"""Tests for AMD VMA sub-allocation in libvknumpy and cross-vendor device_info() capabilities."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess

import numpy as np
import pytest

import vknumbers as vnp
from vknumbers._backend import (
    VknCoopMatShapeC,
    VknDeviceCapabilitiesC,
    VknRawCapProbeC,
    VknVmaStatsC,
    lib,
)
from vknumbers.device import _format_device_capabilities


def _vk_ver(major: int, minor: int, patch: int = 0) -> int:
    return (major << 22) | (minor << 12) | patch


_VK_STAGE_COMPUTE_BIT = 0x00000020
_SCOPE_SUBGROUP = 3
_COMP_F16 = 0
_COMP_F32 = 1
_COMP_S8 = 3
_COMP_S32 = 5
_COMP_U8 = 7
_COMP_BF16 = 1000141000


def _shape(m: int, n: int, k: int, a: int, b: int, c: int, r: int, sat: int = 0) -> VknCoopMatShapeC:
    return VknCoopMatShapeC(
        m=m,
        n=n,
        k=k,
        a_type=a,
        b_type=b,
        c_type=c,
        result_type=r,
        saturating=sat,
        scope=_SCOPE_SUBGROUP,
    )


def _eval_probe(probe: VknRawCapProbeC) -> dict[str, object]:
    caps = VknDeviceCapabilitiesC()
    lib().vkn_eval_device_capabilities(ctypes.byref(probe), ctypes.byref(caps))
    return _format_device_capabilities(caps, None)


# ---------------------------------------------------------------------------
# 1. AMD VMA Allocator Active & Diagnostics
# ---------------------------------------------------------------------------

def test_vma_active_and_stats():
    info = vnp.device_info()
    assert info["vulkan"] is True
    assert info["allocator"] == "vma"
    assert isinstance(info["vma"], dict)
    assert info["vma"]["active"] is True

    mem = vnp.memory_info()
    assert mem["allocator"] == "vma"
    assert isinstance(mem["vma_blocks"], int)
    assert isinstance(mem["vma_allocations"], int)
    assert isinstance(mem["vma_block_bytes"], int)
    assert isinstance(mem["vma_allocation_bytes"], int)

    summary = vnp.memory_summary()
    assert "AMD VMA" in summary


# ---------------------------------------------------------------------------
# 2. VMA Sub-Allocation Proof (>4096 allocations in few VkDeviceMemory blocks)
# ---------------------------------------------------------------------------

def test_vma_suballocation_5000_live_buffers():
    vnp.empty_cache()
    arrs = []
    # Allocate 5,000 live buffers simultaneously (would hit Vulkan's 4096 maxMemoryAllocationCount without VMA!)
    for i in range(5000):
        n = 64 + (i % 17) * 32
        arrs.append(vnp.full((n,), float(i % 23), dtype=vnp.float32))

    # Spot-check GPU data integrity across early, middle, and late allocations
    for idx in (0, 1234, 4096, 4999):
        n = 64 + (idx % 17) * 32
        got = arrs[idx].to_numpy()
        assert got.shape == (n,)
        np.testing.assert_allclose(got, np.full((n,), float(idx % 23), dtype=np.float32))

    mem = vnp.memory_info()
    assert mem["vma_allocations"] >= 5000
    assert mem["vma_blocks"] >= 1
    assert mem["vma_blocks"] < 128

    before_allocs = mem["vma_allocations"]
    arrs.clear()
    vnp.empty_cache()
    after = vnp.memory_info()
    assert after["vma_allocations"] < before_allocs


# ---------------------------------------------------------------------------
# 3. VMA Variable-Size Coalescing Churn
# ---------------------------------------------------------------------------

def test_vma_variable_size_coalescing_churn():
    vnp.empty_cache()
    base_blocks = vnp.memory_info()["vma_blocks"]

    # Prime / non-power-of-two byte sizes that defeat naive exact-size pooling
    for i in range(500):
        sz = 137 + ((i * 7919) % 4096)
        x = vnp.ones((sz,), dtype=vnp.float32)
        y = x + 2.0
        if i % 100 == 0:
            assert float(y[0].item()) == pytest.approx(3.0)
        del x, y

    vnp.empty_cache()
    end_info = vnp.memory_info()
    assert end_info["vma_blocks"] <= max(base_blocks + 8, 16)


# ---------------------------------------------------------------------------
# 4. VMA Zero-Copy Interop (ggml-vulkan, SPIR-V, cub, Graph, vkshader, edge sizes)
# ---------------------------------------------------------------------------

@vnp.kernel(local_size=64)
def _add_one_kernel(x, out, n: int):
    i = global_id_x()
    if i < n:
        out[i] = x[i] + 1.0


def test_vma_zero_copy_interop_and_edge_cases():
    import vkshader as vks
    import vkspatial as vksp

    # 1. Empty (0,) buffer
    z0 = vnp.zeros((0,), dtype=vnp.float32)
    assert z0.shape == (0,)
    assert z0.to_numpy().shape == (0,)

    # 2. ggml-vulkan matmul + add + persistent Graph
    a_np = np.arange(16, dtype=np.float32).reshape(4, 4)
    b_np = np.eye(4, dtype=np.float32) * 2.0
    a = vnp.array(a_np)
    b = vnp.array(b_np)
    c = (a @ b) + 1.0
    np.testing.assert_allclose(c.to_numpy(), a_np @ b_np + 1.0, rtol=1e-5, atol=1e-5)

    g = vnp.Graph()
    ga = g.input(a)
    gb = g.input(b)
    gc = (ga @ gb).relu()
    (out_g,) = g.compile(gc)
    g.run()
    np.testing.assert_allclose(out_g.to_numpy(), np.maximum(a_np @ b_np, 0.0), rtol=1e-5, atol=1e-5)

    # 3. Direct SPIR-V kernel + fuse + batch + cub.radix_sort
    x = vnp.array(np.array([4.0, 1.0, 3.0, 2.0], dtype=np.float32))
    out_k = vnp.zeros((4,), dtype=vnp.float32)
    with vnp.batch():
        _add_one_kernel[1](x, out_k, 4)
        with vnp.fuse():
            fused = out_k * 2.0
    np.testing.assert_allclose(fused.to_numpy(), np.array([10.0, 4.0, 8.0, 6.0], dtype=np.float32))

    sorted_x = vnp.cub.radix_sort(x)
    np.testing.assert_allclose(sorted_x.to_numpy(), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    # 4. vkshader zero-copy interop via vkn_vk_get_raw_buffer
    xs = vnp.array(np.linspace(-1.0, 1.0, 256, dtype=np.float32))
    ys = vnp.array(np.linspace(-1.0, 1.0, 256, dtype=np.float32))
    agg = vks.Canvas(32, 32, x_range=(-2.0, 2.0), y_range=(-2.0, 2.0)).points({"x": xs, "y": ys}, "x", "y")
    assert int(vnp.count_nonzero(agg.grid).item()) >= 16

    lon = np.array([-73.9855, -73.7781], dtype=np.float32)
    lat = np.array([40.7580, 40.6413], dtype=np.float32)
    mx, my = vksp.lonlat_to_mercator(lon, lat)
    assert mx.shape == (2,) and my.shape == (2,)

    # 5. Large 32 MB buffer
    big = vnp.full((8 * 1024 * 1024,), 3.5, dtype=vnp.float32)
    assert big._buf.nbytes == 32 * 1024 * 1024
    assert float(big[0].item()) == pytest.approx(3.5)
    assert float(big[-1].item()) == pytest.approx(3.5)


# ---------------------------------------------------------------------------
# 5. Live vnp.device_info() Schema & Hardware Consistency
# ---------------------------------------------------------------------------

def test_live_device_info_schema_and_consistency():
    info = vnp.device_info()

    for key in (
        "backend",
        "vulkan",
        "name",
        "free_memory_mb",
        "total_memory_mb",
        "allocated_memory_mb",
        "peak_memory_mb",
        "vendor",
        "vendor_id",
        "device_id",
        "device_type",
        "architecture",
        "api_version",
        "effective_api_version",
        "vulkan_1_3",
        "vulkan_1_4",
        "max_push_descriptors",
        "driver_name",
        "driver_info",
        "subgroup_size",
        "min_subgroup_size",
        "max_subgroup_size",
        "shared_memory_bytes",
        "max_workgroup_invocations",
        "max_push_constants_size",
        "uma",
        "rebar",
        "buffer_device_address",
        "allocator",
        "vma",
        "fp16_compute",
        "int8_compute",
        "bf16_compute",
        "fp64_compute",
        "int64_compute",
        "fp8_compute",
        "push_descriptor",
        "shader_atomic_float",
        "cooperative_matrix",
        "dp4a",
        "capabilities",
    ):
        assert key in info, f"Missing key {key} in vnp.device_info()"

    assert info["vendor"] in ("NVIDIA", "AMD", "Intel", "Apple", "Qualcomm", "ARM", "Mesa/Software", "Unknown")
    assert isinstance(info["cooperative_matrix"], bool)
    assert isinstance(info["dp4a"], bool)
    assert isinstance(info["vulkan_1_3"], bool)
    assert isinstance(info["vulkan_1_4"], bool)
    assert isinstance(info["push_descriptor"], bool)
    assert isinstance(info["shader_atomic_float"], bool)
    assert isinstance(info["max_push_descriptors"], int)

    caps = info["capabilities"]
    cm = caps["VK_KHR_cooperative_matrix"]
    dp4a = caps["dp4a"]
    vk13 = caps["vulkan_1_3"]
    vk14 = caps["vulkan_1_4"]
    cext = caps["compute_extensions"]
    assert cm["supported"] is info["cooperative_matrix"]
    assert isinstance(cm["maintenance1"], bool)
    assert dp4a["supported"] is info["dp4a"]
    assert isinstance(cm["shapes"], list)

    assert info["vulkan_1_3"] is vk13["enabled"]
    assert info["vulkan_1_4"] is vk14["enabled"]
    assert info["push_descriptor"] is vk14["push_descriptor_enabled"]
    assert info["max_push_descriptors"] == vk14["max_push_descriptors"]
    assert info["shader_atomic_float"] is cext["atomic_float32_add"]
    for k in ("synchronization2", "maintenance4", "subgroup_size_control", "compute_full_subgroups", "timeline_semaphore"):
        assert isinstance(vk13[k], bool)
    for k in (
        "push_descriptor", "push_descriptor_enabled", "maintenance5", "maintenance5_enabled",
        "maintenance6", "maintenance6_enabled", "shader_subgroup_rotate", "shader_subgroup_rotate_clustered",
        "shader_float_controls2", "shader_expect_assume", "host_image_copy", "pipeline_robustness", "global_priority_query",
    ):
        assert isinstance(vk14[k], bool)
    for k in (
        "fp64", "int64", "int64_atomics", "fp8", "fp8_coopmat", "atomic_float32_add",
        "atomic_float16_add", "atomic_float32_minmax", "atomic_float64_add", "shader_64bit_indexing",
        "coopmat_maintenance1", "cooperative_vector", "maximal_reconvergence", "quad_control",
        "compute_shader_derivatives", "shader_clock", "workgroup_memory_explicit_layout",
        "descriptor_heap", "shader_object", "device_generated_commands", "external_memory",
    ):
        assert isinstance(cext[k], bool)

    # Cross-check against vulkaninfo if installed
    if shutil.which("vulkaninfo"):
        vk_txt = subprocess.check_output(["vulkaninfo"], text=True, stderr=subprocess.DEVNULL, timeout=10)
        assert info["vendor_id"].lower() in vk_txt.lower()
        if info["vendor"] == "AMD" and "RADV VANGOGH" in info["name"]:
            # Steam Deck APU (RDNA2 RADV): DP4a signed/unsigned yes (mixed no), no coopmat
            assert info["architecture"] == "AMD RDNA2"
            assert info["cooperative_matrix"] is False
            assert info["dp4a"] is True
            assert dp4a["signed_4x8"] is True
            assert dp4a["unsigned_4x8"] is True
            assert dp4a["mixed_4x8"] is False
            cap_ver = os.environ.get("VKCASCADE_MAX_API_VERSION", "").strip()
            cap_parts = (
                tuple(int(x) for x in cap_ver.split(".")[:2])
                if cap_ver and all(x.isdigit() for x in cap_ver.split(".")[:2])
                else None
            )
            if cap_parts is not None and cap_parts < (1, 4):
                assert info["vulkan_1_4"] is False
                assert info["vulkan_1_3"] is True
            else:
                assert info["vulkan_1_4"] is True
                assert info["push_descriptor"] is True
                assert info["max_push_descriptors"] >= 32
                assert vk14["maintenance5_enabled"] is True


# ---------------------------------------------------------------------------
# 6. Cross-Vendor Capability Detection Matrix (NVIDIA / AMD / Intel)
# ---------------------------------------------------------------------------

def test_cross_vendor_capability_matrix():
    # A. NVIDIA Ampere / Ada (e.g., RTX 4090 / A100 / L4) -> CoopMat 16x16x16 + INT8 16x16x32 + DP4a
    nv_ada = VknRawCapProbeC(
        vendor_id=0x10DE,
        device_id=0x2684,
        device_type=2,
        api_version=_vk_ver(1, 3, 280),
        driver_id=4,
        driver_name=b"NVIDIA",
        subgroup_size=32,
        min_subgroup_size=32,
        max_subgroup_size=32,
        nv_shader_warps_per_sm=48,
        fp16_compute=1,
        int8_compute=1,
        bf16_compute=1,
        ext_coopmat=1,
        feat_coopmat=1,
        coopmat_supported_stages=_VK_STAGE_COMPUTE_BIT,
        ext_coopmat2=1,
        raw_shape_count=3,
        ext_integer_dot_product=1,
        feat_integer_dot_product=1,
        accel_4x8_signed=1,
        accel_4x8_unsigned=1,
        accel_4x8_mixed=1,
        accel_8_signed=1,
        accel_8_unsigned=1,
    )
    nv_ada.raw_shapes[0] = _shape(16, 16, 16, _COMP_F16, _COMP_F16, _COMP_F32, _COMP_F32)
    nv_ada.raw_shapes[1] = _shape(16, 16, 16, _COMP_F16, _COMP_F16, _COMP_F16, _COMP_F16)
    nv_ada.raw_shapes[2] = _shape(16, 16, 32, _COMP_S8, _COMP_S8, _COMP_S32, _COMP_S32)
    res = _eval_probe(nv_ada)
    assert res["vendor"] == "NVIDIA"
    assert res["architecture"] == "NVIDIA Ampere+"
    assert res["cooperative_matrix"] is True
    assert res["dp4a"] is True
    cm = res["capabilities"]["VK_KHR_cooperative_matrix"]
    assert cm["fp16_f32"] and cm["fp16_f16"] and cm["int8_int32"] and cm["coopmat2"]
    assert cm["shapes"][0]["m"] == 16 and cm["shapes"][0]["n"] == 16 and cm["shapes"][0]["k"] == 16

    # B. NVIDIA Turing (e.g., Colab T4) -> shaderWarpsPerSM == 32 -> NVIDIA Turing
    nv_turing = VknRawCapProbeC(
        vendor_id=0x10DE,
        device_type=2,
        api_version=_vk_ver(1, 3, 270),
        driver_id=4,
        subgroup_size=32,
        min_subgroup_size=32,
        max_subgroup_size=32,
        nv_shader_warps_per_sm=32,
        ext_coopmat=1,
        feat_coopmat=1,
        coopmat_supported_stages=_VK_STAGE_COMPUTE_BIT,
        raw_shape_count=1,
        feat_integer_dot_product=1,
        accel_4x8_signed=1,
        accel_4x8_unsigned=1,
        accel_4x8_mixed=1,
    )
    nv_turing.raw_shapes[0] = _shape(16, 16, 16, _COMP_F16, _COMP_F16, _COMP_F32, _COMP_F32)
    res = _eval_probe(nv_turing)
    assert res["architecture"] == "NVIDIA Turing"
    assert res["cooperative_matrix"] is True
    assert res["dp4a"] is True

    # C. NVIDIA Pascal (Pre-Turing, e.g., GTX 1080) -> No CoopMat, DP4a supported
    nv_pascal = VknRawCapProbeC(
        vendor_id=0x10DE,
        device_type=2,
        api_version=_vk_ver(1, 3, 250),
        driver_id=4,
        subgroup_size=32,
        min_subgroup_size=32,
        max_subgroup_size=32,
        ext_coopmat=0,
        feat_coopmat=0,
        feat_integer_dot_product=1,
        accel_4x8_signed=1,
        accel_4x8_unsigned=1,
    )
    res = _eval_probe(nv_pascal)
    assert res["architecture"] == "NVIDIA Pre-Turing"
    assert res["cooperative_matrix"] is False
    assert res["dp4a"] is True

    # D. AMD RDNA3 / RDNA4 (WMMA 16x16x16 FP16/BF16/INT8 + DP4a mixed)
    amd_rdna3 = VknRawCapProbeC(
        vendor_id=0x1002,
        device_type=2,
        api_version=_vk_ver(1, 4, 305),
        driver_id=3,
        driver_name=b"radv",
        subgroup_size=32,
        min_subgroup_size=32,
        max_subgroup_size=64,
        ext_coopmat=1,
        feat_coopmat=1,
        coopmat_supported_stages=_VK_STAGE_COMPUTE_BIT,
        raw_shape_count=3,
        feat_integer_dot_product=1,
        accel_4x8_signed=1,
        accel_4x8_unsigned=1,
        accel_4x8_mixed=1,
    )
    amd_rdna3.raw_shapes[0] = _shape(16, 16, 16, _COMP_F16, _COMP_F16, _COMP_F32, _COMP_F32)
    amd_rdna3.raw_shapes[1] = _shape(16, 16, 16, _COMP_BF16, _COMP_BF16, _COMP_F32, _COMP_F32)
    amd_rdna3.raw_shapes[2] = _shape(16, 16, 16, _COMP_S8, _COMP_S8, _COMP_S32, _COMP_S32)
    res = _eval_probe(amd_rdna3)
    assert res["vendor"] == "AMD"
    assert res["architecture"] == "AMD RDNA3"
    assert res["cooperative_matrix"] is True
    assert res["dp4a"] is True
    assert res["capabilities"]["VK_KHR_cooperative_matrix"]["bf16_f32"] is True

    # E. AMD RDNA2 on AMD Proprietary Driver reporting software-emulated CoopMat -> MUST be False!
    amd_rdna2_prop = VknRawCapProbeC(
        vendor_id=0x1002,
        device_type=2,
        api_version=_vk_ver(1, 3, 280),
        driver_id=1,  # VK_DRIVER_ID_AMD_PROPRIETARY
        subgroup_size=32,
        min_subgroup_size=32,
        max_subgroup_size=64,
        ext_coopmat=1,
        feat_coopmat=1,
        coopmat_supported_stages=_VK_STAGE_COMPUTE_BIT,
        raw_shape_count=1,
        feat_integer_dot_product=1,
        accel_4x8_signed=1,
        accel_4x8_unsigned=1,
        accel_4x8_mixed=0,
    )
    amd_rdna2_prop.raw_shapes[0] = _shape(16, 16, 16, _COMP_F16, _COMP_F16, _COMP_F32, _COMP_F32)
    res = _eval_probe(amd_rdna2_prop)
    assert res["architecture"] == "AMD RDNA2"
    assert res["cooperative_matrix"] is False
    assert res["capabilities"]["VK_KHR_cooperative_matrix"]["extension"] is True
    assert res["dp4a"] is True

    # F. Intel Arc Xe1 & Xe2 (XMX non-16x16x16 tile shapes: 8x16x16 FP16 & 8x16x32 INT8)
    intel_xe2 = VknRawCapProbeC(
        vendor_id=0x8086,
        device_type=2,
        api_version=_vk_ver(1, 4, 300),
        driver_id=6,
        driver_name=b"Intel open-source Mesa driver",
        subgroup_size=16,
        min_subgroup_size=16,
        max_subgroup_size=32,
        ext_coopmat=1,
        feat_coopmat=1,
        coopmat_supported_stages=_VK_STAGE_COMPUTE_BIT,
        raw_shape_count=2,
        feat_integer_dot_product=1,
        accel_4x8_signed=1,
        accel_4x8_unsigned=1,
        accel_4x8_mixed=1,
    )
    intel_xe2.raw_shapes[0] = _shape(8, 16, 16, _COMP_F16, _COMP_F16, _COMP_F32, _COMP_F32)
    intel_xe2.raw_shapes[1] = _shape(8, 16, 32, _COMP_S8, _COMP_U8, _COMP_S32, _COMP_S32)
    res = _eval_probe(intel_xe2)
    assert res["vendor"] == "Intel"
    assert res["architecture"] == "Intel Xe2+"
    assert res["cooperative_matrix"] is True
    assert res["dp4a"] is True
    cm = res["capabilities"]["VK_KHR_cooperative_matrix"]
    assert cm["fp16_f32"] and cm["int8_int32"]
    assert cm["shapes"][0]["m"] == 8 and cm["shapes"][0]["n"] == 16 and cm["shapes"][0]["k"] == 16

    # G. Intel Iris Xe-LP (Xe1 without XMX CoopMat, DP4a supported)
    intel_xel = VknRawCapProbeC(
        vendor_id=0x8086,
        device_type=1,
        api_version=_vk_ver(1, 3, 270),
        driver_id=6,
        subgroup_size=8,
        min_subgroup_size=8,
        max_subgroup_size=32,
        ext_coopmat=0,
        feat_coopmat=0,
        feat_integer_dot_product=1,
        accel_4x8_signed=1,
        accel_4x8_unsigned=1,
    )
    res = _eval_probe(intel_xel)
    assert res["vendor"] == "Intel"
    assert res["architecture"] == "Intel Xe1"
    assert res["cooperative_matrix"] is False
    assert res["dp4a"] is True

    # H. Software-emulated DP4a (feature=1, accelerated=0 -> dp4a MUST be False)
    sw_dp4a = VknRawCapProbeC(
        vendor_id=0x10005,
        device_type=4,
        api_version=_vk_ver(1, 3, 250),
        driver_id=13,
        subgroup_size=8,
        min_subgroup_size=8,
        max_subgroup_size=8,
        feat_integer_dot_product=1,
        accel_4x8_signed=0,
        accel_4x8_unsigned=0,
        accel_4x8_mixed=0,
    )
    res = _eval_probe(sw_dp4a)
    assert res["vendor"] == "Mesa/Software"
    assert res["architecture"] == "Software (CPU)"
    assert res["dp4a"] is False
    assert res["capabilities"]["dp4a"]["feature"] is True

    # I. Vulkan 1.4 features vs Vulkan 1.3 fallback evaluation
    vk14_probe = VknRawCapProbeC(
        vendor_id=0x1002,
        device_type=2,
        api_version=_vk_ver(1, 4, 350),
        effective_api_version=_vk_ver(1, 4, 350),
        vk13_enabled=1,
        vk14_enabled=1,
        max_push_descriptors=32,
        push_descriptor=1,
        push_descriptor_enabled=1,
        maintenance5=1,
        maintenance5_enabled=1,
        maintenance6=1,
        maintenance6_enabled=1,
        shader_subgroup_rotate=1,
        shader_atomic_float32_add=1,
        coopmat_maintenance1=1,
    )
    res14 = _eval_probe(vk14_probe)
    assert res14["effective_api_version"] == "1.4.350"
    assert res14["vulkan_1_3"] is True
    assert res14["vulkan_1_4"] is True
    assert res14["push_descriptor"] is True
    assert res14["max_push_descriptors"] == 32
    assert res14["shader_atomic_float"] is True
    assert res14["capabilities"]["vulkan_1_4"]["maintenance5_enabled"] is True
    assert res14["capabilities"]["vulkan_1_4"]["maintenance6_enabled"] is True
    assert res14["capabilities"]["vulkan_1_4"]["shader_subgroup_rotate"] is True
    assert res14["capabilities"]["compute_extensions"]["coopmat_maintenance1"] is True
    assert res14["capabilities"]["VK_KHR_cooperative_matrix"]["maintenance1"] is True

    vk13_fallback = VknRawCapProbeC(
        vendor_id=0x8086,
        device_type=1,
        api_version=_vk_ver(1, 3, 270),
        effective_api_version=_vk_ver(1, 3, 270),
        vk13_enabled=1,
        vk14_enabled=0,
        synchronization2=1,
        maintenance4=1,
    )
    res13 = _eval_probe(vk13_fallback)
    assert res13["effective_api_version"] == "1.3.270"
    assert res13["vulkan_1_3"] is True
    assert res13["vulkan_1_4"] is False
    assert res13["push_descriptor"] is False
    assert res13["capabilities"]["vulkan_1_3"]["synchronization2"] is True
    assert res13["capabilities"]["vulkan_1_3"]["maintenance4"] is True
    assert res13["capabilities"]["vulkan_1_4"]["enabled"] is False

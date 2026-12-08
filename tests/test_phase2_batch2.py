"""Tests for Vulkan 1.4 Phase 2 Batch 2:
- Specialization constants & Subgroup size control (+ require_full_subgroups)
- Synchronization2, Timeline Semaphores, GGML epoch skip & dedicated transfer queue
- VK_EXT_host_image_copy (HostImage2D) + staging fallback
- Indirect compute dispatch (vkCmdDispatchIndirect)
- Buffer Device Address (BDA) & zero-descriptor pointer shaders
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np
import pytest
import vknumbers as vnp
from vknumbers import global_id_x
from vknumbers._backend import (
    HostImage2D,
    completed_spv_timeline,
    dispatch_spv_gpu,
    dispatch_spv_indirect_gpu,
    spv_runtime_info,
    submit_spv_async,
    transfer_wait,
    transfer_wait_all,
    wait_spv_timeline,
)
from vknumbers.kernel import _compile_glsl_to_spirv, resolve_spirv_target_env

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGES_DIR = _REPO_ROOT / "packages"
_VALIDATION_RE = re.compile(r"Validation Error:|VUID-[A-Za-z0-9_-]+", re.IGNORECASE)


def _run_subprocess(code: str, env_overrides: dict[str, str | None]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_PACKAGES_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(_PACKAGES_DIR)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    bad = [line for line in proc.stderr.splitlines() if _VALIDATION_RE.search(line)]
    assert not bad, "Vulkan validation layer reported error(s) in subprocess:\n" + "\n".join(bad)
    return proc


def test_specialization_constants_and_pipeline_cache_isolation():
    glsl = """
#version 450
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(constant_id = 0) const uint ADD_CONST = 1u;
layout(constant_id = 1) const float SCALE_CONST = 1.0;
layout(constant_id = 2) const bool INVERT_FLAG = false;
layout(std430, binding = 0) readonly buffer InBuf { float src[]; };
layout(std430, binding = 1) writeonly buffer OutBuf { float dst[]; };
layout(push_constant) uniform PC { uint n; } pc;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= pc.n) return;
    float v = (src[gid] + float(ADD_CONST)) * SCALE_CONST;
    dst[gid] = INVERT_FLAG ? -v : v;
}
"""
    spv = _compile_glsl_to_spirv(glsl, target_env=resolve_spirv_target_env(), use_cache=False)

    n = 257
    x_np = np.linspace(-3.0, 4.0, n, dtype=np.float32)
    x = vnp.array(x_np)
    out1 = vnp.zeros((n,), dtype=np.float32)
    out2 = vnp.zeros((n,), dtype=np.float32)
    out3 = vnp.zeros((n,), dtype=np.float32)
    pc = struct.pack("<I", n)
    grid = ((n + 63) // 64, 1, 1)

    vnp.flush()
    before = spv_runtime_info()["specialized_pipelines_created"]

    dispatch_spv_gpu(
        spv, [x, out1], pc, grid,
        spec_constants={0: 5, 1: 2.5, 2: False},
    )
    vnp.flush()
    after_first = spv_runtime_info()["specialized_pipelines_created"]
    assert after_first == before + 1

    dispatch_spv_gpu(
        spv, [x, out2], pc, grid,
        spec_constants={0: 10, 1: -0.5, 2: True},
    )
    vnp.flush()
    after_second = spv_runtime_info()["specialized_pipelines_created"]
    assert after_second == before + 2

    # Repeating variant 1 must hit the pipeline cache (no new pipeline created)
    dispatch_spv_gpu(
        spv, [x, out3], pc, grid,
        spec_constants={0: 5, 1: 2.5, 2: False},
    )
    vnp.flush()
    after_repeat = spv_runtime_info()["specialized_pipelines_created"]
    assert after_repeat == after_second

    np.testing.assert_allclose(out1.to_numpy(), (x_np + 5.0) * 2.5, atol=1e-5)
    np.testing.assert_allclose(out2.to_numpy(), -((x_np + 10.0) * (-0.5)), atol=1e-5)
    np.testing.assert_allclose(out3.to_numpy(), (x_np + 5.0) * 2.5, atol=1e-5)

    with pytest.raises(ValueError, match="power of 2"):
        dispatch_spv_gpu(spv, [x, out1], pc, grid, required_subgroup_size=48)


@vnp.kernel(local_size=64)
def _add_scalar_default_sg(out, inp, n: int, bias: float):
    i = global_id_x()
    if i < n:
        out[i] = inp[i] + bias


def test_subgroup_size_control_and_kernel_decorator():
    info = spv_runtime_info()
    caps = vnp.device_info()["capabilities"]["vulkan_1_3"]
    assert info["subgroup_size_control_active"] == bool(caps["subgroup_size_control"])

    min_sg = int(info["min_subgroup_size"])
    max_sg = int(info["max_subgroup_size"])
    assert min_sg > 0 and max_sg >= min_sg

    glsl = """
#version 450
#extension GL_KHR_shader_subgroup_basic : enable
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) writeonly buffer OutBuf { int sg_out[]; };
layout(push_constant) uniform PC { uint n; } pc;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= pc.n) return;
    sg_out[gid] = int(gl_SubgroupSize);
}
"""
    spv = _compile_glsl_to_spirv(glsl, target_env=resolve_spirv_target_env(), use_cache=False)
    n = 128
    pc = struct.pack("<I", n)
    grid = (2, 1, 1)

    vnp.flush()
    before_ctrl = spv_runtime_info()["subgroup_size_controlled_pipelines"]

    out_min = vnp.zeros((n,), dtype=np.int32)
    dispatch_spv_gpu(
        spv, [out_min], pc, grid,
        required_subgroup_size=min_sg,
        require_full_subgroups=True,
    )
    out_max = vnp.zeros((n,), dtype=np.int32)
    dispatch_spv_gpu(
        spv, [out_max], pc, grid,
        required_subgroup_size=max_sg,
        require_full_subgroups=True,
    )
    vnp.flush()

    got_min = out_min.to_numpy()
    got_max = out_max.to_numpy()
    assert np.all(got_min == min_sg)
    assert np.all(got_max == max_sg)
    assert spv_runtime_info()["subgroup_size_controlled_pipelines"] > before_ctrl

    # Out-of-range valid power-of-2 must fall back gracefully to hardware default
    out_of_range_sg = 128 if max_sg < 128 else 2
    out_fallback = vnp.zeros((n,), dtype=np.int32)
    dispatch_spv_gpu(
        spv, [out_fallback], pc, grid,
        required_subgroup_size=out_of_range_sg,
        require_full_subgroups=False,
    )
    vnp.flush()
    got_fb = out_fallback.to_numpy()
    assert int(got_fb[0]) in range(min_sg, max_sg + 1)

    # @vnp.kernel integration with required_subgroup_size + require_full_subgroups
    @vnp.kernel(local_size=64, required_subgroup_size=min_sg, require_full_subgroups=True)
    def add_bias_sg(out, inp, n_elem: int, b: float):
        i = global_id_x()
        if i < n_elem:
            out[i] = inp[i] + b

    src_np = np.arange(n, dtype=np.float32)
    src = vnp.array(src_np)
    dst = vnp.zeros((n,), dtype=np.float32)
    add_bias_sg[2](dst, src, n, 3.25)
    np.testing.assert_allclose(dst.to_numpy(), src_np + 3.25, atol=1e-5)


def test_disable_subgroup_size_control_fallback_subprocess():
    code = """
import struct
import numpy as np
import vknumbers as vnp
from vknumbers._backend import dispatch_spv_gpu, spv_runtime_info
from vknumbers.kernel import _compile_glsl_to_spirv, resolve_spirv_target_env

info = spv_runtime_info()
assert info["subgroup_size_control_active"] is False
assert info["compute_full_subgroups_active"] is False

glsl = '''
#version 450
#extension GL_KHR_shader_subgroup_basic : enable
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) writeonly buffer OutBuf { int sg_out[]; };
layout(push_constant) uniform PC { uint n; } pc;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid < pc.n) sg_out[gid] = int(gl_SubgroupSize);
}
'''
spv = _compile_glsl_to_spirv(glsl, target_env=resolve_spirv_target_env(), use_cache=False)
out = vnp.zeros((64,), dtype=np.int32)
dispatch_spv_gpu(spv, [out], struct.pack("<I", 64), (1, 1, 1), required_subgroup_size=32, require_full_subgroups=True)
vnp.flush()
got = out.to_numpy()
assert got[0] > 0
assert info["subgroup_size_controlled_pipelines"] == spv_runtime_info()["subgroup_size_controlled_pipelines"]
print("SG_DISABLE_OK")
"""
    proc = _run_subprocess(code, {"VKCASCADE_DISABLE_SUBGROUP_SIZE_CONTROL": "1"})
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "SG_DISABLE_OK" in proc.stdout


def test_sync2_timeline_async_submit_and_ggml_sync_skip():
    caps = vnp.device_info()["capabilities"]["vulkan_1_3"]
    info = spv_runtime_info()
    assert info["sync2_active"] == bool(caps["synchronization2"])
    assert info["timeline_semaphore_active"] == bool(caps["timeline_semaphore"])

    # Back-to-back SPV batches without intervening ggml ops should skip ggml_backend_synchronize
    x = vnp.ones((256,), dtype=np.float32)
    _ = (x + 1.0).to_numpy()  # sync baseline
    before = spv_runtime_info()

    a = vnp.zeros((256,), dtype=np.float32)
    b = vnp.zeros((256,), dtype=np.float32)

    _add_scalar_default_sg[4](a, x, 256, 2.0)
    t1 = submit_spv_async()

    _add_scalar_default_sg[4](b, x, 256, 5.0)
    t2 = submit_spv_async()

    # Exercise deferred free while async timeline work is in flight
    tmp = vnp.zeros((64,), dtype=np.float32)
    _add_scalar_default_sg[1](tmp, x, 64, 1.0)
    t3 = submit_spv_async()
    del tmp
    gc.collect()

    assert t2 > t1
    assert t3 > t2
    wait_spv_timeline(t3)
    assert completed_spv_timeline() >= t3

    np.testing.assert_allclose(a.to_numpy(), np.full((256,), 3.0, dtype=np.float32), atol=1e-5)
    np.testing.assert_allclose(b.to_numpy(), np.full((256,), 6.0, dtype=np.float32), atol=1e-5)

    after = spv_runtime_info()
    if info["sync2_active"]:
        assert after["sync2_submits"] > before["sync2_submits"]
    assert after["ggml_syncs_skipped"] > before["ggml_syncs_skipped"]


def test_disable_sync2_and_timeline_fallback_subprocess():
    code = """
import numpy as np
import vknumbers as vnp
from vknumbers._backend import (
    completed_spv_timeline,
    spv_runtime_info,
    submit_spv_async,
    wait_spv_timeline,
)

x = vnp.ones((128,), dtype=np.float32)
with vnp.fuse():
    y = x + 3.0
vnp.flush()
np.testing.assert_allclose(y.to_numpy(), np.full((128,), 4.0, dtype=np.float32), atol=1e-5)

with vnp.fuse():
    z = x * 2.0
vnp.flush()
np.testing.assert_allclose(z.to_numpy(), np.full((128,), 2.0, dtype=np.float32), atol=1e-5)

with vnp.fuse():
    w = y + 1.0
t = submit_spv_async()
wait_spv_timeline(t)
assert completed_spv_timeline() >= t
np.testing.assert_allclose(w.to_numpy(), np.full((128,), 5.0, dtype=np.float32), atol=1e-5)

info = spv_runtime_info()
assert info["sync2_active"] is False
assert info["timeline_semaphore_active"] is False
assert info["legacy_submits"] > 0
print("SYNC2_DISABLE_OK")
"""
    proc = _run_subprocess(
        code,
        {
            "VKCASCADE_DISABLE_SYNC2": "1",
            "VKCASCADE_DISABLE_TIMELINE_SEMAPHORE": "1",
        },
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "SYNC2_DISABLE_OK" in proc.stdout


def test_async_transfer_overlap_and_gpu_semaphore_wait():
    n = 1024
    host_x = np.linspace(0.0, 10.0, n, dtype=np.float32)
    host_y = np.linspace(-5.0, 15.0, n, dtype=np.float32)

    x = vnp.array(host_x)
    x_out = vnp.zeros((n,), dtype=np.float32)
    y = vnp.zeros((n,), dtype=np.float32)
    y_out = vnp.zeros((n,), dtype=np.float32)

    vnp.flush()
    before = spv_runtime_info()

    # Kick off compute on x asynchronously
    _add_scalar_default_sg[16](x_out, x, n, 1.5)
    t_compute1 = submit_spv_async()

    # Concurrently enqueue H2D upload on transfer queue for y
    t_upload = y._buf.upload_async(host_y)
    assert t_upload >= 0

    # Immediately launch compute on y without CPU waiting on t_upload (GPU consumes timeline wait)
    _add_scalar_default_sg[16](y_out, y, n, 4.0)
    t_compute2 = submit_spv_async()
    wait_spv_timeline(t_compute2)

    # Async D2H download on transfer queue
    dl_arr, t_dl = y_out._buf.download_async((n,), np.float32)
    transfer_wait(t_dl)
    transfer_wait_all()
    wait_spv_timeline(t_compute1)

    np.testing.assert_allclose(dl_arr, host_y + 4.0, atol=1e-5)
    np.testing.assert_allclose(x_out.to_numpy(), host_x + 1.5, atol=1e-5)

    after = spv_runtime_info()
    assert after["async_transfer_submits"] >= before["async_transfer_submits"] + 2
    assert isinstance(after["dedicated_transfer_queue_active"], bool)


def test_host_image_copy_all_formats():
    info = spv_runtime_info()
    caps = vnp.device_info()["capabilities"]["vulkan_1_4"]
    expected_hic = bool(caps["enabled"] and caps["host_image_copy"])
    assert info["host_image_copy_active"] == expected_hic

    rng = np.random.default_rng(7)
    rgba8_in = rng.integers(0, 256, size=(16, 24, 4), dtype=np.uint8)
    r32f_in = rng.normal(size=(12, 18)).astype(np.float32)
    rgba32f_in = rng.normal(size=(8, 10, 4)).astype(np.float32)

    before_ops = spv_runtime_info()["host_image_copy_ops"]

    with HostImage2D(24, 16, "rgba8_unorm") as img8:
        if expected_hic:
            assert img8.uses_host_copy is True
        img8.upload(rgba8_in)
        got8 = img8.download()
        np.testing.assert_array_equal(got8, rgba8_in)

    with HostImage2D(18, 12, "r32f") as img1f:
        img1f.upload(r32f_in)
        got1f = img1f.download()
        np.testing.assert_allclose(got1f, r32f_in, atol=0.0)

    with HostImage2D(10, 8, "rgba32f") as img4f:
        img4f.upload(rgba32f_in)
        got4f = img4f.download()
        np.testing.assert_allclose(got4f, rgba32f_in, atol=0.0)

    after_ops = spv_runtime_info()["host_image_copy_ops"]
    if expected_hic:
        assert after_ops >= before_ops + 2


def test_host_image_copy_disabled_staging_fallback_subprocess():
    code = """
import numpy as np
from vknumbers._backend import HostImage2D, spv_runtime_info

info = spv_runtime_info()
assert info["host_image_copy_active"] is False

rng = np.random.default_rng(42)
rgba8_in = rng.integers(0, 256, size=(8, 12, 4), dtype=np.uint8)
r32f_in = rng.normal(size=(6, 10)).astype(np.float32)

with HostImage2D(12, 8, "rgba8_unorm") as img8:
    assert img8.uses_host_copy is False
    img8.upload(rgba8_in)
    np.testing.assert_array_equal(img8.download(), rgba8_in)

with HostImage2D(10, 6, "r32f") as img1f:
    assert img1f.uses_host_copy is False
    img1f.upload(r32f_in)
    np.testing.assert_allclose(img1f.download(), r32f_in, atol=0.0)

assert spv_runtime_info()["host_image_copy_ops"] == 0
print("HIC_FALLBACK_OK")
"""
    proc = _run_subprocess(code, {"VKCASCADE_DISABLE_HOST_IMAGE_COPY": "1"})
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "HIC_FALLBACK_OK" in proc.stdout


def test_indirect_compute_dispatch_single_batch():
    prep_glsl = """
#version 450
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) writeonly buffer IndirectBuf { uint args[3]; };
layout(push_constant) uniform PC { uint gx; uint gy; uint gz; } pc;
void main() {
    args[0] = pc.gx;
    args[1] = pc.gy;
    args[2] = pc.gz;
}
"""
    worker_glsl = """
#version 450
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(std430, binding = 0) readonly buffer InBuf { float src[]; };
layout(std430, binding = 1) writeonly buffer OutBuf { float dst[]; };
void main() {
    uint gid = gl_GlobalInvocationID.x;
    dst[gid] = src[gid] + 10.0;
}
"""
    env = resolve_spirv_target_env()
    prep_spv = _compile_glsl_to_spirv(prep_glsl, target_env=env, use_cache=False)
    worker_spv = _compile_glsl_to_spirv(worker_glsl, target_env=env, use_cache=False)

    ind_args = vnp.zeros((3,), dtype=np.int32)
    src_np = np.arange(256, dtype=np.float32)
    src = vnp.array(src_np)
    out = vnp.zeros((256,), dtype=np.float32)

    vnp.flush()
    before_ind = spv_runtime_info()["indirect_dispatches"]

    # Stage 1 writes (3, 1, 1) -> 192 threads -> elements [192..255] remain 0.0
    # Stage 2 runs indirectly inside the exact same command-buffer batch!
    with vnp.batch():
        dispatch_spv_gpu(prep_spv, [ind_args], struct.pack("<III", 3, 1, 1), (1, 1, 1))
        dispatch_spv_indirect_gpu(worker_spv, [src, out], ind_args)

    out_np = out.to_numpy()
    np.testing.assert_allclose(out_np[:192], src_np[:192] + 10.0, atol=1e-5)
    np.testing.assert_allclose(out_np[192:], np.zeros((64,), dtype=np.float32), atol=0.0)
    assert spv_runtime_info()["indirect_dispatches"] == before_ind + 1

    # VulkanKernel.dispatch_indirect integration (2 workgroups = 128 threads)
    k_out = vnp.zeros((256,), dtype=np.float32)
    with vnp.batch():
        dispatch_spv_gpu(prep_spv, [ind_args], struct.pack("<III", 2, 1, 1), (1, 1, 1))
        _add_scalar_default_sg.dispatch_indirect(ind_args, k_out, src, 256, 7.0)

    k_np = k_out.to_numpy()
    np.testing.assert_allclose(k_np[:128], src_np[:128] + 7.0, atol=1e-5)
    np.testing.assert_allclose(k_np[128:], np.zeros((128,), dtype=np.float32), atol=0.0)
    assert spv_runtime_info()["indirect_dispatches"] == before_ind + 2


def test_buffer_device_address_and_zero_descriptor_shader():
    info = vnp.device_info()
    if not info["buffer_device_address"]:
        pytest.skip("Buffer Device Address not enabled on this Vulkan device")

    n = 256
    src_np = np.arange(n, dtype=np.float32)
    src = vnp.array(src_np)
    dst = vnp.zeros((n,), dtype=np.float32)

    assert src.device_address > 0
    assert dst.device_address > 0
    slice_view = src[16:]
    assert slice_view.device_address == src.device_address + 16 * 4

    bda_glsl = """
#version 450
#extension GL_EXT_buffer_reference : enable
#extension GL_EXT_buffer_reference_uvec2 : enable
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer SrcPtr { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer DstPtr { float v[]; };
layout(push_constant) uniform PC {
    uvec2 src_addr;
    uvec2 dst_addr;
    uint n;
} pc;
void main() {
    uint gid = gl_GlobalInvocationID.x;
    if (gid >= pc.n) return;
    SrcPtr s = SrcPtr(pc.src_addr);
    DstPtr d = DstPtr(pc.dst_addr);
    d.v[gid] = s.v[gid] * 3.0 + 7.0;
}
"""
    spv = _compile_glsl_to_spirv(bda_glsl, target_env=resolve_spirv_target_env(), use_cache=False)

    s_addr = slice_view.device_address
    d_addr = dst.device_address
    sub_n = n - 16
    pc = struct.pack(
        "<IIIII",
        s_addr & 0xFFFFFFFF,
        (s_addr >> 32) & 0xFFFFFFFF,
        d_addr & 0xFFFFFFFF,
        (d_addr >> 32) & 0xFFFFFFFF,
        sub_n,
    )
    # Zero descriptors: empty buffer list, pointers passed solely via push constants!
    dispatch_spv_gpu(spv, [], pc, ((sub_n + 63) // 64, 1, 1))
    vnp.flush()

    got = dst.to_numpy()
    np.testing.assert_allclose(got[:sub_n], src_np[16:] * 3.0 + 7.0, atol=1e-5)
    np.testing.assert_allclose(got[sub_n:], np.zeros((16,), dtype=np.float32), atol=0.0)

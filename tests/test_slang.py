"""Integration tests for optional Slang -> SPIR-V compilation and kernel execution."""

from __future__ import annotations

import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np
import pytest
import vknumbers as vnp
import vknumbers.slang as slang_mod
from vknumbers._backend import (
    completed_spv_timeline,
    spv_runtime_info,
    submit_spv_async,
    wait_spv_timeline,
)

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


def test_slang_compiler_info_and_availability():
    assert vnp.is_slang_available() is True
    info = vnp.slang_compiler_info()
    assert info["available"] is True
    assert Path(info["compiler"]).is_file()
    assert info["version"]
    assert info["target_env"] in ("vulkan1.1", "vulkan1.2", "vulkan1.3", "vulkan1.4")
    assert info["spirv_profile"] in ("spirv_1_3", "spirv_1_5", "spirv_1_6")


def test_slang_storage_buffer_saxpy_and_non_main_entry():
    src = """
[[vk::binding(0, 0)]]
StructuredBuffer<float> xBuf;
[[vk::binding(1, 0)]]
RWStructuredBuffer<float> yBuf;

struct SaxpyPush {
    float alpha;
    uint n;
};
[[vk::push_constant]]
SaxpyPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void saxpyMain(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        yBuf[i] = pc.alpha * xBuf[i] + yBuf[i];
    }
}
"""
    k = vnp.slang_kernel(src, entry="saxpyMain", push_fmt="fI")
    assert k.local_size == (64, 1, 1)

    n = 300
    x_np = np.linspace(-2.0, 5.0, n, dtype=np.float32)
    y_np = np.cos(np.arange(n, dtype=np.float32) * 0.1).astype(np.float32)
    x = vnp.array(x_np)
    y = vnp.array(y_np)

    alpha = 2.75
    k[(n + 63) // 64](x, y, alpha, n)
    vnp.flush()

    expected = alpha * x_np + y_np
    np.testing.assert_allclose(y.to_numpy(), expected, rtol=1e-5, atol=1e-5)


def test_slang_disk_cache_and_defines(monkeypatch, tmp_path):
    monkeypatch.setenv("VKNUMPY_SPV_CACHE_DIR", str(tmp_path))
    with slang_mod._SLANG_LOCK:
        slang_mod._SLANG_SPV_MEM_CACHE.clear()

    src = """
[[vk::binding(0, 0)]]
StructuredBuffer<float> aBuf;
[[vk::binding(1, 0)]]
StructuredBuffer<float> bBuf;
[[vk::binding(2, 0)]]
RWStructuredBuffer<float> outBuf;
struct Push { uint n; };
[[vk::push_constant]]
Push pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void opMain(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
#if MODE_ADD
        outBuf[i] = aBuf[i] + bBuf[i];
#else
        outBuf[i] = aBuf[i] - bBuf[i];
#endif
    }
}
"""
    k_add = vnp.slang_kernel(src, entry="opMain", defines={"MODE_ADD": 1}, push_fmt="I")
    k_sub = vnp.slang_kernel(src, entry="opMain", defines={"MODE_ADD": 0}, push_fmt="I")
    assert k_add.spirv_bytes != k_sub.spirv_bytes

    spv_files = list(tmp_path.glob("slang_*.spv"))
    refl_files = list(tmp_path.glob("slang_*.refl.json"))
    assert len(spv_files) >= 2
    assert len(refl_files) >= 2

    def _fail_subprocess(*args, **kwargs):
        raise AssertionError("Expected cache hit without invoking slangc subprocess")

    monkeypatch.setattr(slang_mod.subprocess, "run", _fail_subprocess)

    # First verify in-memory cache hit, then clear memory cache to verify disk cache hit.
    k_add_mem = vnp.slang_kernel(src, entry="opMain", defines={"MODE_ADD": 1}, push_fmt="I")
    assert k_add_mem.spirv_bytes == k_add.spirv_bytes

    with slang_mod._SLANG_LOCK:
        slang_mod._SLANG_SPV_MEM_CACHE.clear()

    k_add_disk = vnp.slang_kernel(src, entry="opMain", defines={"MODE_ADD": 1}, push_fmt="I")
    k_sub_disk = vnp.slang_kernel(src, entry="opMain", defines={"MODE_ADD": 0}, push_fmt="I")
    assert k_add_disk.spirv_bytes == k_add.spirv_bytes
    assert k_sub_disk.spirv_bytes == k_sub.spirv_bytes

    n = 128
    a_np = np.arange(n, dtype=np.float32) * 0.5
    b_np = np.full((n,), 3.0, dtype=np.float32)
    a = vnp.array(a_np)
    b = vnp.array(b_np)
    out_add = vnp.zeros((n,), dtype=np.float32)
    out_sub = vnp.zeros((n,), dtype=np.float32)

    k_add_disk[2](a, b, out_add, n)
    k_sub_disk[2](a, b, out_sub, n)
    vnp.flush()

    np.testing.assert_allclose(out_add.to_numpy(), a_np + b_np, atol=1e-5)
    np.testing.assert_allclose(out_sub.to_numpy(), a_np - b_np, atol=1e-5)


def test_slang_generics_and_multi_entry():
    src = """
T scaleAdd<T : __BuiltinArithmeticType>(T x, T a, T b) {
    return x * a + b;
}

[[vk::binding(0, 0)]]
StructuredBuffer<float> inF32;
[[vk::binding(1, 0)]]
RWStructuredBuffer<float> outF32;

[[vk::binding(0, 0)]]
StructuredBuffer<int> inI32;
[[vk::binding(1, 0)]]
RWStructuredBuffer<int> outI32;

struct Push { uint n; };
[[vk::push_constant]]
Push pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void run_f32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        outF32[i] = scaleAdd<float>(inF32[i], 2.5f, -1.25f);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void run_i32(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        outI32[i] = scaleAdd<int>(inI32[i], 3, 7);
    }
}
"""
    kf = vnp.slang_kernel(src, entry="run_f32", push_fmt="I")
    ki = vnp.slang_kernel(src, entry="run_i32", push_fmt="I")

    n = 192
    xf_np = np.linspace(-4.0, 4.0, n, dtype=np.float32)
    xi_np = np.arange(-20, -20 + n, dtype=np.int32)
    xf = vnp.array(xf_np)
    yf = vnp.zeros((n,), dtype=np.float32)
    xi = vnp.array(xi_np)
    yi = vnp.zeros((n,), dtype=np.int32)

    kf[3](xf, yf, n)
    ki[3](xi, yi, n)
    vnp.flush()

    np.testing.assert_allclose(yf.to_numpy(), xf_np * 2.5 - 1.25, atol=1e-5)
    np.testing.assert_array_equal(yi.to_numpy(), xi_np * 3 + 7)


def test_slang_bda_zero_descriptor_pointers():
    info = vnp.device_info()
    if not info["buffer_device_address"]:
        pytest.skip("Buffer Device Address not enabled on this Vulkan device")

    src = """
struct BdaParams {
    float* a;
    float* b;
    float* out;
    uint n;
};
[[vk::push_constant]]
BdaParams pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void bdaMain(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        pc.out[i] = pc.a[i] * 1.5f + pc.b[i];
    }
}
"""
    k = vnp.slang_kernel(src, entry="bdaMain", push_fmt="QQQI")

    n = 256
    a_np = np.arange(n, dtype=np.float32) * 0.25
    b_np = np.linspace(1.0, 5.0, n, dtype=np.float32)
    a = vnp.array(a_np)
    b = vnp.array(b_np)
    out = vnp.zeros((n,), dtype=np.float32)

    vnp.flush()
    before = spv_runtime_info()

    gx = (n + 63) // 64
    k[gx](a.device_address, b.device_address, out.device_address, n)
    vnp.flush()

    after = spv_runtime_info()
    assert after["push_descriptor_dispatches"] == before["push_descriptor_dispatches"]
    assert after["pool_descriptor_dispatches"] == before["pool_descriptor_dispatches"]

    np.testing.assert_allclose(out.to_numpy(), a_np * 1.5 + b_np, rtol=1e-5, atol=1e-5)


def test_slang_specialization_constants_and_subgroup_control():
    src = """
[[vk::constant_id(0)]]
const uint ADD_VAL = 1u;
[SpecializationConstant]
const float SCALE_VAL = 2.0;

[[vk::binding(0, 0)]]
StructuredBuffer<float> inBuf;
[[vk::binding(1, 0)]]
RWStructuredBuffer<float> outBuf;
[[vk::binding(2, 0)]]
RWStructuredBuffer<int> sgOut;

struct Push { uint n; };
[[vk::push_constant]]
Push pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void specMain(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        outBuf[i] = (inBuf[i] + float(ADD_VAL)) * SCALE_VAL;
        sgOut[i] = int(WaveGetLaneCount());
    }
}
"""
    rt_before = spv_runtime_info()
    min_sg = int(rt_before["min_subgroup_size"])
    full_sg_cap = bool(vnp.device_info()["capabilities"]["vulkan_1_3"]["compute_full_subgroups"])

    k = vnp.slang_kernel(
        src,
        entry="specMain",
        push_fmt="I",
        required_subgroup_size=min_sg,
        require_full_subgroups=full_sg_cap,
    )

    n = 128
    x_np = np.arange(n, dtype=np.float32)
    x = vnp.array(x_np)
    out1 = vnp.zeros((n,), dtype=np.float32)
    out2 = vnp.zeros((n,), dtype=np.float32)
    sg1 = vnp.zeros((n,), dtype=np.int32)
    sg2 = vnp.zeros((n,), dtype=np.int32)

    vnp.flush()
    before_spec = spv_runtime_info()["specialized_pipelines_created"]
    before_sg = spv_runtime_info()["subgroup_size_controlled_pipelines"]

    k[2](x, out1, sg1, n, spec_constants={0: 4, 1: 1.5})
    k[2](x, out2, sg2, n, spec_constants={0: 9, 1: -0.5})
    vnp.flush()

    after = spv_runtime_info()
    assert after["specialized_pipelines_created"] == before_spec + 2
    if rt_before["subgroup_size_control_active"]:
        assert after["subgroup_size_controlled_pipelines"] > before_sg
        assert np.all(sg1.to_numpy() == min_sg)
        assert np.all(sg2.to_numpy() == min_sg)

    np.testing.assert_allclose(out1.to_numpy(), (x_np + 4.0) * 1.5, atol=1e-5)
    np.testing.assert_allclose(out2.to_numpy(), (x_np + 9.0) * (-0.5), atol=1e-5)


def test_slang_autodiff_bwd_diff():
    src = """
[Differentiable]
float targetFn(float x) {
    return x * x * x + 2.0 * sin(x);
}

[[vk::binding(0, 0)]]
StructuredBuffer<float> xBuf;
[[vk::binding(1, 0)]]
RWStructuredBuffer<float> gradBuf;

struct Push { uint n; };
[[vk::push_constant]]
Push pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void gradMain(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        var dp = diffPair(xBuf[i]);
        bwd_diff(targetFn)(dp, 1.0);
        gradBuf[i] = dp.d;
    }
}
"""
    k = vnp.slang_kernel(src, entry="gradMain", push_fmt="I")

    n = 256
    x_np = np.linspace(-2.5, 2.5, n, dtype=np.float32)
    x = vnp.array(x_np)
    grad = vnp.zeros((n,), dtype=np.float32)

    k[(n + 63) // 64](x, grad, n)
    vnp.flush()

    expected_grad = 3.0 * (x_np ** 2) + 2.0 * np.cos(x_np)
    np.testing.assert_allclose(grad.to_numpy(), expected_grad, rtol=1e-4, atol=1e-4)


def test_slang_indirect_dispatch_and_async_batch():
    prep_src = """
[[vk::binding(0, 0)]]
RWStructuredBuffer<uint> indArgs;

struct PrepPush { uint gx; uint gy; uint gz; };
[[vk::push_constant]]
PrepPush pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void writeIndirect(uint3 tid : SV_DispatchThreadID) {
    indArgs[0] = pc.gx;
    indArgs[1] = pc.gy;
    indArgs[2] = pc.gz;
}
"""
    work_src = """
[[vk::binding(0, 0)]]
StructuredBuffer<float> srcBuf;
[[vk::binding(1, 0)]]
RWStructuredBuffer<float> dstBuf;

struct WorkPush { float bias; };
[[vk::push_constant]]
WorkPush pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void addBias(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    dstBuf[i] = srcBuf[i] + pc.bias;
}
"""
    prep_k = vnp.slang_kernel(prep_src, entry="writeIndirect", push_fmt="III")
    work_k = vnp.slang_kernel(work_src, entry="addBias", push_fmt="f")

    ind_buf = vnp.zeros((3,), dtype=np.int32)
    src_np = np.arange(256, dtype=np.float32)
    src = vnp.array(src_np)
    dst_ind = vnp.zeros((256,), dtype=np.float32)

    vnp.flush()
    before_ind = spv_runtime_info()["indirect_dispatches"]

    with vnp.batch():
        prep_k[1](ind_buf, 3, 1, 1)
        work_k.dispatch_indirect(ind_buf, src, dst_ind, 11.5)

    got_ind = dst_ind.to_numpy()
    np.testing.assert_allclose(got_ind[:192], src_np[:192] + 11.5, atol=1e-5)
    np.testing.assert_allclose(got_ind[192:], np.zeros((64,), dtype=np.float32), atol=0.0)
    assert spv_runtime_info()["indirect_dispatches"] == before_ind + 1

    # Chain two async Slang submissions on the timeline semaphore
    mid = vnp.zeros((256,), dtype=np.float32)
    out = vnp.zeros((256,), dtype=np.float32)
    work_k[4](src, mid, 2.0)
    t1 = submit_spv_async()
    work_k[4](mid, out, 3.5)
    t2 = submit_spv_async()
    assert t2 > t1
    wait_spv_timeline(t2)
    assert completed_spv_timeline() >= t2
    np.testing.assert_allclose(out.to_numpy(), src_np + 5.5, atol=1e-5)


def test_slang_file_loading_with_import(tmp_path):
    helper_path = tmp_path / "math_helper.slang"
    helper_path.write_text(
        """
module math_helper;

public float transform(float x) {
    return x * 4.0f - 3.0f;
}
""",
        encoding="utf-8",
    )

    main_path = tmp_path / "main_kernel.slang"
    main_path.write_text(
        """
import math_helper;

[[vk::binding(0, 0)]]
StructuredBuffer<float> inBuf;
[[vk::binding(1, 0)]]
RWStructuredBuffer<float> outBuf;

struct Push { uint n; };
[[vk::push_constant]]
Push pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void computeMain(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        outBuf[i] = transform(inBuf[i]);
    }
}
""",
        encoding="utf-8",
    )

    k = vnp.load_slang_kernel(main_path, entry="computeMain", push_fmt="I")
    assert k.local_size == (64, 1, 1)

    n = 128
    x_np = np.linspace(-1.0, 6.0, n, dtype=np.float32)
    x = vnp.array(x_np)
    out = vnp.zeros((n,), dtype=np.float32)
    k[2](x, out, n)
    vnp.flush()

    np.testing.assert_allclose(out.to_numpy(), x_np * 4.0 - 3.0, atol=1e-5)

    # Confirm helper edit isn't bypassed by stale cache for imported modules
    helper_path.write_text(
        """
module math_helper;

public float transform(float x) {
    return x * 2.0f + 5.0f;
}
""",
        encoding="utf-8",
    )
    k2 = vnp.load_slang_kernel(main_path, entry="computeMain", push_fmt="I")
    out2 = vnp.zeros((n,), dtype=np.float32)
    k2[2](x, out2, n)
    vnp.flush()
    np.testing.assert_allclose(out2.to_numpy(), x_np * 2.0 + 5.0, atol=1e-5)


def test_slang_vulkan_1_3_fallback_subprocess():
    code = """
import numpy as np
import vknumbers as vnp

info = vnp.slang_compiler_info()
assert info["available"] is True
assert info["target_env"] == "vulkan1.3", info
assert info["spirv_profile"] == "spirv_1_6"

src = '''
[[vk::binding(0, 0)]]
StructuredBuffer<float> inp;
[[vk::binding(1, 0)]]
RWStructuredBuffer<float> outp;
struct Push { uint n; float scale; };
[[vk::push_constant]]
Push pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void fallbackMain(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        outp[i] = inp[i] * pc.scale + 1.0f;
    }
}
'''

k = vnp.slang_kernel(src, entry="fallbackMain", push_fmt="If")
n = 150
x_np = np.arange(n, dtype=np.float32)
x = vnp.array(x_np)
y = vnp.zeros((n,), dtype=np.float32)
k[(n + 63) // 64](x, y, n, 2.5)
vnp.flush()
np.testing.assert_allclose(y.to_numpy(), x_np * 2.5 + 1.0, atol=1e-5)
print("SLANG_VK13_OK")
"""
    proc = _run_subprocess(code, {"VKCASCADE_MAX_API_VERSION": "1.3"})
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "SLANG_VK13_OK" in proc.stdout

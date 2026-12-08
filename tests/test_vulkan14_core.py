"""Comprehensive tests for all 5 Vulkan 1.4 Core Compute Features:
- VK_KHR_shader_subgroup_rotate (+ clustered) in vknumbers.cub & vktime FFT
- VK_KHR_shader_float_controls2 & VK_KHR_shader_expect_assume across fuse, @vnp.kernel, and SlangKernel
- VK_KHR_global_priority query, selection, and fallback
- VK_EXT_pipeline_robustness (bounds / off / default modes)
- VK_EXT_host_image_copy integrated into vkshader
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest
import vknumbers as vnp
import vkshader as vks
import vktime
from vknumbers import assume, cub, expect, global_id_x
from vknumbers._backend import dispatch_spv_gpu, spv_runtime_info
from vknumbers._spirv_rewrite import apply_float_controls2, has_expect_assume, has_float_controls2
from vknumbers.kernel import _compile_glsl_to_spirv, resolve_spirv_target_env

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGES_DIR = _REPO_ROOT / "packages"
_VALIDATION_RE = re.compile(r"Validation Error:|VUID-[A-Za-z0-9_-]+", re.IGNORECASE)


def _run_subprocess(
    code: str,
    env_overrides: dict[str, str | None],
    *,
    script_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_PACKAGES_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(_PACKAGES_DIR)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    if script_path is not None:
        script_path.write_text(code, encoding="utf-8")
        cmd = [sys.executable, str(script_path)]
    else:
        cmd = [sys.executable, "-c", code]
    proc = subprocess.run(
        cmd,
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    bad = [line for line in proc.stderr.splitlines() if _VALIDATION_RE.search(line)]
    assert not bad, "Vulkan validation layer reported error(s) in subprocess:\n" + "\n".join(bad)
    return proc


def test_subgroup_rotate_cub_scan_and_disable_fallback():
    rt = spv_runtime_info()
    caps14 = vnp.device_info()["capabilities"]["vulkan_1_4"]
    if caps14["enabled"] and caps14["shader_subgroup_rotate"]:
        assert rt["subgroup_rotate_active"] is True
        assert cub.uses_subgroup_rotate() is True
    else:
        assert cub.uses_subgroup_rotate() == rt["subgroup_rotate_active"]

    for n in (7, 1024, 1025, 20_000):
        rng = np.random.default_rng(n + 77)
        xi = rng.integers(-500, 500, size=n, dtype=np.int32)
        xf = rng.uniform(-10.0, 10.0, size=n).astype(np.float32)
        gi, gf = vnp.asarray(xi), vnp.asarray(xf)

        np.testing.assert_array_equal(cub.inclusive_scan(gi, "add").to_numpy(), np.cumsum(xi).astype(np.int32))
        ex = cub.exclusive_scan(gi, "add").to_numpy()
        assert ex[0] == 0
        np.testing.assert_array_equal(ex[1:], np.cumsum(xi)[:-1].astype(np.int32))
        np.testing.assert_array_equal(cub.inclusive_scan(gi, "max").to_numpy(), np.maximum.accumulate(xi))
        np.testing.assert_array_equal(cub.inclusive_scan(gi, "min").to_numpy(), np.minimum.accumulate(xi))

        ex_max = cub.exclusive_scan(gi, "max").to_numpy()
        assert ex_max[0] == -2**31
        np.testing.assert_array_equal(ex_max[1:], np.maximum.accumulate(xi)[:-1])

        np.testing.assert_allclose(
            cub.inclusive_scan(gf, "add").to_numpy(),
            np.cumsum(xf.astype(np.float64)),
            atol=1e-2 * max(1.0, (n ** 0.5) / 30.0),
        )
        np.testing.assert_allclose(cub.inclusive_scan(gf, "min").to_numpy(), np.minimum.accumulate(xf), atol=1e-5)
        np.testing.assert_allclose(cub.inclusive_scan(gf, "max").to_numpy(), np.maximum.accumulate(xf), atol=1e-5)

    # Subprocess fallback when VKCASCADE_DISABLE_SUBGROUP_ROTATE=1
    code = """
import numpy as np, vknumbers as vnp
from vknumbers import cub
from vknumbers._backend import spv_runtime_info

assert spv_runtime_info()["subgroup_rotate_active"] is False
assert cub.uses_subgroup_rotate() is False
xi = np.arange(1, 2500, dtype=np.int32)
gi = vnp.asarray(xi)
np.testing.assert_array_equal(cub.inclusive_scan(gi, "add").to_numpy(), np.cumsum(xi).astype(np.int32))
np.testing.assert_array_equal(cub.exclusive_scan(gi, "add").to_numpy()[1:], np.cumsum(xi)[:-1].astype(np.int32))
print("CUB_DISABLE_SGR_OK")
"""
    proc = _run_subprocess(code, {"VKCASCADE_DISABLE_SUBGROUP_ROTATE": "1"})
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "CUB_DISABLE_SGR_OK" in proc.stdout


def test_subgroup_rotate_clustered_vktime_fft_and_periodogram():
    rt = spv_runtime_info()
    caps14 = vnp.device_info()["capabilities"]["vulkan_1_4"]
    if caps14["enabled"] and caps14["shader_subgroup_rotate_clustered"]:
        assert rt["subgroup_rotate_clustered_active"] is True
        assert vktime.fft_uses_subgroup_rotate() is True
    else:
        assert vktime.fft_uses_subgroup_rotate() == rt["subgroup_rotate_clustered_active"]

    rng = np.random.default_rng(42)
    for n in (2, 16, 64, 256, 2048):
        xr = rng.standard_normal(n).astype(np.float32)
        xi = rng.standard_normal(n).astype(np.float32)

        ref = np.fft.fft(xr.astype(np.float64) + 1j * xi.astype(np.float64))
        gr, gi = vktime.fft(xr, xi)
        np.testing.assert_allclose(gr.to_numpy(), ref.real, atol=1e-2, rtol=1e-3)
        np.testing.assert_allclose(gi.to_numpy(), ref.imag, atol=1e-2, rtol=1e-3)

        ir, ii = vktime.ifft(gr, gi)
        np.testing.assert_allclose(ir.to_numpy(), xr, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(ii.to_numpy(), xi, atol=1e-4, rtol=1e-4)

        rr, ri = vktime.rfft(xr)
        rref = np.fft.rfft(xr.astype(np.float64))
        np.testing.assert_allclose(rr.to_numpy(), rref.real, atol=1e-2, rtol=1e-3)
        np.testing.assert_allclose(ri.to_numpy(), rref.imag, atol=1e-2, rtol=1e-3)

    # Power-of-2 periodogram runs 100% on GPU
    t = np.arange(256, dtype=np.float32)
    sig = 3.0 * np.sin(2.0 * np.pi * t / 16.0) + 1.5 * np.cos(2.0 * np.pi * t / 32.0)
    freqs, power_g = vktime.periodogram(sig, sample_rate=1.0)
    centered = sig.astype(np.float64) - np.mean(sig.astype(np.float64))
    ref_pow = (np.abs(np.fft.rfft(centered)) ** 2) / 256.0
    np.testing.assert_allclose(power_g.to_numpy(), ref_pow, atol=1e-2, rtol=1e-3)
    peak_f = float(freqs[int(np.argmax(power_g.to_numpy()))])
    np.testing.assert_allclose(peak_f, 1.0 / 16.0, atol=1e-4)

    with pytest.raises(ValueError, match="power-of-2"):
        vktime.fft(np.ones(100, dtype=np.float32))

    # Subprocess fallback when VKCASCADE_DISABLE_SUBGROUP_ROTATE=1
    code = """
import numpy as np, vktime
from vknumbers._backend import spv_runtime_info

assert spv_runtime_info()["subgroup_rotate_clustered_active"] is False
assert vktime.fft_uses_subgroup_rotate() is False
rng = np.random.default_rng(9)
xr = rng.standard_normal(256).astype(np.float32)
ref = np.fft.fft(xr)
gr, gi = vktime.fft(xr)
np.testing.assert_allclose(gr.to_numpy(), ref.real, atol=1e-2, rtol=1e-3)
np.testing.assert_allclose(gi.to_numpy(), ref.imag, atol=1e-2, rtol=1e-3)
ir, ii = vktime.ifft(gr, gi)
np.testing.assert_allclose(ir.to_numpy(), xr, atol=1e-4, rtol=1e-4)
np.testing.assert_allclose(ii.to_numpy(), 0.0, atol=1e-4)
print("FFT_DISABLE_SGR_OK")
"""
    proc = _run_subprocess(code, {"VKCASCADE_DISABLE_SUBGROUP_ROTATE": "1"})
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "FFT_DISABLE_SGR_OK" in proc.stdout


def test_float_controls2_and_expect_assume_fuse_kernel_slang(tmp_path):
    rt = spv_runtime_info()

    # 1. Binary rewriter + spirv-val verification
    sample_glsl = """#version 450
#extension GL_EXT_expect_assume : require
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer A { float a[]; };
layout(set = 0, binding = 1) writeonly buffer B { float b[]; };
layout(push_constant) uniform PC { int n; } pc;
void main() {
    int i = int(gl_GlobalInvocationID.x);
    assumeEXT(pc.n > 0);
    if (!expectEXT(i < pc.n, true)) return;
    b[i] = a[i] * 2.0 + 1.0;
}
"""
    raw_spv = _compile_glsl_to_spirv(sample_glsl, target_env=resolve_spirv_target_env(), use_cache=False)
    assert has_expect_assume(raw_spv) is True
    spirv_val = shutil.which("spirv-val")
    for mode, expected_mask in (("strict", 0x0), ("contract", 0x10000), ("fast", 0x7000F)):
        rw = apply_float_controls2(raw_spv, mode)
        assert has_float_controls2(rw) == expected_mask
        if spirv_val:
            sp = tmp_path / f"fc_{mode}.spv"
            sp.write_bytes(rw)
            r = subprocess.run([spirv_val, "--target-env", resolve_spirv_target_env(), str(sp)], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr

    # 2. @vnp.kernel with fp_mode="strict", expect_assume=True, assume()/expect()
    @vnp.kernel(local_size=64, fp_mode="strict", expect_assume=True)
    def strict_kernel(out, a, b, n: int):
        i = global_id_x()
        assume(n > 0)
        if expect(i < n, True):
            s = a[i] + b[i]
            out[i] = s - a[i]

    if rt["expect_assume_active"]:
        assert has_expect_assume(strict_kernel.spirv_bytes) is True
    if rt["float_controls2_active"]:
        assert has_float_controls2(strict_kernel.spirv_bytes) == 0x0

    a_np = np.array([np.nan, -0.0, 0.0, 1e10, -2.5], dtype=np.float32)
    b_np = np.array([1.0, -0.0, 0.0, 1.0, 3.25], dtype=np.float32)
    a = vnp.array(a_np)
    b = vnp.array(b_np)
    out = vnp.zeros((5,), dtype=np.float32)
    strict_kernel[1](out, a, b, 5)
    vnp.flush()
    got = out.to_numpy()
    assert np.isnan(got[0])
    np.testing.assert_allclose(got[4], 3.25, atol=1e-5)

    # 3. vnp.fuse with fp_mode & expect_assume
    x_np = np.linspace(-2.0, 3.0, 128, dtype=np.float32)
    x = vnp.array(x_np)
    with vnp.fuse(fp_mode="strict", expect_assume=True) as f_strict:
        y_strict = x * 2.5 + 1.0
    assert f_strict.last_glsl is not None
    if rt["expect_assume_active"]:
        assert "assumeEXT" in f_strict.last_glsl
        assert "expectEXT" in f_strict.last_glsl
    np.testing.assert_allclose(y_strict.to_numpy(), x_np * 2.5 + 1.0, atol=1e-5)

    @vnp.fuse(fp_mode="fast")
    def fuse_fast_fn(t):
        return (t + 0.5) * 3.0

    y_fast = fuse_fast_fn(x)
    np.testing.assert_allclose(y_fast.to_numpy(), (x_np + 0.5) * 3.0, atol=1e-5)

    # 4. SlangKernel with fp_mode
    slang_src = """
[[vk::binding(0, 0)]] StructuredBuffer<float> inp;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> outp;
struct PC { uint n; };
[[vk::push_constant]] PC pc;
[shader("compute")] [numthreads(64, 1, 1)]
void fcSlang(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i < pc.n) {
        outp[i] = (inp[i] + 1.5f) * 2.0f;
    }
}
"""
    ks = vnp.slang_kernel(slang_src, entry="fcSlang", fp_mode="strict", push_fmt="I")
    kf = vnp.slang_kernel(slang_src, entry="fcSlang", fp_mode="fast", push_fmt="I")
    if rt["float_controls2_active"]:
        assert has_float_controls2(ks.spirv_bytes) == 0x0
        assert has_float_controls2(kf.spirv_bytes) == 0x7000F
    os_buf = vnp.zeros((128,), dtype=np.float32)
    of_buf = vnp.zeros((128,), dtype=np.float32)
    ks[2](x, os_buf, 128)
    kf[2](x, of_buf, 128)
    vnp.flush()
    np.testing.assert_allclose(os_buf.to_numpy(), (x_np + 1.5) * 2.0, atol=1e-5)
    np.testing.assert_allclose(of_buf.to_numpy(), (x_np + 1.5) * 2.0, atol=1e-5)

    # 5. Subprocess fallback with VKCASCADE_DISABLE_FLOAT_CONTROLS2=1 + VKCASCADE_DISABLE_EXPECT_ASSUME=1
    code = """
import numpy as np, vknumbers as vnp
from vknumbers import assume, expect, global_id_x
from vknumbers._backend import spv_runtime_info

rt = spv_runtime_info()
assert rt["float_controls2_active"] is False
assert rt["expect_assume_active"] is False

@vnp.kernel(local_size=64, fp_mode="strict", expect_assume=True)
def fb_kernel(out, inp, n: int):
    i = global_id_x()
    assume(n > 0)
    if expect(i < n, True):
        v = inp[i] * 2.0 + 1.0
        out[i] = v

assert "precise float" in fb_kernel.glsl
assert "assumeEXT" not in fb_kernel.glsl

x = vnp.array(np.arange(64, dtype=np.float32))
o = vnp.zeros((64,), dtype=np.float32)
fb_kernel[1](o, x, 64)
vnp.flush()
np.testing.assert_allclose(o.to_numpy(), np.arange(64, dtype=np.float32) * 2.0 + 1.0, atol=1e-5)

with vnp.fuse(fp_mode="strict", expect_assume=True) as ctx:
    y = x + 3.0
assert "assumeEXT" not in ctx.last_glsl
np.testing.assert_allclose(y.to_numpy(), np.arange(64, dtype=np.float32) + 3.0, atol=1e-5)
print("FC2_EA_DISABLE_OK")
"""
    proc = _run_subprocess(
        code,
        {"VKCASCADE_DISABLE_FLOAT_CONTROLS2": "1", "VKCASCADE_DISABLE_EXPECT_ASSUME": "1"},
        script_path=tmp_path / "fc2_ea_disable.py",
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "FC2_EA_DISABLE_OK" in proc.stdout


def test_global_priority_query_and_selection_subprocesses():
    rt = spv_runtime_info()
    supported = rt["supported_global_priorities"]
    assert "medium" in supported
    assert rt["compute_queue_global_priority"] in ("low", "medium", "high", "realtime")

    for req in ("low", "medium", "high"):
        code = f"""
import numpy as np, vknumbers as vnp
from vknumbers._backend import spv_runtime_info

info = spv_runtime_info()
sup = info["supported_global_priorities"]
prio = info["compute_queue_global_priority"]
if {req!r} == "low":
    expected = "low" if (info["global_priority_active"] and "low" in sup) else "medium"
    assert prio == expected, (prio, expected, sup)
elif {req!r} == "medium":
    assert prio == "medium", prio
else:
    # high may either succeed or gracefully downgrade to medium on VK_ERROR_NOT_PERMITTED / unsupported
    assert prio in ("high", "medium"), (prio, sup)

a = vnp.ones((128,), dtype=np.float32)
with vnp.fuse():
    b = a * 2.0 + 3.0
np.testing.assert_allclose(b.to_numpy(), np.full((128,), 5.0, dtype=np.float32), atol=1e-5)
print("PRIO_OK", {req!r}, prio)
"""
        proc = _run_subprocess(code, {"VKCASCADE_QUEUE_PRIORITY": req})
        assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        assert f"PRIO_OK {req}" in proc.stdout


def test_pipeline_robustness_bounds_and_disabled_modes():
    glsl = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer In { float a[]; };
layout(set = 0, binding = 1) writeonly buffer Out { float b[]; };
layout(push_constant) uniform PC { uint n; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.n) b[i] = a[i] * 3.0 + 1.0;
}
"""
    spv = _compile_glsl_to_spirv(glsl, target_env=resolve_spirv_target_env(), use_cache=False)

    n = 128
    x_np = np.arange(n, dtype=np.float32)
    x = vnp.array(x_np)
    out_b = vnp.zeros((n,), dtype=np.float32)
    out_o = vnp.zeros((n,), dtype=np.float32)
    out_r = vnp.zeros((n,), dtype=np.float32)

    vnp.flush()
    before = spv_runtime_info()

    dispatch_spv_gpu(spv, [x, out_b], struct.pack("<I", n), (2, 1, 1), robustness="bounds")
    dispatch_spv_gpu(spv, [x, out_o], struct.pack("<I", n), (2, 1, 1), robustness="off")
    # Repeat bounds call must hit dyn_cache cleanly
    dispatch_spv_gpu(spv, [x, out_r], struct.pack("<I", n), (2, 1, 1), robustness="bounds")
    vnp.flush()

    after = spv_runtime_info()
    if before["pipeline_robustness_active"]:
        assert after["robust_bounds_pipelines_created"] == before["robust_bounds_pipelines_created"] + 1
        assert after["robust_disabled_pipelines_created"] == before["robust_disabled_pipelines_created"] + 1

    np.testing.assert_allclose(out_b.to_numpy(), x_np * 3.0 + 1.0, atol=1e-5)
    np.testing.assert_allclose(out_o.to_numpy(), x_np * 3.0 + 1.0, atol=1e-5)
    np.testing.assert_allclose(out_r.to_numpy(), x_np * 3.0 + 1.0, atol=1e-5)

    # @vnp.kernel + vnp.fuse + SlangKernel wiring
    @vnp.kernel(local_size=64, robustness="bounds")
    def kr(dst, src, k_n: int):
        i = global_id_x()
        if i < k_n:
            dst[i] = src[i] + 2.0

    kr_out = vnp.zeros((n,), dtype=np.float32)
    kr[2](kr_out, x, n)
    np.testing.assert_allclose(kr_out.to_numpy(), x_np + 2.0, atol=1e-5)

    with vnp.fuse(robustness="off"):
        fy = x * 2.0
    np.testing.assert_allclose(fy.to_numpy(), x_np * 2.0, atol=1e-5)

    sk = vnp.slang_kernel(
        """
[[vk::binding(0, 0)]] StructuredBuffer<float> inp;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> outp;
struct PC { uint n; };
[[vk::push_constant]] PC pc;
[shader("compute")] [numthreads(64, 1, 1)]
void robMain(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.n) outp[tid.x] = inp[tid.x] - 4.0f;
}
""",
        entry="robMain",
        push_fmt="I",
        robustness="bounds",
    )
    sk_out = vnp.zeros((n,), dtype=np.float32)
    sk[2](x, sk_out, n)
    vnp.flush()
    np.testing.assert_allclose(sk_out.to_numpy(), x_np - 4.0, atol=1e-5)

    with pytest.raises(ValueError, match="Unsupported robustness"):
        dispatch_spv_gpu(spv, [x, out_b], struct.pack("<I", n), (2, 1, 1), robustness="bogus")

    # Subprocess with VKCASCADE_PIPELINE_ROBUSTNESS=bounds + VKCASCADE_DISABLE_PIPELINE_ROBUSTNESS=1
    proc_env = _run_subprocess(
        """
import numpy as np, vknumbers as vnp
from vknumbers._backend import spv_runtime_info

with vnp.fuse():
    z = vnp.ones((64,), dtype=np.float32) + 2.0
np.testing.assert_allclose(z.to_numpy(), np.full((64,), 3.0, dtype=np.float32), atol=1e-5)
info = spv_runtime_info()
if info["pipeline_robustness_active"]:
    assert info["robust_bounds_pipelines_created"] >= 1
print("PR_ENV_OK")
""",
        {"VKCASCADE_PIPELINE_ROBUSTNESS": "bounds"},
    )
    assert proc_env.returncode == 0, f"STDERR:\n{proc_env.stderr}\nSTDOUT:\n{proc_env.stdout}"
    assert "PR_ENV_OK" in proc_env.stdout

    proc_dis = _run_subprocess(
        """
import numpy as np, vknumbers as vnp
from vknumbers._backend import spv_runtime_info

assert spv_runtime_info()["pipeline_robustness_active"] is False
with vnp.fuse(robustness="bounds"):
    z = vnp.ones((64,), dtype=np.float32) + 4.0
np.testing.assert_allclose(z.to_numpy(), np.full((64,), 5.0, dtype=np.float32), atol=1e-5)
assert spv_runtime_info()["robust_bounds_pipelines_created"] == 0
print("PR_DIS_OK")
""",
        {"VKCASCADE_DISABLE_PIPELINE_ROBUSTNESS": "1"},
    )
    assert proc_dis.returncode == 0, f"STDERR:\n{proc_dis.stderr}\nSTDOUT:\n{proc_dis.stdout}"
    assert "PR_DIS_OK" in proc_dis.stdout


def test_vkshader_host_image_copy_pipeline_and_fallback():
    rt_before = spv_runtime_info()
    rng = np.random.default_rng(19)
    rgba = rng.integers(0, 256, size=(48, 64, 4), dtype=np.uint8)

    g_hic = vks.upload_rgba_gpu(rgba, use_host_image_copy=True)
    g_raw = vks.upload_rgba_gpu(rgba, use_host_image_copy=False)
    np.testing.assert_array_equal(g_hic.to_numpy(), g_raw.to_numpy())

    out_hic = vks.download_rgba_gpu(g_hic, use_host_image_copy=True)
    out_raw = vks.download_rgba_gpu(g_raw, use_host_image_copy=False)
    np.testing.assert_array_equal(out_hic, rgba)
    np.testing.assert_array_equal(out_raw, rgba)

    io_before = vks.image_io_info()
    ops_before = spv_runtime_info()["host_image_copy_ops"]

    # Full shade() + hdr_bloom() + render_3d() pipelines
    x = vnp.array(rng.uniform(-5.0, 5.0, size=5000).astype(np.float32))
    y = vnp.array(rng.uniform(-5.0, 5.0, size=5000).astype(np.float32))
    z = vnp.array(rng.uniform(0.0, 10.0, size=5000).astype(np.float32))
    cvs = vks.Canvas(64, 48, x_range=(-5.0, 5.0), y_range=(-5.0, 5.0))
    agg = cvs.points({"x": x, "y": y}, "x", "y")
    img_auto = vks.shade(agg, how="eq_hist", basemap=None)
    bloom_img = vks.hdr_bloom(img_auto, intensity=1.2)
    img_3d = vks.render_3d({"x": x, "y": y, "z": z}, "x", "y", "z", width=64, height=48, basemap=None)
    assert img_3d.rgba.shape == (48, 64, 4)

    io_after = vks.image_io_info()
    if rt_before["host_image_copy_active"]:
        assert io_after["downloads"] > io_before["downloads"]
        assert spv_runtime_info()["host_image_copy_ops"] > ops_before
    else:
        assert io_after["downloads"] == io_before["downloads"]
        assert spv_runtime_info()["host_image_copy_ops"] == ops_before

    # Compare shade/bloom parity against explicit buffer fallback
    bloom_hic = vks.hdr_bloom(rgba)
    bloom_ref = vks.download_rgba_gpu(
        vks.hdr_bloom(vks.upload_rgba_gpu(rgba, use_host_image_copy=False)),
        use_host_image_copy=False,
    )
    np.testing.assert_array_equal(bloom_hic, bloom_ref)

    # Subprocess with VKCASCADE_DISABLE_HOST_IMAGE_COPY=1
    proc = _run_subprocess(
        """
import numpy as np, vknumbers as vnp, vkshader as vks
from vknumbers._backend import spv_runtime_info

assert spv_runtime_info()["host_image_copy_active"] is False
assert vks.image_io_info()["host_image_copy_active"] is False

rng = np.random.default_rng(7)
x = vnp.array(rng.uniform(-5.0, 5.0, size=1000).astype(np.float32))
y = vnp.array(rng.uniform(-5.0, 5.0, size=1000).astype(np.float32))
cvs = vks.Canvas(32, 32, x_range=(-5.0, 5.0), y_range=(-5.0, 5.0))
img = vks.shade(cvs.points({"x": x, "y": y}, "x", "y"), basemap=None)
bloomed = vks.hdr_bloom(img)
assert bloomed.rgba.shape == (32, 32, 4)
assert spv_runtime_info()["host_image_copy_ops"] == 0
print("VKSHADER_HIC_DISABLE_OK")
""",
        {"VKCASCADE_DISABLE_HOST_IMAGE_COPY": "1"},
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "VKSHADER_HIC_DISABLE_OK" in proc.stdout

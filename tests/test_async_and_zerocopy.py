"""Tests for #2 (async SPIR-V command-buffer batching in libvknumpy) and #3 (zero-copy native SPIR-V replacing ncnn)."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import vknumbers as vnp
from vknumbers._backend import lib, spv_runtime_info


def test_async_spv_batching_chain_and_auto_flush():
    x_np = np.linspace(0.1, 2.0, 2048, dtype=np.float32)
    cur = vnp.array(x_np)

    # Chain 12 separate SPIR-V dispatches inside ONE Vulkan command buffer
    with vnp.batch():
        for _ in range(12):
            with vnp.fuse():
                cur = cur + 1.0
        # All 12 dispatches should be queued in the single open command buffer!
        assert lib().vkn_spv_pending() == 12

    # Exiting the batch flushes automatically
    assert lib().vkn_spv_pending() == 0
    np.testing.assert_allclose(cur.to_numpy(), x_np + 12.0, rtol=1e-5, atol=1e-5)


def test_async_batch_auto_flushes_on_cpu_read_and_ggml_crossover():
    rng = np.random.default_rng(42)
    A_np = rng.normal(size=(32, 32)).astype(np.float32)
    B_np = rng.normal(size=(32, 32)).astype(np.float32)
    A, B = vnp.array(A_np), vnp.array(B_np)

    with vnp.batch():
        with vnp.fuse():
            C = vnp.relu(A + 0.25)
        assert lib().vkn_spv_pending() == 1
        # Crossing into ggml matmul must auto-flush so ggml sees the written buffer
        D = C @ B
        assert lib().vkn_spv_pending() == 0

    np.testing.assert_allclose(D.to_numpy(), np.maximum(A_np + 0.25, 0.0) @ B_np, rtol=1e-4, atol=1e-4)

    # Also verify mid-batch CPU read (.to_numpy()) auto-flushes cleanly
    with vnp.batch():
        with vnp.fuse():
            E = A * 2.0
        assert lib().vkn_spv_pending() == 1
        e_np = E.to_numpy()
        assert lib().vkn_spv_pending() == 0
    np.testing.assert_allclose(e_np, A_np * 2.0, rtol=1e-5, atol=1e-5)


def test_zerocopy_native_spirv_former_ncnn_ops():
    rng = np.random.default_rng(99)
    a_np = rng.uniform(0.2, 2.5, size=(64, 128)).astype(np.float32)
    b_np = rng.uniform(0.2, 2.5, size=(64, 128)).astype(np.float32)
    u_np = rng.uniform(-0.9, 0.9, size=(64, 128)).astype(np.float32)

    a, b, u = vnp.array(a_np), vnp.array(b_np), vnp.array(u_np)

    # Warm caches first, then verify ZERO host uploads/downloads during execution
    _ = vnp.power(a, b)
    _ = vnp.arctan2(a, b)
    _ = vnp.fmod(a, b)
    _ = vnp.floor_divide(a, b)
    _ = vnp.logaddexp(a, b)
    _ = vnp.arcsin(u)
    _ = vnp.arccos(u)
    _ = vnp.arctan(u)
    _ = vnp.arcsinh(u)
    _ = vnp.max(a, axis=-1)
    _ = vnp.min(a, axis=-1)
    _ = vnp.prod(a[:, :8], axis=-1)

    with vnp.profile_memory("zero-copy former ncnn ops") as prof:
        r_pow = vnp.power(a, b)
        r_at2 = vnp.arctan2(a, b)
        r_fmd = vnp.fmod(a, b)
        r_fdiv = vnp.floor_divide(a, b)
        r_lae = vnp.logaddexp(a, b)
        r_asin = vnp.arcsin(u)
        r_acos = vnp.arccos(u)
        r_atan = vnp.arctan(u)
        r_asinh = vnp.arcsinh(u)
        r_max = vnp.max(a, axis=-1)
        r_min = vnp.min(a, axis=-1)
        r_max_all = vnp.max(a)
        r_min_all = vnp.min(a)

    # 100% zero-copy in VRAM: zero host uploads or downloads!
    assert prof["upload_mb"] == 0.0
    assert prof["download_mb"] == 0.0

    np.testing.assert_allclose(r_pow.to_numpy(), np.power(a_np, b_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r_at2.to_numpy(), np.arctan2(a_np, b_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r_fmd.to_numpy(), np.fmod(a_np, b_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r_fdiv.to_numpy(), np.floor_divide(a_np, b_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r_lae.to_numpy(), np.logaddexp(a_np, b_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r_asin.to_numpy(), np.arcsin(u_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r_acos.to_numpy(), np.arccos(u_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r_atan.to_numpy(), np.arctan(u_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r_asinh.to_numpy(), np.arcsinh(u_np), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r_max.to_numpy(), np.max(a_np, axis=-1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r_min.to_numpy(), np.min(a_np, axis=-1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(float(r_max_all.item()), float(np.max(a_np)), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(float(r_min_all.item()), float(np.min(a_np)), rtol=1e-5, atol=1e-5)


def test_push_descriptors_break_256_batch_cap_and_runtime_info():
    rt_before = spv_runtime_info()
    dev_info = vnp.device_info()

    if dev_info.get("push_descriptor") and os.environ.get("VKCASCADE_DISABLE_PUSH_DESCRIPTORS") != "1":
        assert rt_before["push_descriptor_active"] is True
        assert rt_before["max_push_descriptors"] >= 32

    x_np = np.linspace(0.5, 2.5, 1024, dtype=np.float32)
    cur = vnp.array(x_np)

    # Warm the "+ 1.0" fused pipeline once and flush before measuring batch counters
    with vnp.fuse():
        _ = cur + 1.0
    vnp.flush()
    assert int(lib().vkn_spv_pending()) == 0
    rt_warm = spv_runtime_info()

    # Chain 320 dispatches (> legacy 256 cap!) inside a single vnp.batch()
    with vnp.batch():
        for _ in range(320):
            with vnp.fuse():
                cur = cur + 1.0
        pending = int(lib().vkn_spv_pending())
        if rt_before["push_descriptor_active"]:
            assert pending == 320, f"expected 320 pending with push descriptors, got {pending}"
        else:
            assert 0 < pending < 256, f"expected pool auto-flush at 256, got {pending}"

    assert int(lib().vkn_spv_pending()) == 0
    np.testing.assert_allclose(cur.to_numpy(), x_np + 320.0, rtol=1e-4, atol=1e-4)

    rt_after = spv_runtime_info()
    if rt_before["push_descriptor_active"]:
        assert rt_after["push_descriptor_dispatches"] - rt_warm["push_descriptor_dispatches"] >= 320
        assert rt_after["pool_descriptor_dispatches"] - rt_warm["pool_descriptor_dispatches"] == 0
    else:
        assert rt_after["pool_descriptor_dispatches"] - rt_warm["pool_descriptor_dispatches"] >= 320


def test_inline_shader_modules_and_persistent_pipeline_cache_roundtrip(tmp_path):
    repo_root = Path(__file__).resolve().parent.parent
    pkgs_dir = repo_root / "packages"
    script = tmp_path / "pipeline_cache_probe.py"
    script.write_text(
        """
import json
import os
import numpy as np
import vknumbers as vnp
from vknumbers import global_id_x
from vknumbers._backend import spv_runtime_info

@vnp.kernel(local_size=(64, 1, 1))
def k_scale2(out, inp, n: int):
    i = global_id_x()
    if i < n:
        out[i] = inp[i] * 2.0 + 1.0

x_np = np.arange(32, dtype=np.float32)
x = vnp.array(x_np)
out = vnp.zeros((32,), dtype=np.float32)
k_scale2[1](out, x, 32)
np.testing.assert_allclose(out.to_numpy(), x_np * 2.0 + 1.0, atol=1e-5)

with vnp.fuse():
    z = (x * 3.0) - 0.5
np.testing.assert_allclose(z.to_numpy(), x_np * 3.0 - 0.5, atol=1e-5)

rt = spv_runtime_info()
info = vnp.device_info()
assert rt["pipeline_cache_active"] is True
m5_en = bool(info["capabilities"]["vulkan_1_4"]["maintenance5_enabled"])
if m5_en and os.environ.get("VKCASCADE_DISABLE_INLINE_SHADER_MODULES") != "1":
    assert rt["inline_shader_module_active"] is True
    assert rt["inline_pipelines_created"] > 0
print(json.dumps(rt))
""",
        encoding="utf-8",
    )

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkgs_dir}{os.pathsep}{existing_pp}" if existing_pp else str(pkgs_dir)
    env["VKNUMPY_PIPELINE_CACHE_DIR"] = str(tmp_path)

    import json

    p1 = subprocess.run([sys.executable, str(script)], cwd=str(repo_root), env=env, capture_output=True, text=True, check=False)
    assert p1.returncode == 0, f"Run 1 failed:\nSTDOUT:\n{p1.stdout}\nSTDERR:\n{p1.stderr}"
    rt1 = json.loads(p1.stdout.strip().splitlines()[-1])
    assert rt1["pipeline_cache_loaded_bytes"] == 0

    bins = list(tmp_path.glob("vkn_pc_*.bin"))
    assert len(bins) == 1 and bins[0].stat().st_size > 0, f"Expected pipeline cache file in {tmp_path}, got {bins}"

    p2 = subprocess.run([sys.executable, str(script)], cwd=str(repo_root), env=env, capture_output=True, text=True, check=False)
    assert p2.returncode == 0, f"Run 2 failed:\nSTDOUT:\n{p2.stdout}\nSTDERR:\n{p2.stderr}"
    rt2 = json.loads(p2.stdout.strip().splitlines()[-1])
    assert rt2["pipeline_cache_active"] is True
    assert rt2["pipeline_cache_loaded_bytes"] == bins[0].stat().st_size


def test_legacy_pool_and_shader_module_fallback_subprocess(tmp_path):
    repo_root = Path(__file__).resolve().parent.parent
    pkgs_dir = repo_root / "packages"
    script = tmp_path / "legacy_fallback.py"
    script.write_text(
        """
import numpy as np
import vknumbers as vnp
from vknumbers._backend import lib, spv_runtime_info

rt0 = spv_runtime_info()
assert rt0["push_descriptor_active"] is False
assert rt0["inline_shader_module_active"] is False
assert rt0["module_pipelines_created"] > 0

x_np = np.ones((256,), dtype=np.float32)
cur = vnp.array(x_np)
with vnp.batch():
    for _ in range(300):
        with vnp.fuse():
            cur = cur + 1.0
    # Legacy pool path must auto-flush at 256 so 44 remain pending
    assert lib().vkn_spv_pending() == 44

assert lib().vkn_spv_pending() == 0
np.testing.assert_allclose(cur.to_numpy(), x_np + 300.0, rtol=1e-4, atol=1e-4)

rt1 = spv_runtime_info()
assert rt1["pool_descriptor_dispatches"] >= 300
assert rt1["push_descriptor_dispatches"] == 0
print("LEGACY_FALLBACK_OK")
""",
        encoding="utf-8",
    )

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkgs_dir}{os.pathsep}{existing_pp}" if existing_pp else str(pkgs_dir)
    env["VKCASCADE_DISABLE_PUSH_DESCRIPTORS"] = "1"
    env["VKCASCADE_DISABLE_INLINE_SHADER_MODULES"] = "1"
    env["VKNUMPY_PIPELINE_CACHE_DIR"] = str(tmp_path)

    proc = subprocess.run([sys.executable, str(script)], cwd=str(repo_root), env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "LEGACY_FALLBACK_OK" in proc.stdout

"""Tests for Path B Vulkan VkInstance/VkDevice ownership, enumeration, reset, and validation."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import vknumbers as vnp
from vknumbers._backend import raw_lib

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGES_DIR = _REPO_ROOT / "packages"
_VALIDATION_RE = re.compile(r"Validation Error:|VUID-[A-Za-z0-9_-]+", re.IGNORECASE)


def _find_lavapipe_icd() -> str | None:
    for p in (
        Path(sys.prefix) / "share" / "vulkan" / "icd.d",
        Path("/usr/share/vulkan/icd.d"),
        Path("/etc/vulkan/icd.d"),
    ):
        if not p.is_dir():
            continue
        for cand in sorted(p.glob("lvp_icd*.json")):
            if cand.is_file():
                return str(cand)
    return None


def _inject_vvl_layer_path(env: dict[str, str]) -> None:
    if not env.get("VK_INSTANCE_LAYERS"):
        return
    layer_dir = Path(sys.prefix) / "share" / "vulkan" / "explicit_layer.d"
    if not layer_dir.is_dir():
        return
    existing = env.get("VK_ADD_LAYER_PATH", "")
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    if str(layer_dir) not in parts:
        env["VK_ADD_LAYER_PATH"] = f"{layer_dir}{os.pathsep}{existing}" if existing else str(layer_dir)


def _run_py_subprocess(code: str, env_overrides: dict[str, str | None]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_PACKAGES_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(_PACKAGES_DIR)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    _inject_vvl_layer_path(env)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _assert_zero_vvl_errors(stderr: str) -> None:
    bad = [line for line in stderr.splitlines() if _VALIDATION_RE.search(line)]
    assert not bad, "Vulkan validation layer reported error(s):\n" + "\n".join(bad)


def test_device_enumeration_and_metadata():
    cnt = vnp.device_count()
    assert cnt >= 1

    devs = vnp.list_devices()
    assert len(devs) == cnt

    required_keys = {
        "index",
        "name",
        "vendor",
        "vendor_id",
        "device_id",
        "device_type",
        "architecture",
        "api_version",
        "driver_name",
        "total_memory_mb",
        "free_memory_mb",
        "uma",
        "rebar",
        "is_active",
    }
    for i, dev in enumerate(devs):
        assert required_keys.issubset(dev.keys())
        assert dev["index"] == i
        assert isinstance(dev["name"], str) and len(dev["name"]) > 0
        assert isinstance(dev["vendor"], str)
        assert isinstance(dev["vendor_id"], str) and dev["vendor_id"].startswith("0x")
        assert isinstance(dev["device_id"], str) and dev["device_id"].startswith("0x")
        assert isinstance(dev["device_type"], str)
        assert isinstance(dev["architecture"], str)
        assert isinstance(dev["api_version"], str)
        assert isinstance(dev["driver_name"], str)
        assert isinstance(dev["total_memory_mb"], float) and dev["total_memory_mb"] > 0.0
        assert isinstance(dev["free_memory_mb"], float) and dev["free_memory_mb"] >= 0.0
        assert isinstance(dev["uma"], bool)
        assert isinstance(dev["rebar"], bool)
        assert isinstance(dev["is_active"], bool)

    cur = vnp.current_device()
    assert cur == 0
    info = vnp.device_info()
    assert info["device_index"] == cur
    assert devs[cur]["is_active"] is True


def test_set_device_validation_and_multi_gpu_guard():
    cur = vnp.current_device()
    gen_before = int(raw_lib().vkn_vk_device_generation())

    # Switching to already-active device must be a clean no-op
    vnp.set_device(cur)
    assert vnp.current_device() == cur
    assert int(raw_lib().vkn_vk_device_generation()) == gen_before

    with pytest.raises(ValueError, match="non-negative"):
        vnp.set_device(-1)

    with pytest.raises(RuntimeError):
        vnp.set_device(vnp.device_count() + 10)

    if vnp.device_count() >= 2:
        other = 1 if cur == 0 else 0
        pinned = vnp.ones((16, 16), dtype=np.float32)
        with pytest.raises(RuntimeError, match="rc=-2"):
            vnp.set_device(other)

        del pinned
        vnp.empty_cache()

        vnp.set_device(other)
        assert vnp.current_device() == other
        res = (vnp.ones((4, 4), dtype=np.float32) @ vnp.ones((4, 4), dtype=np.float32)).to_numpy()
        np.testing.assert_allclose(res, np.full((4, 4), 4.0, dtype=np.float32), atol=1e-5)

        vnp.set_device(cur)
        assert vnp.current_device() == cur


def test_repeated_init_compute_shutdown_zero_vvl_errors(tmp_path):
    code = """
import gc
import numpy as np
import vknumbers as vnp
from vknumbers import global_id_x
from vknumbers._backend import _handle, raw_lib
import vkshader as vks
from vkshader._backend import shade_rgba_gpu
from vkspatial._backend import morton_2d_gpu

@vnp.kernel(local_size=(64, 1, 1))
def add_one(out, inp, n: int):
    i = global_id_x()
    if i < n:
        out[i] = inp[i] + 1.0

vl = raw_lib()
rng = np.random.default_rng(123)

for cycle in range(3):
    a_np = rng.normal(size=(32, 32)).astype(np.float32)
    b_np = rng.normal(size=(32, 32)).astype(np.float32)
    a = vnp.array(a_np)
    b = vnp.array(b_np)
    c = a @ b
    np.testing.assert_allclose(c.to_numpy(), a_np @ b_np, rtol=1e-4, atol=1e-3)

    n = 128
    k_in = vnp.array(np.arange(n, dtype=np.float32))
    k_out = vnp.zeros((n,), dtype=np.float32)
    add_one[(n + 63) // 64](k_out, k_in, n)
    np.testing.assert_allclose(k_out.to_numpy(), np.arange(n, dtype=np.float32) + 1.0, atol=1e-5)

    px = vnp.array(rng.uniform(-1.0, 1.0, size=512).astype(np.float32))
    py = vnp.array(rng.uniform(-1.0, 1.0, size=512).astype(np.float32))
    cvs = vks.Canvas(32, 32, x_range=(-1.0, 1.0), y_range=(-1.0, 1.0))
    agg = cvs.points({"x": px, "y": py}, "x", "y")
    assert int(vnp.count_nonzero(agg.grid).item()) > 0
    rgba = shade_rgba_gpu(agg.grid, how="log", spread_px=0, cmap="fire")
    assert rgba.shape == (32, 32)
    assert rgba.dtype == np.int32

    codes = morton_2d_gpu(px, py, -1.0, 1.0, -1.0, 1.0)
    assert codes.shape == (512,)
    assert codes.dtype == np.int32

    gen = int(vl.vkn_vk_device_generation())
    assert gen == cycle + 1, f"expected generation {cycle + 1}, got {gen}"

    del a, b, c, k_in, k_out, px, py, cvs, agg, rgba, codes
    gc.collect()
    _handle._shutdown()

print("REPEATED_CYCLES_OK")
"""
    script = tmp_path / "repeated_cycles.py"
    script.write_text(code, encoding="utf-8")
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_PACKAGES_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(_PACKAGES_DIR)
    env["VK_INSTANCE_LAYERS"] = "VK_LAYER_KHRONOS_validation"
    env["VKCASCADE_ALLOW_CPU_VULKAN"] = "1"
    _inject_vvl_layer_path(env)
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "REPEATED_CYCLES_OK" in proc.stdout
    _assert_zero_vvl_errors(proc.stderr)


def test_preinit_instance_only_enumeration_then_set_device():
    code = """
import numpy as np
import vknumbers as vnp
from vknumbers._backend import raw_lib

vl = raw_lib()
cnt = vnp.device_count()
assert cnt >= 1
devs = vnp.list_devices()
assert len(devs) == cnt
assert int(vl.vkn_vk_device_generation()) == 0
assert all(d["is_active"] is False for d in devs)

vnp.set_device(0)
assert vnp.current_device() == 0

x = vnp.ones((8, 8), dtype=np.float32)
y = x @ x
np.testing.assert_allclose(y.to_numpy(), np.full((8, 8), 8.0, dtype=np.float32), atol=1e-5)

devs_after = vnp.list_devices()
assert devs_after[0]["is_active"] is True
assert int(vl.vkn_vk_device_generation()) == 1
print("PREINIT_ENUM_OK")
"""
    proc = _run_py_subprocess(
        code,
        {
            "VK_INSTANCE_LAYERS": "VK_LAYER_KHRONOS_validation",
            "VKCASCADE_ALLOW_CPU_VULKAN": "1",
        },
    )
    assert proc.returncode == 0, f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PREINIT_ENUM_OK" in proc.stdout
    _assert_zero_vvl_errors(proc.stderr)


def test_cpu_vulkan_refused_by_default():
    lvp_icd = _find_lavapipe_icd()
    if lvp_icd is None:
        pytest.skip("Mesa Lavapipe ICD not found")

    code = """
import vknumbers as vnp

try:
    vnp.is_vulkan_available()
except RuntimeError as exc:
    msg = str(exc)
    assert "No Vulkan GPU available" in msg, f"unexpected error: {msg!r}"
    print("CPU_REFUSED_OK")
else:
    raise AssertionError("Expected RuntimeError refusing CPU Vulkan fallback")
"""
    proc = _run_py_subprocess(
        code,
        {
            "VK_DRIVER_FILES": lvp_icd,
            "VK_ICD_FILENAMES": lvp_icd,
            "VK_INSTANCE_LAYERS": "VK_LAYER_KHRONOS_validation",
            "VKCASCADE_ALLOW_CPU_VULKAN": None,
            "VKCASCADE_VISIBLE_DEVICES": None,
            "VKDATA_ALLOW_CPU_VULKAN": None,
            "VKDATA_VISIBLE_DEVICES": None,
            "GGML_VK_VISIBLE_DEVICES": None,
        },
    )
    assert proc.returncode == 0, f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CPU_REFUSED_OK" in proc.stdout
    _assert_zero_vvl_errors(proc.stderr)


def test_vkshader_cat_codes_cache_cleared_on_device_switch():
    code = """
import gc
import numpy as np
import vknumbers as vnp
import vkshader as vks
from vkshader import canvas as vks_canvas
from vkshader import viewer3d as vks_viewer3d

assert vnp.device_count() == 2
assert vks_viewer3d._CAT_CODES_CACHE is vks_canvas._CAT_CODES_CACHE

src = {
    "x": np.array([-0.5, 0.5, np.nan, -0.5, 0.5], dtype=np.float32),
    "y": np.array([-0.5, 0.5, np.nan, 0.5, -0.5], dtype=np.float32),
    "cat": np.array([0, 0, 0, 1, 1], dtype=np.int32),
}
cvs = vks.Canvas(32, 32, x_range=(-1.0, 1.0), y_range=(-1.0, 1.0))
agg = cvs.line(src, "x", "y", agg="by", column="cat")
assert int(vnp.count_nonzero(agg.grid).item()) > 0
assert len(vks_canvas._CAT_CODES_CACHE) == 1

# Even after dropping agg, _CAT_CODES_CACHE retains a live vnp.ndarray buffer;
# _reset_vkshader() must clear it so switching devices does not fail with rc=-2.
del agg
gc.collect()
vnp.set_device(1)
assert vnp.current_device() == 1
assert len(vks_canvas._CAT_CODES_CACHE) == 0

agg2 = cvs.line(src, "x", "y", agg="by", column="cat")
assert int(vnp.count_nonzero(agg2.grid).item()) > 0
assert len(vks_canvas._CAT_CODES_CACHE) == 1

del agg2
gc.collect()
vnp.set_device(0)
assert vnp.current_device() == 0
assert len(vks_canvas._CAT_CODES_CACHE) == 0
print("CAT_CODES_RESET_OK")
"""
    proc = _run_py_subprocess(
        code,
        {
            "VK_INSTANCE_LAYERS": "VK_LAYER_KHRONOS_validation",
            "VKCASCADE_ALLOW_CPU_VULKAN": "1",
            "VKCASCADE_VISIBLE_DEVICES": "0,0",
        },
    )
    assert proc.returncode == 0, f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CAT_CODES_RESET_OK" in proc.stdout
    _assert_zero_vvl_errors(proc.stderr)

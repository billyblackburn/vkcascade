"""Unit tests for @vnp.kernel (Python AST -> GLSL 450 -> SPIR-V zero-copy Vulkan execution)."""

import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import vknumbers as vnp
from vknumbers import barrier, global_id_x, local_id_x, shared_array
from vknumbers.kernel import (
    _compile_glsl_to_spirv,
    _compile_with_glslang,
    _compile_with_shaderc,
    _spv_cache_key,
    resolve_spirv_target_env,
    shader_compiler_info,
)


@vnp.kernel(local_size=(64, 1, 1))
def _k_map_add10(out, a, n: int):
    i = global_id_x()
    if i < n:
        out[i] = a[i] + 10.0


@vnp.kernel(local_size=(64, 1, 1))
def _k_shared_neighbor_avg(out, a, n: int):
    tile = shared_array(64)
    i = global_id_x()
    tx = local_id_x()
    tile[tx] = a[i] if i < n else 0.0
    barrier()
    if i < n:
        prev_v = tile[tx - 1] if tx > 0 else tile[tx]
        next_v = tile[tx + 1] if tx < 63 else tile[tx]
        out[i] = (prev_v + tile[tx] + next_v) / 3.0


def test_python_ast_vulkan_kernel_map():
    assert "#version 450" in _k_map_add10.glsl
    assert len(_k_map_add10.spirv_bytes) > 100

    n = 1000  # intentionally not a multiple of 64 to test bounds guard!
    a_np = np.arange(n, dtype=np.float32)
    a = vnp.array(a_np)
    out = vnp.zeros((n,), dtype=np.float32)

    _k_map_add10[(n + 63) // 64](out, a, n)
    np.testing.assert_allclose(out.to_numpy(), a_np + 10.0, atol=1e-5)


def test_python_ast_vulkan_kernel_shared_memory_barrier():
    assert "shared float tile[64];" in _k_shared_neighbor_avg.glsl
    assert "barrier();" in _k_shared_neighbor_avg.glsl

    n = 64
    a_np = np.arange(n, dtype=np.float32)
    a = vnp.array(a_np)
    out = vnp.zeros((n,), dtype=np.float32)

    _k_shared_neighbor_avg[1](out, a, n)
    res = out.to_numpy()
    # Interior points of linear sequence [0, 1, 2, ...] average to themselves
    np.testing.assert_allclose(res[1:-1], a_np[1:-1], atol=1e-5)


def test_spirv_target_env_and_override(monkeypatch):
    info = vnp.device_info()
    major, minor = (int(x) for x in str(info["effective_api_version"]).split(".")[:2])
    expected = (
        "vulkan1.4" if (major, minor) >= (1, 4)
        else "vulkan1.3" if (major, minor) >= (1, 3)
        else "vulkan1.2" if (major, minor) >= (1, 2)
        else "vulkan1.1"
    )
    assert resolve_spirv_target_env() == expected

    monkeypatch.setenv("VKCASCADE_SPIRV_TARGET_ENV", "vulkan1.2")
    assert resolve_spirv_target_env() == "vulkan1.2"

    monkeypatch.setenv("VKCASCADE_SPIRV_TARGET_ENV", "vulkan9.9")
    with pytest.raises(ValueError, match="Unsupported VKCASCADE_SPIRV_TARGET_ENV"):
        resolve_spirv_target_env()

    monkeypatch.delenv("VKCASCADE_SPIRV_TARGET_ENV", raising=False)
    monkeypatch.setenv("VKCASCADE_SPIRV_TARGET_ENV", "vulkan1.2")
    assert resolve_spirv_target_env() == "vulkan1.2"
    monkeypatch.delenv("VKCASCADE_SPIRV_TARGET_ENV", raising=False)


def test_shaderc_and_glslang_targets(monkeypatch):
    cinfo = shader_compiler_info()
    assert cinfo["backend"] == "shaderc"
    assert cinfo["target_env"] == resolve_spirv_target_env()
    assert cinfo["spirv_version"] in ("1.3", "1.5", "1.6")

    sample_glsl = """#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Out { float o[]; };
void main() { uint i = gl_GlobalInvocationID.x; o[i] = float(i); }
"""
    for env, expected_spv in (
        ("vulkan1.1", 0x010300),
        ("vulkan1.2", 0x010500),
        ("vulkan1.3", 0x010600),
        ("vulkan1.4", 0x010600),
    ):
        spv_sc = _compile_with_shaderc(sample_glsl, env)
        assert spv_sc is not None
        magic_sc, ver_sc = struct.unpack("<II", spv_sc[:8])
        assert magic_sc == 0x07230203
        assert ver_sc == expected_spv

        spv_gl = _compile_with_glslang(sample_glsl, env)
        magic_gl, ver_gl = struct.unpack("<II", spv_gl[:8])
        assert magic_gl == 0x07230203
        assert ver_gl == expected_spv

    bad_glsl = "#version 450\nvoid main() { THIS_IS_NOT_VALID }\n"
    for backend in ("shaderc", "glslang"):
        monkeypatch.setenv("VKCASCADE_SHADER_COMPILER", backend)
        with pytest.raises(RuntimeError, match="compilation failed"):
            _compile_glsl_to_spirv(bad_glsl, target_env="vulkan1.3", use_cache=False)


def test_spirv_disk_cache_keyed_by_target_env(monkeypatch, tmp_path):
    monkeypatch.setenv("VKNUMPY_SPV_CACHE_DIR", str(tmp_path))
    unique_glsl = (
        "#version 450\n"
        f"// cache-partition-test pid={os.getpid()}\n"
        "layout(local_size_x = 64) in;\n"
        "layout(set = 0, binding = 0) buffer Out { float o[]; };\n"
        "void main() { uint i = gl_GlobalInvocationID.x; o[i] = 1.0; }\n"
    )
    k12 = _spv_cache_key(unique_glsl, "vulkan1.2")
    k14 = _spv_cache_key(unique_glsl, "vulkan1.4")
    assert k12 != k14
    assert k12.startswith("vulkan1.2_")
    assert k14.startswith("vulkan1.4_")

    spv12 = _compile_glsl_to_spirv(unique_glsl, target_env="vulkan1.2")
    spv14 = _compile_glsl_to_spirv(unique_glsl, target_env="vulkan1.4")
    assert (tmp_path / f"{k12}.spv").is_file()
    assert (tmp_path / f"{k14}.spv").is_file()
    assert struct.unpack("<II", spv12[:8])[1] == 0x010500
    assert struct.unpack("<II", spv14[:8])[1] == 0x010600


def test_forced_vulkan_1_3_fallback_subprocess(tmp_path):
    repo_root = Path(__file__).resolve().parent.parent
    pkgs_dir = repo_root / "packages"
    code = """
import numpy as np
import vknumbers as vnp
from vknumbers import global_id_x
from vknumbers.kernel import resolve_spirv_target_env

info = vnp.device_info()
assert info["effective_api_version"] == "1.3.0", info["effective_api_version"]
assert info["vulkan_1_4"] is False
assert info["vulkan_1_3"] is True
assert info["vma"]["active"] is True
assert resolve_spirv_target_env() == "vulkan1.3"

@vnp.kernel(local_size=(64, 1, 1))
def k_add1(out, x, n: int):
    i = global_id_x()
    if i < n:
        out[i] = x[i] + 1.0

x = vnp.arange(16, dtype=np.float32)
out = vnp.zeros((16,), dtype=np.float32)
k_add1[1](out, x, 16)
np.testing.assert_allclose(out.to_numpy(), np.arange(16, dtype=np.float32) + 1.0, atol=1e-5)

with vnp.fuse():
    z = (x * 2.0) + 3.0
np.testing.assert_allclose(z.to_numpy(), np.arange(16, dtype=np.float32) * 2.0 + 3.0, atol=1e-5)
print("FALLBACK_1_3_OK")
"""
    script = tmp_path / "fallback_1_3.py"
    script.write_text(code, encoding="utf-8")
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pkgs_dir}{os.pathsep}{existing_pp}" if existing_pp else str(pkgs_dir)
    env["VKCASCADE_MAX_API_VERSION"] = "1.3"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FALLBACK_1_3_OK" in proc.stdout

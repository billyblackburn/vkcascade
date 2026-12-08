import shutil
import subprocess
from pathlib import Path
import numpy as np
import pytest

VEC_ADD_GLSL = """#version 450
layout(local_size_x = 64) in;

layout(std430, binding = 0) readonly buffer A { float a[]; };
layout(std430, binding = 1) readonly buffer B { float b[]; };
layout(std430, binding = 2) writeonly buffer Out { float out_data[]; };

void main() {
    uint idx = gl_GlobalInvocationID.x;
    out_data[idx] = a[idx] + b[idx];
}
"""


def test_spirv_toolchain_compiles_and_validates(tmp_path: Path) -> None:
    """Verify glslangValidator and spirv-val are available and produce valid SPIR-V."""
    if not shutil.which("glslangValidator") or not shutil.which("spirv-val"):
        pytest.skip("glslangValidator / spirv-val not installed on PATH")

    shader_src = tmp_path / "vec_add.comp"
    shader_spv = tmp_path / "vec_add.spv"
    shader_src.write_text(VEC_ADD_GLSL, encoding="utf-8")

    subprocess.run(
        ["glslangValidator", "-V", str(shader_src), "-o", str(shader_spv)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert shader_spv.exists() and shader_spv.stat().st_size > 0

    subprocess.run(
        ["spirv-val", str(shader_spv)],
        check=True,
        capture_output=True,
        text=True,
    )


def test_vknumbers_vector_add() -> None:
    """Smoke test: run a small vector addition on the active Vulkan device."""
    vknp = pytest.importorskip("vknumbers")

    n = 1024
    rng = np.random.default_rng(42)
    a_cpu = rng.standard_normal(n, dtype=np.float32)
    b_cpu = rng.standard_normal(n, dtype=np.float32)

    a_gpu = vknp.asarray(a_cpu)
    b_gpu = vknp.asarray(b_cpu)
    c_gpu = a_gpu + b_gpu

    c_cpu = np.asarray(c_gpu)
    np.testing.assert_allclose(c_cpu, a_cpu + b_cpu, rtol=1e-5, atol=1e-6)

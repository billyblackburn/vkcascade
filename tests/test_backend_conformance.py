"""Backend conformance: the same kernel compiled through GLSL and Slang must agree.

The two backends are independent compilers (libshaderc vs slangc) feeding the same
SPIR-V dispatcher. These tests pin the contract that matters: one Python source,
identical numerics, same descriptor layout.
"""

from __future__ import annotations

import numpy as np
import pytest

import vknumbers as vnp
from vknumbers import global_id_x, global_id_y
from vknumbers.slang import slang_compiler_info

pytestmark = pytest.mark.skipif(
    not slang_compiler_info().get("available"),
    reason="slangc not installed; GLSL/Slang conformance needs both backends",
)


@vnp.kernel(local_size=64, backend="glsl")
def _affine_glsl(out: "f32", a: "f32", b: "f32", alpha: float, n: int):
    i = global_id_x()
    if i < n:
        out[i] = alpha * a[i] + b[i]


@vnp.kernel(local_size=64, backend="slang")
def _affine_slang(out: "f32", a: "f32", b: "f32", alpha: float, n: int):
    i = global_id_x()
    if i < n:
        out[i] = alpha * a[i] + b[i]


@vnp.kernel(local_size=64, backend="glsl")
def _branchy_glsl(out: "f32", a: "f32", n: int):
    i = global_id_x()
    if i < n:
        v = a[i]
        if v > 0.0:
            out[i] = v * 1.5
        else:
            out[i] = v * 0.25


@vnp.kernel(local_size=64, backend="slang")
def _branchy_slang(out: "f32", a: "f32", n: int):
    i = global_id_x()
    if i < n:
        v = a[i]
        if v > 0.0:
            out[i] = v * 1.5
        else:
            out[i] = v * 0.25


@vnp.kernel(local_size=(8, 8), backend="glsl")
def _grid2d_glsl(out: "f32", a: "f32", w: int, n: int):
    px = global_id_x()
    py = global_id_y()
    i = py * w + px
    if i < n:
        out[i] = a[i] + float(px) + float(py)


@vnp.kernel(local_size=(8, 8), backend="slang")
def _grid2d_slang(out: "f32", a: "f32", w: int, n: int):
    px = global_id_x()
    py = global_id_y()
    i = py * w + px
    if i < n:
        out[i] = a[i] + float(px) + float(py)


def _run(kernel, *args, grid):
    kernel[grid](*args)
    vnp.flush()


def test_backends_choose_their_compiler():
    assert _affine_glsl.active_backend == "glsl"
    assert _affine_slang.active_backend == "slang"
    assert _affine_glsl.glsl is not None and _affine_glsl.slang is None
    assert _affine_slang.slang is not None and _affine_slang.glsl is None


def test_affine_kernel_matches_across_backends():
    rng = np.random.default_rng(7)
    n = 4093  # deliberately not a multiple of the workgroup size
    a_np = rng.standard_normal(n).astype(np.float32)
    b_np = rng.standard_normal(n).astype(np.float32)

    a = vnp.asarray(a_np)
    b = vnp.asarray(b_np)
    out_g = vnp.empty(n, dtype=np.float32)
    out_s = vnp.empty(n, dtype=np.float32)

    grid = ((n + 63) // 64, 1, 1)
    _run(_affine_glsl, out_g, a, b, np.float32(1.75), n, grid=grid)
    _run(_affine_slang, out_s, a, b, np.float32(1.75), n, grid=grid)

    np.testing.assert_allclose(out_g.to_numpy(), out_s.to_numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out_g.to_numpy(), 1.75 * a_np + b_np, rtol=1e-6, atol=1e-6)


def test_branching_kernel_matches_across_backends():
    n = 2048
    x = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    a = vnp.asarray(x)
    out_g = vnp.empty(n, dtype=np.float32)
    out_s = vnp.empty(n, dtype=np.float32)
    grid = ((n + 63) // 64, 1, 1)

    _run(_branchy_glsl, out_g, a, n, grid=grid)
    _run(_branchy_slang, out_s, a, n, grid=grid)

    np.testing.assert_allclose(out_g.to_numpy(), out_s.to_numpy(), rtol=1e-6, atol=1e-6)


def test_2d_grid_matches_across_backends():
    h, w = 16, 32
    n = h * w
    x = np.arange(n, dtype=np.float32).reshape(h, w)
    a = vnp.asarray(x)
    out_g = vnp.empty(n, dtype=np.float32)
    out_s = vnp.empty(n, dtype=np.float32)
    grid = (w // 8, h // 8, 1)

    _run(_grid2d_glsl, out_g, a, w, n, grid=grid)
    _run(_grid2d_slang, out_s, a, w, n, grid=grid)

    np.testing.assert_allclose(out_g.to_numpy(), out_s.to_numpy(), rtol=1e-6, atol=1e-6)


def test_spirv_interface_matches():
    info_g = vnp.describe_spirv(_affine_glsl.spirv_bytes)
    info_s = vnp.describe_spirv(_affine_slang.spirv_bytes)

    assert info_g.local_size == info_s.local_size
    assert len(info_g.bindings) == len(info_s.bindings) == 3
    assert info_g.push_constants.size == info_s.push_constants.size

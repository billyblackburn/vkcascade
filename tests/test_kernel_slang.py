"""Tests for unified @vnp.kernel Slang backend, @dataclass structs, and reverse-mode autodiff."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
import vknumbers as vnp
from vknumbers import (
    atomic_add,
    atomic_max,
    atomic_min,
    barrier,
    dFdxFine,
    dFdyFine,
    global_id_x,
    global_id_y,
    local_id_x,
    shader_clock_device,
    shared_array,
    subgroup_add,
    subgroup_inclusive_add,
    subgroup_lane_id,
    subgroup_quad_all,
    subgroup_rotate,
    subgroup_shuffle,
    subgroup_size,
)
from vknumbers._backend import spv_runtime_info

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PACKAGES_DIR = _REPO_ROOT / "packages"
_VALIDATION_RE = re.compile(r"Validation Error:|VUID-[A-Za-z0-9_-]+", re.IGNORECASE)


def _run_subprocess_script(
    script_path: Path,
    code: str,
    env_overrides: dict[str, str | None],
) -> subprocess.CompletedProcess[str]:
    script_path.write_text(code, encoding="utf-8")
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_PACKAGES_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(_PACKAGES_DIR)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    bad = [line for line in proc.stderr.splitlines() if _VALIDATION_RE.search(line)]
    assert not bad, "Vulkan validation layer reported error(s) in subprocess:\n" + "\n".join(bad)
    return proc


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float


def test_auto_backend_routing_and_glsl_rejection():
    @vnp.kernel(local_size=64)
    def k_default(a: f32, out: f32, n: int):
        i = global_id_x()
        if i < n:
            out[i] = a[i] * 2.0

    @vnp.kernel(local_size=64, backend="slang")
    def k_slang(a: f32, out: f32, n: int):
        i = global_id_x()
        if i < n:
            out[i] = a[i] * 2.0

    @vnp.kernel(local_size=64, autodiff=True)
    def k_ad(x: f32) -> f32:
        return x * x + 1.0

    @vnp.kernel(local_size=64)
    def k_struct(pts: Particle, n: int, dt: float):
        i = global_id_x()
        if i < n:
            pts[i].x += pts[i].vx * dt

    assert k_default.active_backend == "glsl"
    assert k_default.glsl is not None and k_default.slang is None

    assert k_slang.active_backend == "slang"
    assert k_slang.slang is not None and k_slang.glsl is None
    assert k_slang.reflection is not None

    assert k_ad.active_backend == "slang"
    assert k_ad.autodiff is True
    assert k_ad.backward_spirv_bytes is not None

    assert k_struct.active_backend == "slang"
    assert k_struct.slang is not None and "struct Particle" in k_struct.slang

    with pytest.raises(ValueError, match="requires backend='slang'"):
        @vnp.kernel(local_size=64, backend="glsl", autodiff=True)
        def k_bad_ad(x: f32) -> f32:
            return x * x

    with pytest.raises(ValueError, match="requires backend='slang'"):
        @vnp.kernel(local_size=64, backend="glsl")
        def k_bad_struct(pts: Particle, n: int):
            i = global_id_x()
            if i < n:
                pts[i].x = 0.0


def test_slang_kernel_basic_bda_subgroups_and_shared():
    rt = spv_runtime_info()

    @vnp.kernel(local_size=64, backend="slang")
    def k_slang_sg(a: f32_ptr, out_add: f32, out_inc: f32, out_shuf: f32, out_smem: f32, out_sgsz: i32, n: int):
        smem = shared_array(64, "float")
        i = global_id_x()
        lid = local_id_x()
        v = a[i] if i < n else 0.0
        smem[lid] = v * 2.0
        barrier()
        if i < n:
            sz = subgroup_size()
            out_sgsz[i] = sz
            out_add[i] = subgroup_add(v)
            out_inc[i] = subgroup_inclusive_add(v)
            nxt = (subgroup_lane_id() + 1) % sz
            out_shuf[i] = subgroup_shuffle(v, nxt)
            out_smem[i] = smem[lid]

    assert k_slang_sg.uses_bda is True and [name for name, _ in k_slang_sg.buf_params] == ["out_add", "out_inc", "out_shuf", "out_smem", "out_sgsz"]
    inp_np = np.arange(1, 65, dtype=np.float32) * 0.25
    oa = vnp.zeros(64, dtype=np.float32)
    oi = vnp.zeros(64, dtype=np.float32)
    osh = vnp.zeros(64, dtype=np.float32)
    osm = vnp.zeros(64, dtype=np.float32)
    osz = vnp.zeros(64, dtype=np.int32)
    k_slang_sg[1](vnp.asarray(inp_np), oa, oi, osh, osm, osz, 64)

    sg_sz = int(osz.to_numpy()[0])
    assert sg_sz >= 1 and 64 % sg_sz == 0
    np.testing.assert_allclose(osm.to_numpy(), inp_np * 2.0, atol=1e-5)
    for base in range(0, 64, sg_sz):
        chunk = inp_np[base : base + sg_sz]
        np.testing.assert_allclose(oa.to_numpy()[base : base + sg_sz], chunk.sum(), atol=1e-4)
        np.testing.assert_allclose(oi.to_numpy()[base : base + sg_sz], np.cumsum(chunk), atol=1e-4)
        np.testing.assert_allclose(osh.to_numpy()[base : base + sg_sz], np.roll(chunk, -1), atol=1e-5)

    if rt["subgroup_rotate_active"]:
        @vnp.kernel(local_size=64, backend="slang")
        def k_slang_rot(inp: f32, out_rot: f32, n: int):
            i = global_id_x()
            if i < n:
                out_rot[i] = subgroup_rotate(inp[i], 1)

        orot = vnp.zeros(64, dtype=np.float32)
        k_slang_rot[1](vnp.asarray(inp_np), orot, 64)
        assert k_slang_rot.uses_subgroup_rotate is True
        for base in range(0, 64, sg_sz):
            np.testing.assert_allclose(orot.to_numpy()[base : base + sg_sz], np.roll(inp_np[base : base + sg_sz], -1), atol=1e-5)


def test_slang_kernel_atomics_and_cas_fallback(tmp_path: Path):
    rt = spv_runtime_info()

    @vnp.kernel(local_size=64, backend="slang")
    def k_slang_atom(inp: f32, out_sum: f32, out_min: f32, out_max: f32, n: int):
        s = shared_array(1, "float")
        if local_id_x() == 0:
            s[0] = 0.0
        barrier()
        i = global_id_x()
        if i < n:
            v = inp[i]
            atomic_add(s[0], v)
            atomic_min(out_min[0], v)
            atomic_max(out_max[0], v)
        barrier()
        if local_id_x() == 0:
            atomic_add(out_sum[0], s[0])

    vals = np.linspace(-10.0, 22.0, 128, dtype=np.float32)
    os_ = vnp.zeros(1, dtype=np.float32)
    omn = vnp.asarray(np.array([1e30], dtype=np.float32))
    omx = vnp.asarray(np.array([-1e30], dtype=np.float32))
    k_slang_atom[2](vnp.asarray(vals), os_, omn, omx, 128)
    np.testing.assert_allclose(os_.to_numpy()[0], vals.sum(), atol=1e-3)
    np.testing.assert_allclose(omn.to_numpy()[0], -10.0, atol=1e-6)
    np.testing.assert_allclose(omx.to_numpy()[0], 22.0, atol=1e-6)

    if rt["int64_atomics_active"]:
        @vnp.kernel(local_size=64, backend="slang")
        def k_slang_u64(acc: u64, n: int, inc: uint64):
            i = global_id_x()
            if i < n:
                atomic_add(acc[0], inc)

        inc = (1 << 33) + 5
        acc = vnp.zeros(1, dtype=np.uint64)
        k_slang_u64[2](acc, 128, inc)
        assert int(acc.to_numpy()[0]) == 128 * inc

    proc = _run_subprocess_script(
        tmp_path / "sub_slang_cas.py",
        """from __future__ import annotations
import numpy as np
import vknumbers as vnp
from vknumbers import atomic_add, atomic_max, atomic_min, barrier, global_id_x, local_id_x, shared_array

@vnp.kernel(local_size=64, backend="slang")
def k_cas(inp: f32, out_sum: f32, out_min: f32, out_max: f32, n: int):
    s = shared_array(1, "float")
    if local_id_x() == 0:
        s[0] = 0.0
    barrier()
    i = global_id_x()
    if i < n:
        v = inp[i]
        atomic_add(s[0], v)
        atomic_min(out_min[0], v)
        atomic_max(out_max[0], v)
    barrier()
    if local_id_x() == 0:
        atomic_add(out_sum[0], s[0])

assert k_cas.uses_native_atomic_float is False
vals = np.linspace(-4.0, 12.0, 128, dtype=np.float32)
os_ = vnp.zeros(1, dtype=np.float32)
omn = vnp.asarray(np.array([1e30], dtype=np.float32))
omx = vnp.asarray(np.array([-1e30], dtype=np.float32))
k_cas[2](vnp.asarray(vals), os_, omn, omx, 128)
np.testing.assert_allclose(os_.to_numpy()[0], vals.sum(), atol=1e-3)
np.testing.assert_allclose(omn.to_numpy()[0], -4.0, atol=1e-6)
np.testing.assert_allclose(omx.to_numpy()[0], 12.0, atol=1e-6)
print("OK")
""",
        {"VKCASCADE_DISABLE_ATOMIC_FLOAT": "1"},
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_slang_kernel_dataclass_structs_ssbo_and_bda():
    @vnp.kernel(local_size=64)
    def k_step_ssbo(pts: Particle, n: int, dt: float):
        i = global_id_x()
        if i < n:
            p = pts[i]
            p.x = p.x + p.vx * dt
            p.y += p.vy * dt
            pts[i] = p

    @vnp.kernel(local_size=64)
    def k_step_bda(pts: Particle_ptr, out_ke: f32_ptr, n: int, dt: float):
        i = global_id_x()
        if i < n:
            pts[i].x += pts[i].vx * dt
            pts[i].y += pts[i].vy * dt
            out_ke[i] = 0.5 * (pts[i].vx * pts[i].vx + pts[i].vy * pts[i].vy)

    assert k_step_ssbo.active_backend == "slang"
    assert k_step_bda.active_backend == "slang" and k_step_bda.uses_bda is True

    rng = np.random.default_rng(7)
    init_np = rng.uniform(-2.0, 2.0, size=(64, 4)).astype(np.float32)
    pts_s = vnp.asarray(init_np.copy())
    k_step_ssbo[1](pts_s, 64, 0.25)

    ref1 = init_np.copy()
    ref1[:, 0] += 0.25 * ref1[:, 2]
    ref1[:, 1] += 0.25 * ref1[:, 3]
    np.testing.assert_allclose(pts_s.to_numpy(), ref1, atol=1e-5)

    ke_gpu = vnp.zeros(64, dtype=np.float32)
    k_step_bda[1](pts_s, ke_gpu, 64, 0.5)
    ref2 = ref1.copy()
    ref2[:, 0] += 0.5 * ref2[:, 2]
    ref2[:, 1] += 0.5 * ref2[:, 3]
    ref_ke = 0.5 * (ref2[:, 2] ** 2 + ref2[:, 3] ** 2)
    np.testing.assert_allclose(pts_s.to_numpy(), ref2, atol=1e-5)
    np.testing.assert_allclose(ke_gpu.to_numpy(), ref_ke, atol=1e-5)


def test_slang_kernel_autodiff_unary_binary_and_scalars():
    # 1. Unary: GELU-tanh
    @vnp.kernel(local_size=64, autodiff=True)
    def gelu_tanh(x: f32) -> f32:
        c = 0.79788456 * (x + 0.044715 * x * x * x)
        return 0.5 * x * (1.0 + tanh(c))

    assert gelu_tanh.active_backend == "slang" and gelu_tanh.autodiff is True
    x_np = np.linspace(-2.5, 2.5, 96, dtype=np.float32)
    x_g = vnp.asarray(x_np)
    y_g = gelu_tanh.forward(x_g)
    dx_unit = gelu_tanh.grad(x_g)

    def _gelu_ref(v: np.ndarray) -> np.ndarray:
        c = 0.79788456 * (v + 0.044715 * (v ** 3))
        return 0.5 * v * (1.0 + np.tanh(c))

    eps = 1e-4
    ref_y = _gelu_ref(x_np.astype(np.float64)).astype(np.float32)
    ref_dx = ((_gelu_ref(x_np.astype(np.float64) + eps) - _gelu_ref(x_np.astype(np.float64) - eps)) / (2.0 * eps)).astype(np.float32)
    np.testing.assert_allclose(y_g.to_numpy(), ref_y, atol=1e-5)
    np.testing.assert_allclose(dx_unit.to_numpy(), ref_dx, atol=1e-4)

    # Low-level zero-allocation backward launcher check with upstream grad_out
    g_out_np = np.linspace(0.5, 2.0, 96, dtype=np.float32)
    g_out_g = vnp.asarray(g_out_np)
    out_zero = vnp.zeros(96, dtype=np.float32)
    dx_zero = vnp.zeros(96, dtype=np.float32)
    gelu_tanh[2](x_g, out_zero, 96)
    gelu_tanh.backward[2](x_g, g_out_g, dx_zero, 96)
    np.testing.assert_allclose(out_zero.to_numpy(), ref_y, atol=1e-5)
    np.testing.assert_allclose(dx_zero.to_numpy(), ref_dx * g_out_np, atol=1e-4)

    # 2. Binary: SwiGLU = up * (gate / (1 + exp(-gate)))
    @vnp.kernel(local_size=64, autodiff=True)
    def swiglu_elem(gate: f32, up: f32) -> f32:
        sig = 1.0 / (1.0 + exp(-gate))
        return (gate * sig) * up

    rng = np.random.default_rng(19)
    gate_np = rng.uniform(-2.0, 2.0, size=64).astype(np.float32)
    up_np = rng.uniform(-2.0, 2.0, size=64).astype(np.float32)
    d_np = rng.uniform(-1.5, 1.5, size=64).astype(np.float32)

    out_sg = swiglu_elem.forward(vnp.asarray(gate_np), vnp.asarray(up_np))
    d_gate, d_up = swiglu_elem.grad(vnp.asarray(gate_np), vnp.asarray(up_np), grad_out=d_np)

    sig_r = 1.0 / (1.0 + np.exp(-gate_np.astype(np.float64)))
    sw_r = gate_np * sig_r
    np.testing.assert_allclose(out_sg.to_numpy(), sw_r * up_np, atol=1e-5)
    np.testing.assert_allclose(d_up.to_numpy(), d_np * sw_r, atol=1e-5)
    np.testing.assert_allclose(d_gate.to_numpy(), d_np * up_np * (sig_r + gate_np * sig_r * (1.0 - sig_r)), atol=1e-4)

    # 3. Scalar hyperparameter + control flow: leaky_relu_scaled
    @vnp.kernel(local_size=64, autodiff=True)
    def leaky_relu_scaled(x: f32, alpha: float) -> f32:
        if x > 0.0:
            return x * 1.5
        else:
            return x * alpha

    xr_np = np.array([-2.0, -0.5, 0.5, 2.0] * 16, dtype=np.float32)
    alpha_val = 0.2
    out_lr = leaky_relu_scaled.forward(xr_np, alpha_val)
    dx_lr = leaky_relu_scaled.grad(xr_np, alpha_val, grad_out=d_np)
    ref_lr = np.where(xr_np > 0.0, xr_np * 1.5, xr_np * alpha_val)
    ref_dx_lr = np.where(xr_np > 0.0, 1.5, alpha_val) * d_np
    np.testing.assert_allclose(out_lr.to_numpy(), ref_lr, atol=1e-5)
    np.testing.assert_allclose(dx_lr.to_numpy(), ref_dx_lr, atol=1e-5)


def test_slang_kernel_derivatives_clock_and_quad_control():
    rt = spv_runtime_info()

    if rt["compute_derivatives_quads_active"]:
        @vnp.kernel(local_size=(8, 8, 1), derivative_group="quads", backend="slang")
        def k_slang_deriv(inp: f32, gx: f32, gy: f32, w: int, h: int):
            x = global_id_x()
            y = global_id_y()
            cx = min(x, w - 1)
            cy = min(y, h - 1)
            v = inp[cy * w + cx]
            dx = dFdxFine(v)
            dy = dFdyFine(v)
            if x < w and y < h:
                gx[y * w + x] = dx
                gy[y * w + x] = dy

        assert k_slang_deriv.uses_compute_derivatives is True
        img = np.arange(35, dtype=np.float32).reshape(5, 7)
        gx, gy = vnp.zeros((5, 7), dtype=np.float32), vnp.zeros((5, 7), dtype=np.float32)
        k_slang_deriv[(1, 1)](vnp.asarray(img), gx, gy, 7, 5)
        np.testing.assert_allclose(gx.to_numpy()[:, :-1], 1.0, atol=1e-5)
        np.testing.assert_allclose(gy.to_numpy()[:-1, :], 7.0, atol=1e-5)

    if rt["shader_device_clock_active"]:
        @vnp.kernel(local_size=64, backend="slang")
        def k_slang_clk(out_t: u64, n: int):
            i = global_id_x()
            if i < n:
                t0 = shader_clock_device()
                acc = 0.0
                for k in range(32):
                    acc += float(k) * 0.25
                if acc < -1.0:
                    out_t[i] = uint64(0)
                t1 = shader_clock_device()
                out_t[i] = t1 - t0

        out_c = vnp.zeros(64, dtype=np.uint64)
        k_slang_clk[1](out_c, 64)
        assert k_slang_clk.uses_shader_clock is True
        assert int(out_c.to_numpy().max()) >= 0

    if rt["maximal_reconvergence_active"] and rt["quad_control_active"]:
        @vnp.kernel(local_size=64, maximal_reconvergence=True, backend="slang")
        def k_slang_qc(inp: f32, out_q: i32, n: int):
            i = global_id_x()
            if i < n:
                out_q[i] = 1 if subgroup_quad_all(inp[i] > 0.0) else 0

        q_in = np.ones(64, dtype=np.float32)
        q_in[4] = -1.0
        out_q = vnp.zeros(64, dtype=np.int32)
        k_slang_qc[1](vnp.asarray(q_in), out_q, 64)
        assert k_slang_qc.uses_maximal_reconvergence is True
        assert k_slang_qc.uses_quad_control is True
        q_np = out_q.to_numpy()
        assert np.all(q_np[0:4] == 1) and np.all(q_np[4:8] == 0)

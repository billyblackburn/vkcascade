"""Tests for runnable Vulkan compute extensions, 64-bit scientific compute, atomics,
execution control, profiling clocks, and the expanded @vnp.kernel DSL.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import vknumbers as vnp
import vkquantum as vkq
import vktensors as vt
from vkmodels._hist_gpu import build_node_histograms, hist_uses_atomic_float, prebin_features
from vknumbers import (
    barrier,
    dFdxFine,
    dFdyFine,
    fwidth,
    global_id_x,
    global_id_y,
    local_id_x,
    shader_clock,
    shader_clock_device,
    shared_array,
    subgroup_add,
    subgroup_clustered_rotate,
    subgroup_inclusive_add,
    subgroup_lane_id,
    subgroup_quad_all,
    subgroup_quad_any,
    subgroup_rotate,
    subgroup_shuffle,
    subgroup_size,
    atomic_add,
    atomic_max,
    atomic_min,
)
from vknumbers._backend import spv_runtime_info
from vknumbers._spirv_rewrite import (
    has_atomic_float_add,
    has_atomic_float_minmax,
    has_compute_derivatives,
    has_int64_atomics,
    has_maximal_reconvergence,
    has_quad_control,
    has_shader_clock,
)
from vkmath import ndimage, special
from vktensors._kernels import embedding_backward_uses_atomic_float, fused_embedding_backward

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


def test_spv_runtime_info_compute_extensions():
    rt = spv_runtime_info()
    caps = vnp.device_info()["capabilities"]["compute_extensions"]

    expected_bool_keys = (
        "fp64_active",
        "int64_active",
        "fp16_active",
        "int8_active",
        "storage_8bit_active",
        "int64_atomics_active",
        "shared_int64_atomics_active",
        "atomic_float32_add_active",
        "atomic_shared_float32_add_active",
        "atomic_float64_add_active",
        "atomic_float16_add_active",
        "atomic_float32_minmax_active",
        "atomic_shared_float32_minmax_active",
        "atomic_float64_minmax_active",
        "shader_subgroup_clock_active",
        "shader_device_clock_active",
        "maximal_reconvergence_active",
        "quad_control_active",
        "compute_derivatives_quads_active",
        "compute_derivatives_linear_active",
        "bincount_wf32_uses_atomic_float",
    )
    for key in expected_bool_keys:
        assert key in rt, f"Missing telemetry key {key}"
        assert isinstance(rt[key], bool), f"{key} must be bool, got {type(rt[key])}"

    assert rt["fp64_active"] == caps["fp64"]
    assert rt["int64_active"] == caps["int64"]
    assert rt["int64_atomics_active"] == caps["int64_atomics"]
    assert rt["atomic_float32_add_active"] == caps["atomic_float32_add"]
    assert rt["atomic_float32_minmax_active"] == caps["atomic_float32_minmax"]
    assert rt["bincount_wf32_uses_atomic_float"] == rt["atomic_float32_add_active"]
    if rt["maximal_reconvergence_active"]:
        assert caps["maximal_reconvergence"]
    if rt["quad_control_active"]:
        assert caps["quad_control"] and rt["maximal_reconvergence_active"]
    if rt["compute_derivatives_quads_active"] or rt["compute_derivatives_linear_active"]:
        assert caps["compute_shader_derivatives"]
    if rt["shader_subgroup_clock_active"] or rt["shader_device_clock_active"]:
        assert caps["shader_clock"]


def test_atomic_float_minmax_and_disable_fallback(tmp_path: Path):
    rt = spv_runtime_info()

    @vnp.kernel(local_size=64)
    def k_minmax(inp: f32, out_min: f32, out_max: f32, n: int):
        i = global_id_x()
        if i < n:
            v = inp[i]
            atomic_min(out_min[0], v)
            atomic_max(out_max[0], v)

    rng = np.random.default_rng(11)
    vals = rng.uniform(-25.0, 42.5, size=256).astype(np.float32)
    out_min = vnp.asarray(np.array([1e30], dtype=np.float32))
    out_max = vnp.asarray(np.array([-1e30], dtype=np.float32))
    k_minmax[4](vnp.asarray(vals), out_min, out_max, 256)

    np.testing.assert_allclose(out_min.to_numpy()[0], vals.min(), atol=1e-6)
    np.testing.assert_allclose(out_max.to_numpy()[0], vals.max(), atol=1e-6)
    assert k_minmax.uses_native_atomic_float == rt["atomic_float32_minmax_active"]
    assert has_atomic_float_minmax(k_minmax.spirv_bytes) == rt["atomic_float32_minmax_active"]

    proc = _run_subprocess_script(
        tmp_path / "sub_minmax_cas.py",
        """from __future__ import annotations
import numpy as np
import vknumbers as vnp
from vknumbers import atomic_max, atomic_min, global_id_x
from vknumbers._backend import spv_runtime_info
from vknumbers._spirv_rewrite import has_atomic_float_minmax

rt = spv_runtime_info()
assert rt["atomic_float32_minmax_active"] is False
assert rt["atomic_shared_float32_minmax_active"] is False

@vnp.kernel(local_size=64)
def k_mm(inp: f32, out_min: f32, out_max: f32, n: int):
    i = global_id_x()
    if i < n:
        v = inp[i]
        atomic_min(out_min[0], v)
        atomic_max(out_max[0], v)

vals = np.linspace(-13.5, 19.25, 128, dtype=np.float32)
mn = vnp.asarray(np.array([1e30], dtype=np.float32))
mx = vnp.asarray(np.array([-1e30], dtype=np.float32))
k_mm[2](vnp.asarray(vals), mn, mx, 128)
assert k_mm.uses_native_atomic_float is False
assert has_atomic_float_minmax(k_mm.spirv_bytes) is False
np.testing.assert_allclose(mn.to_numpy()[0], -13.5, atol=1e-6)
np.testing.assert_allclose(mx.to_numpy()[0], 19.25, atol=1e-6)
print("OK")
""",
        {"VKCASCADE_DISABLE_ATOMIC_FLOAT": "1"},
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_atomic_float_add_paths_and_fallback(tmp_path: Path):
    rt = spv_runtime_info()
    rng = np.random.default_rng(23)

    # 1a. @vnp.kernel SSBO-only atomic_add
    @vnp.kernel(local_size=64)
    def k_add_ssbo(inp: f32, out_sum: f32, n: int):
        i = global_id_x()
        if i < n:
            atomic_add(out_sum[0], inp[i])

    vals = rng.uniform(-2.0, 3.0, size=128).astype(np.float32)
    out_ssbo = vnp.zeros(1, dtype=np.float32)
    k_add_ssbo[2](vnp.asarray(vals), out_ssbo, 128)
    np.testing.assert_allclose(out_ssbo.to_numpy()[0], vals.sum(), atol=1e-3)
    assert k_add_ssbo.uses_native_atomic_float == rt["atomic_float32_add_active"]
    assert has_atomic_float_add(k_add_ssbo.spirv_bytes) == rt["atomic_float32_add_active"]

    # 1b. @vnp.kernel shared_array + SSBO atomic_add
    @vnp.kernel(local_size=64)
    def k_add_shared(inp: f32, out_sum: f32, n: int):
        s = shared_array(1, "float")
        if local_id_x() == 0:
            s[0] = 0.0
        barrier()
        i = global_id_x()
        if i < n:
            atomic_add(s[0], inp[i])
        barrier()
        if local_id_x() == 0:
            atomic_add(out_sum[0], s[0])

    out_sh = vnp.zeros(1, dtype=np.float32)
    k_add_shared[2](vnp.asarray(vals), out_sh, 128)
    np.testing.assert_allclose(out_sh.to_numpy()[0], vals.sum(), atol=1e-3)
    expect_native = rt["atomic_float32_add_active"] or rt["atomic_shared_float32_add_active"]
    assert k_add_shared.uses_native_atomic_float == expect_native
    assert has_atomic_float_add(k_add_shared.spirv_bytes) == expect_native

    # 2. vnp.bincount(weights=...)
    idx_np = rng.integers(0, 17, size=500, dtype=np.int32)
    w_np = rng.uniform(-1.5, 2.5, size=500).astype(np.float32)
    bc_gpu = vnp.bincount(vnp.asarray(idx_np), weights=vnp.asarray(w_np), minlength=20).to_numpy()
    bc_ref = np.bincount(idx_np, weights=w_np, minlength=20).astype(np.float32)
    np.testing.assert_allclose(bc_gpu, bc_ref, atol=1e-4)
    assert rt["bincount_wf32_uses_atomic_float"] == rt["atomic_float32_add_active"]

    # 3. vktensors fused_embedding_backward + nn.Embedding autograd
    g_out_np = rng.standard_normal((16, 12)).astype(np.float32)
    e_idx_np = rng.integers(0, 8, size=16, dtype=np.int32)
    dw_gpu = fused_embedding_backward(vnp.asarray(g_out_np), vnp.asarray(e_idx_np), 8, 12).to_numpy()
    dw_ref = np.zeros((8, 12), dtype=np.float32)
    np.add.at(dw_ref, e_idx_np, g_out_np)
    np.testing.assert_allclose(dw_gpu, dw_ref, atol=1e-5)
    assert embedding_backward_uses_atomic_float() == rt["atomic_float32_add_active"]

    emb = vt.nn.Embedding(8, 12, seed=5)
    out_e = emb(e_idx_np.reshape(2, 8))
    (out_e * vt.Tensor(g_out_np.reshape(2, 8, 12))).sum().backward()
    np.testing.assert_allclose(emb.weight.grad.to_numpy(), dw_ref, atol=1e-5)

    # 4. vkmodels build_node_histograms
    X_np = rng.standard_normal((256, 4)).astype(np.float32)
    max_bins = 32
    edges = [np.quantile(X_np[:, j], np.linspace(0.05, 0.95, max_bins - 1)).astype(np.float32) for j in range(4)]
    B_np = prebin_features(X_np, edges, max_bins)
    g_np = rng.uniform(-1.0, 1.0, size=256).astype(np.float32)
    h_np = rng.uniform(0.1, 1.5, size=256).astype(np.float32)
    node_idx = np.arange(256, dtype=np.int32)
    feats = np.arange(4, dtype=np.int32)
    Gh_gpu, Hh_gpu = build_node_histograms(
        vnp.asarray(B_np),
        B_np,
        vnp.asarray(g_np),
        vnp.asarray(h_np),
        g_np,
        h_np,
        node_idx,
        feats,
        max_bins,
        use_gpu=True,
    )
    Gh_cpu, Hh_cpu = build_node_histograms(None, B_np, None, None, g_np, h_np, node_idx, feats, max_bins, use_gpu=False)
    np.testing.assert_allclose(Gh_gpu, Gh_cpu, atol=1e-4)
    np.testing.assert_allclose(Hh_gpu, Hh_cpu, atol=1e-4)
    assert hist_uses_atomic_float() == rt["atomic_shared_float32_add_active"]

    # 5. Subprocess with VKCASCADE_DISABLE_ATOMIC_FLOAT=1 checks all CAS fallbacks
    proc = _run_subprocess_script(
        tmp_path / "sub_atomic_add_fallback.py",
        """from __future__ import annotations
import numpy as np
import vknumbers as vnp
from vkmodels._hist_gpu import build_node_histograms, hist_uses_atomic_float, prebin_features
from vknumbers import atomic_add, barrier, global_id_x, local_id_x, shared_array
from vknumbers._backend import spv_runtime_info
from vknumbers._spirv_rewrite import has_atomic_float_add
from vktensors._kernels import embedding_backward_uses_atomic_float, fused_embedding_backward

rt = spv_runtime_info()
assert rt["atomic_float32_add_active"] is False
assert rt["atomic_shared_float32_add_active"] is False
assert rt["bincount_wf32_uses_atomic_float"] is False
assert embedding_backward_uses_atomic_float() is False
assert hist_uses_atomic_float() is False

@vnp.kernel(local_size=64)
def k_sh(inp: f32, out_sum: f32, n: int):
    s = shared_array(1, "float")
    if local_id_x() == 0:
        s[0] = 0.0
    barrier()
    i = global_id_x()
    if i < n:
        atomic_add(s[0], inp[i])
    barrier()
    if local_id_x() == 0:
        atomic_add(out_sum[0], s[0])

vals = np.linspace(-1.0, 2.0, 128, dtype=np.float32)
out_s = vnp.zeros(1, dtype=np.float32)
k_sh[2](vnp.asarray(vals), out_s, 128)
assert k_sh.uses_native_atomic_float is False
assert has_atomic_float_add(k_sh.spirv_bytes) is False
np.testing.assert_allclose(out_s.to_numpy()[0], vals.sum(), atol=1e-3)

idx = np.array([0, 2, 2, 5, 2], dtype=np.int32)
w = np.array([1.0, 2.5, -0.5, 4.0, 1.0], dtype=np.float32)
np.testing.assert_allclose(
    vnp.bincount(vnp.asarray(idx), weights=vnp.asarray(w), minlength=6).to_numpy(),
    np.bincount(idx, weights=w, minlength=6),
    atol=1e-5,
)

g = np.ones((4, 3), dtype=np.float32) * 1.5
ei = np.array([1, 1, 0, 2], dtype=np.int32)
dw = fused_embedding_backward(vnp.asarray(g), vnp.asarray(ei), 4, 3).to_numpy()
dw_ref = np.zeros((4, 3), dtype=np.float32)
np.add.at(dw_ref, ei, g)
np.testing.assert_allclose(dw, dw_ref, atol=1e-6)

rng = np.random.default_rng(7)
X_np = rng.standard_normal((128, 2)).astype(np.float32)
edges = [np.quantile(X_np[:, j], np.linspace(0.1, 0.9, 15)).astype(np.float32) for j in range(2)]
B = prebin_features(X_np, edges, 16)
gn = np.ones(128, dtype=np.float32)
hn = np.full(128, 0.5, dtype=np.float32)
ni = np.arange(128, dtype=np.int32)
fi = np.arange(2, dtype=np.int32)
Gg, Hg = build_node_histograms(vnp.asarray(B), B, vnp.asarray(gn), vnp.asarray(hn), gn, hn, ni, fi, 16, use_gpu=True)
Gc, Hc = build_node_histograms(None, B, None, None, gn, hn, ni, fi, 16, use_gpu=False)
np.testing.assert_allclose(Gg, Gc, atol=1e-5)
np.testing.assert_allclose(Hg, Hc, atol=1e-5)
print("OK")
""",
        {"VKCASCADE_DISABLE_ATOMIC_FLOAT": "1"},
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_kernel_extended_dtypes_and_int64_atomics():
    rt = spv_runtime_info()

    if rt["fp64_active"]:
        @vnp.kernel(local_size=64)
        def k_f64(a: f64, b: f64, n: int, scale: float64):
            i = global_id_x()
            if i < n:
                b[i] = a[i] * scale + 0.123456789012345

        a_np = np.linspace(-3.0, 3.0, 128, dtype=np.float64)
        scale = 1.987654321098765
        out_f64 = vnp.zeros(128, dtype=np.float64)
        k_f64[2](vnp.asarray(a_np), out_f64, 128, scale)
        np.testing.assert_allclose(out_f64.to_numpy(), a_np * scale + 0.123456789012345, rtol=1e-13, atol=1e-13)

    if rt["int64_active"] and rt["int64_atomics_active"]:
        @vnp.kernel(local_size=64)
        def k_u64_atom(acc: u64, n: int, inc: uint64):
            i = global_id_x()
            if i < n:
                atomic_add(acc[0], inc)

        inc = (1 << 33) + 7
        acc = vnp.zeros(1, dtype=np.uint64)
        k_u64_atom[2](acc, 128, inc)
        assert int(acc.to_numpy()[0]) == 128 * inc
        assert has_int64_atomics(k_u64_atom.spirv_bytes) is True

    if rt["fp16_active"] and rt["int8_active"] and rt["storage_8bit_active"]:
        @vnp.kernel(local_size=64)
        def k_narrow(a: f16, b: i8, c: u8, out_f16: f16, out_i8: i8, out_u8: u8, n: int):
            i = global_id_x()
            if i < n:
                out_f16[i] = float16(float(a[i]) * 2.0 + 1.0)
                out_i8[i] = int8(int(b[i]) - 3)
                out_u8[i] = uint8(int(c[i]) + 5)

        a16 = np.linspace(-8.0, 8.0, 64, dtype=np.float16)
        b8 = np.arange(-30, 34, dtype=np.int8)
        c8 = np.arange(0, 64, dtype=np.uint8)
        o16 = vnp.zeros(64, dtype=np.float16)
        oi8 = vnp.zeros(64, dtype=np.int8)
        ou8 = vnp.zeros(64, dtype=np.uint8)
        k_narrow[1](vnp.asarray(a16), vnp.asarray(b8), vnp.asarray(c8), o16, oi8, ou8, 64)
        np.testing.assert_allclose(o16.to_numpy(), (a16.astype(np.float32) * 2.0 + 1.0).astype(np.float16))
        np.testing.assert_array_equal(oi8.to_numpy(), b8 - np.int8(3))
        np.testing.assert_array_equal(ou8.to_numpy(), c8 + np.uint8(5))


def test_vkquantum_and_vkmath_fp64():
    rt = spv_runtime_info()
    assert vkq.fp64_supported() == rt["fp64_active"]
    if not vkq.fp64_supported():
        return

    # 1. 4-qubit GHZ state in complex128
    qc_ghz = vkq.QuantumCircuit(4).h(0).cx(0, 1).cx(1, 2).cx(2, 3)
    sv_ghz = qc_ghz.run(dtype=np.float64)
    assert sv_ghz.dtype == np.dtype(np.float64)
    assert sv_ghz.complex_dtype == np.dtype(np.complex128)
    probs = sv_ghz.probabilities().to_numpy()
    assert probs.dtype == np.dtype(np.float64)
    assert abs(probs[0] - 0.5) < 1e-14 and abs(probs[-1] - 0.5) < 1e-14

    # 2. 6-qubit QFT vs exact FFT
    sv_qft = vkq.QuantumCircuit(6).x(3).x(5).qft().run(dtype=np.float64)
    vec = sv_qft.to_complex_numpy()
    assert vec.dtype == np.dtype(np.complex128)
    x = np.zeros(64, dtype=np.complex128)
    x[5] = 1.0
    ref_qft = np.fft.ifft(x) * math.sqrt(64.0)
    assert float(np.max(np.abs(vec - ref_qft))) < 1e-13

    # 3. 6-qubit Grover search in FP64
    sv_g, _ = vkq.grover_search(6, 42, dtype=np.float64)
    assert sv_g.dtype == np.dtype(np.float64)
    probs_g = sv_g.probabilities().to_numpy()
    assert int(np.argmax(probs_g)) == 42
    assert float(probs_g[42]) > 0.99

    # 4. expectation_pauli accuracy (< 1e-13)
    sv3 = vkq.StateVector(3, dtype=np.float64).h(0).ry(0.7, 1).rx(1.1, 2).cx(0, 1).cz(1, 2)
    psi = sv3.to_complex_numpy()
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    ops = {"I": I, "X": X, "Y": Y, "Z": Z}
    for pstr in ("ZII", "XXI", "YYZ"):
        mat = np.kron(np.kron(ops[pstr[0]], ops[pstr[1]]), ops[pstr[2]])
        exact = float(np.real(np.vdot(psi, mat @ psi)))
        assert abs(sv3.expectation_pauli(pstr) - exact) < 1e-13

    # 5. vkmath.special.erf / erfc in float64
    xs = np.linspace(-4.5, 4.5, 65, dtype=np.float64)
    y_erf = special.erf(xs, dtype=np.float64)
    y_erfc = special.erfc(xs, dtype=np.float64)
    assert y_erf.dtype == np.dtype(np.float64) and y_erfc.dtype == np.dtype(np.float64)
    ref_erf = np.vectorize(math.erf)(xs)
    ref_erfc = np.vectorize(math.erfc)(xs)
    assert float(np.max(np.abs(y_erf.to_numpy() - ref_erf))) < 1e-12
    assert float(np.max(np.abs(y_erfc.to_numpy() - ref_erfc))) < 1e-12


def test_kernel_subgroups_reconvergence_and_quad_control(tmp_path: Path):
    rt = spv_runtime_info()

    @vnp.kernel(local_size=64)
    def k_sg_basic(inp: f32, out_add: f32, out_inc: f32, out_shuf: f32, out_sgsz: i32, n: int):
        i = global_id_x()
        if i < n:
            sz = subgroup_size()
            out_sgsz[i] = sz
            v = inp[i]
            out_add[i] = subgroup_add(v)
            out_inc[i] = subgroup_inclusive_add(v)
            nxt = (subgroup_lane_id() + 1) % sz
            out_shuf[i] = subgroup_shuffle(v, nxt)

    inp_np = np.arange(1, 65, dtype=np.float32) * 0.25
    oa = vnp.zeros(64, dtype=np.float32)
    oi = vnp.zeros(64, dtype=np.float32)
    osh = vnp.zeros(64, dtype=np.float32)
    osz = vnp.zeros(64, dtype=np.int32)
    k_sg_basic[1](vnp.asarray(inp_np), oa, oi, osh, osz, 64)

    sg_sz = int(osz.to_numpy()[0])
    assert sg_sz >= 1 and 64 % sg_sz == 0
    oa_np, oi_np, osh_np = oa.to_numpy(), oi.to_numpy(), osh.to_numpy()
    for base in range(0, 64, sg_sz):
        chunk = inp_np[base : base + sg_sz]
        np.testing.assert_allclose(oa_np[base : base + sg_sz], chunk.sum(), atol=1e-4)
        np.testing.assert_allclose(oi_np[base : base + sg_sz], np.cumsum(chunk), atol=1e-4)
        np.testing.assert_allclose(osh_np[base : base + sg_sz], np.roll(chunk, -1), atol=1e-5)

    if rt["subgroup_rotate_active"]:
        @vnp.kernel(local_size=64)
        def k_rot(inp: f32, out_rot: f32, out_crot: f32, n: int):
            i = global_id_x()
            if i < n:
                v = inp[i]
                out_rot[i] = subgroup_rotate(v, 1)
                out_crot[i] = subgroup_clustered_rotate(v, 1, 4)

        orot = vnp.zeros(64, dtype=np.float32)
        ocrot = vnp.zeros(64, dtype=np.float32)
        k_rot[1](vnp.asarray(inp_np), orot, ocrot, 64)
        assert k_rot.uses_subgroup_rotate is True
        for base in range(0, 64, sg_sz):
            chunk = inp_np[base : base + sg_sz]
            np.testing.assert_allclose(orot.to_numpy()[base : base + sg_sz], np.roll(chunk, -1), atol=1e-5)
        for base in range(0, 64, 4):
            np.testing.assert_allclose(ocrot.to_numpy()[base : base + 4], np.roll(inp_np[base : base + 4], -1), atol=1e-5)
    else:
        try:
            @vnp.kernel(local_size=64)
            def k_rot_unavail(inp: f32, out: f32):
                i = global_id_x()
                out[i] = subgroup_rotate(inp[i], 1)

            raise AssertionError("Expected RuntimeError when subgroup_rotate is unavailable")
        except RuntimeError:
            pass

    if rt["maximal_reconvergence_active"] and rt["quad_control_active"]:
        @vnp.kernel(local_size=64, maximal_reconvergence=True)
        def k_quad(inp: f32, out_all: i32, out_any: i32, n: int):
            i = global_id_x()
            if i < n:
                cond = inp[i] > 0.0
                out_all[i] = 1 if subgroup_quad_all(cond) else 0
                out_any[i] = 1 if subgroup_quad_any(cond) else 0

        q_in = np.ones(64, dtype=np.float32)
        q_in[4] = -1.0       # quad 1 mixed [-1, 1, 1, 1] -> all=0, any=1
        q_in[8:12] = -2.0    # quad 2 all negative -> all=0, any=0
        q_all = vnp.zeros(64, dtype=np.int32)
        q_any = vnp.zeros(64, dtype=np.int32)
        k_quad[1](vnp.asarray(q_in), q_all, q_any, 64)

        assert k_quad.uses_maximal_reconvergence is True
        assert k_quad.uses_quad_control is True
        assert has_maximal_reconvergence(k_quad.spirv_bytes) is True
        assert has_quad_control(k_quad.spirv_bytes) is True

        q_all_np, q_any_np = q_all.to_numpy(), q_any.to_numpy()
        assert np.all(q_all_np[0:4] == 1) and np.all(q_any_np[0:4] == 1)
        assert np.all(q_all_np[4:8] == 0) and np.all(q_any_np[4:8] == 1)
        assert np.all(q_all_np[8:12] == 0) and np.all(q_any_np[8:12] == 0)

        proc = _run_subprocess_script(
            tmp_path / "sub_no_reconv.py",
            """from __future__ import annotations
from vknumbers._backend import spv_runtime_info

rt = spv_runtime_info()
assert rt["maximal_reconvergence_active"] is False
assert rt["quad_control_active"] is False
print("OK")
""",
            {"VKCASCADE_DISABLE_MAXIMAL_RECONVERGENCE": "1"},
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_kernel_bda_zero_descriptor_pointers():
    @vnp.kernel(local_size=64)
    def k_bda_scale(a: f32_ptr, b: f32_ptr, n: int, scale: float):
        i = global_id_x()
        if i < n:
            b[i] = a[i] * scale + 1.0

    # Tests odd trailing scalar field after two uint64 pointers under std430 alignment
    @vnp.kernel(local_size=64)
    def k_bda_shift(src: f32_ptr, dst: f32_ptr, n: int):
        i = global_id_x()
        if i < n:
            dst[i] = src[i] + 3.0

    assert k_bda_scale.uses_bda is True
    assert k_bda_scale.buf_params == []
    assert k_bda_shift.uses_bda is True
    assert k_bda_shift.buf_params == []

    a_np = np.arange(128, dtype=np.float32) * 0.5
    a_g = vnp.asarray(a_np)
    b_g = vnp.zeros(128, dtype=np.float32)
    c_g = vnp.zeros(128, dtype=np.float32)

    k_bda_scale[2](a_g, b_g, 128, 2.25)
    np.testing.assert_allclose(b_g.to_numpy(), a_np * 2.25 + 1.0, atol=1e-5)

    # Also exercise raw integer device_address invocation
    k_bda_shift[2](int(b_g.device_address), int(c_g.device_address), 128)
    np.testing.assert_allclose(c_g.to_numpy(), a_np * 2.25 + 4.0, atol=1e-5)


def test_kernel_shader_clock(tmp_path: Path):
    rt = spv_runtime_info()
    if not (rt["shader_subgroup_clock_active"] and rt["shader_device_clock_active"]):
        return

    @vnp.kernel(local_size=64)
    def k_clock(out_sg: u64, out_dev: u64, n: int):
        i = global_id_x()
        if i < n:
            t0 = shader_clock()
            d0 = shader_clock_device()
            acc = 0.0
            for k in range(48):
                acc += float(k) * 0.125
            if acc < 0.0:
                out_sg[i] = uint64(0)
            t1 = shader_clock()
            d1 = shader_clock_device()
            out_sg[i] = t1 - t0
            out_dev[i] = d1 - d0

    osg = vnp.zeros(64, dtype=np.uint64)
    odev = vnp.zeros(64, dtype=np.uint64)
    k_clock[1](osg, odev, 64)

    assert k_clock.uses_shader_clock is True
    assert has_shader_clock(k_clock.spirv_bytes) is True
    sg_vals = osg.to_numpy()
    dev_vals = odev.to_numpy()
    assert int(sg_vals.max()) > 0
    assert int(dev_vals.max()) >= 0

    proc = _run_subprocess_script(
        tmp_path / "sub_no_clock.py",
        """from __future__ import annotations
import vknumbers as vnp
from vknumbers import global_id_x, shader_clock
from vknumbers._backend import spv_runtime_info

rt = spv_runtime_info()
assert rt["shader_subgroup_clock_active"] is False
assert rt["shader_device_clock_active"] is False
try:
    @vnp.kernel(local_size=64)
    def k_bad(out: u64):
        out[global_id_x()] = shader_clock()

    raise AssertionError("Expected RuntimeError when shader_clock is disabled")
except RuntimeError:
    pass
print("OK")
""",
        {"VKCASCADE_DISABLE_SHADER_CLOCK": "1"},
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_compute_shader_derivatives_and_gradient_2d(tmp_path: Path):
    rt = spv_runtime_info()
    assert ndimage.uses_compute_shader_derivatives() == rt["compute_derivatives_quads_active"]

    def _ref_quad_grad(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = arr.shape
        gx_r = np.empty_like(arr, dtype=np.float32)
        gy_r = np.empty_like(arr, dtype=np.float32)
        for y in range(h):
            y0 = min(y & ~1, h - 1)
            y1 = min(y | 1, h - 1)
            for x in range(w):
                x0 = min(x & ~1, w - 1)
                x1 = min(x | 1, w - 1)
                gx_r[y, x] = arr[y, x1] - arr[y, x0]
                gy_r[y, x] = arr[y1, x] - arr[y0, x]
        return gx_r, gy_r, np.abs(gx_r) + np.abs(gy_r)

    if rt["compute_derivatives_quads_active"]:
        @vnp.kernel(local_size=(8, 8, 1), derivative_group="quads")
        def k_quad_deriv(inp: f32, gx: f32, gy: f32, fw: f32, w: int, h: int):
            x = global_id_x()
            y = global_id_y()
            cx = min(x, w - 1)
            cy = min(y, h - 1)
            v = inp[cy * w + cx]
            dx = dFdxFine(v)
            dy = dFdyFine(v)
            f = fwidth(v)
            if x < w and y < h:
                idx = y * w + x
                gx[idx] = dx
                gy[idx] = dy
                fw[idx] = f

        assert k_quad_deriv.uses_compute_derivatives is True
        assert has_compute_derivatives(k_quad_deriv.spirv_bytes) == "quads"

        rng = np.random.default_rng(42)
        img_odd = rng.uniform(-5.0, 5.0, size=(7, 9)).astype(np.float32)
        gx_o = vnp.zeros((7, 9), dtype=np.float32)
        gy_o = vnp.zeros((7, 9), dtype=np.float32)
        fw_o = vnp.zeros((7, 9), dtype=np.float32)
        k_quad_deriv[(2, 1)](vnp.asarray(img_odd), gx_o, gy_o, fw_o, 9, 7)

        rx, ry, rmag = _ref_quad_grad(img_odd)
        rmag_coarse = rmag.copy()
        for qy in range(0, img_odd.shape[0], 2):
            for qx in range(0, img_odd.shape[1], 2):
                y_end = min(qy + 2, img_odd.shape[0])
                x_end = min(qx + 2, img_odd.shape[1])
                rmag_coarse[qy:y_end, qx:x_end] = rmag[qy, qx]
        np.testing.assert_allclose(gx_o.to_numpy(), rx, atol=1e-5)
        np.testing.assert_allclose(gy_o.to_numpy(), ry, atol=1e-5)
        fw_np = fw_o.to_numpy()
        assert np.all(np.isclose(fw_np, rmag, atol=1e-5) | np.isclose(fw_np, rmag_coarse, atol=1e-5))

    # Test vkmath.ndimage.gradient_2d on both even and odd shapes
    rng = np.random.default_rng(99)
    for shape in ((8, 10), (5, 7)):
        img = rng.uniform(-3.0, 4.0, size=shape).astype(np.float32)
        gx_g, gy_g, mag_g = ndimage.gradient_2d(img)
        rx, ry, rmag = _ref_quad_grad(img)
        np.testing.assert_allclose(gx_g.to_numpy(), rx, atol=1e-6)
        np.testing.assert_allclose(gy_g.to_numpy(), ry, atol=1e-6)
        np.testing.assert_allclose(mag_g.to_numpy(), rmag, atol=1e-6)

    # Portable fallback under VKCASCADE_DISABLE_COMPUTE_DERIVATIVES=1
    proc = _run_subprocess_script(
        tmp_path / "sub_no_derivs.py",
        """from __future__ import annotations
import numpy as np
from vknumbers._backend import spv_runtime_info
from vkmath import ndimage

rt = spv_runtime_info()
assert rt["compute_derivatives_quads_active"] is False
assert ndimage.uses_compute_shader_derivatives() is False

img = np.arange(35, dtype=np.float32).reshape(5, 7)
gx, gy, mag = ndimage.gradient_2d(img)
gx_n, gy_n, mag_n = gx.to_numpy(), gy.to_numpy(), mag.to_numpy()
assert gx_n[0, 0] == 1.0 and gx_n[0, 6] == 0.0
assert gy_n[0, 0] == 7.0 and gy_n[4, 0] == 0.0
np.testing.assert_allclose(mag_n, np.abs(gx_n) + np.abs(gy_n), atol=1e-6)
print("OK")
""",
        {"VKCASCADE_DISABLE_COMPUTE_DERIVATIVES": "1"},
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

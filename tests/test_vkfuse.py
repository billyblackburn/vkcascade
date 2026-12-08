"""Tests for vknumbers.fuse: lazy elementwise & reduction kernel fusion (GLSL 450 -> SPIR-V)."""

import sys
import numpy as np
import pytest
import vknumbers as vnp


def test_fuse_gaussian_context_and_glsl_inspection():
    rng = np.random.default_rng(0)
    x_np = rng.normal(size=4096).astype(np.float32)
    x = vnp.array(x_np)
    mu, s = 0.35, 1.25

    assert not vnp.is_fusing()
    with vnp.fuse() as f:
        assert vnp.is_fusing()
        y = vnp.exp(-((x - mu) ** 2) / (2.0 * s ** 2))
        assert y._lazy is not None
    assert not vnp.is_fusing()
    assert y._lazy is None

    expected = np.exp(-((x_np - mu) ** 2) / (2.0 * s ** 2)).astype(np.float32)
    np.testing.assert_allclose(y.to_numpy(), expected, rtol=1e-5, atol=1e-5)
    assert f.stats["dispatches"] == 1
    assert f.last_glsl is not None and "#version 450" in f.last_glsl


def test_fuse_decorator_and_structural_pipeline_cache():
    @vnp.fuse
    def affine_act(x, scale, bias):
        return vnp.relu(x * scale + bias)

    a1 = vnp.array(np.linspace(-2.0, 2.0, 256, dtype=np.float32))
    a2 = vnp.array(np.linspace(-3.0, 3.0, 512, dtype=np.float32))

    y1 = affine_act(a1, 1.5, -0.25)
    y2 = affine_act(a2, 2.5, 0.75)

    np.testing.assert_allclose(y1.to_numpy(), np.maximum(a1.to_numpy() * 1.5 - 0.25, 0.0), atol=1e-5)
    np.testing.assert_allclose(y2.to_numpy(), np.maximum(a2.to_numpy() * 2.5 + 0.75, 0.0), atol=1e-5)
    # Second call with different size and different scalars must hit the compiled SPIR-V cache!
    assert affine_act.stats["shaders_cached"] >= 1


def test_fuse_cse_and_vram_savings():
    rng = np.random.default_rng(7)
    a_np = rng.normal(size=(512, 512)).astype(np.float32)
    b_np = rng.normal(size=(512, 512)).astype(np.float32)
    a, b = vnp.array(a_np), vnp.array(b_np)

    with vnp.profile_memory() as prof_eager:
        c_e = (a + b) * 0.5
        y_e = vnp.sin(c_e) + vnp.cos(c_e)

    with vnp.profile_memory() as prof_fused:
        with vnp.fuse() as f:
            c_f = (a + b) * 0.5
            y_f = vnp.sin(c_f) + vnp.cos(c_f)

    np.testing.assert_allclose(y_f.to_numpy(), y_e.to_numpy(), rtol=1e-5, atol=1e-5)
    assert f.stats["dispatches"] == 1
    assert prof_fused["allocs"] == 1
    assert prof_fused["allocs"] < prof_eager["allocs"]
    assert prof_fused["peak_bytes"] < prof_eager["peak_bytes"]
    # CSE: (a + b) * 0.5 should only emit one multiplication by 0.5 in GLSL
    assert f.last_glsl is not None and f.last_glsl.count("sin(") == 1 and f.last_glsl.count("cos(") == 1


def test_fuse_multi_output_same_shape():
    x_np = np.linspace(-2.0, 2.0, 1024, dtype=np.float32)
    x = vnp.array(x_np)

    with vnp.fuse() as f:
        s = vnp.sin(x)
        c = vnp.cos(x)

    np.testing.assert_allclose(s.to_numpy(), np.sin(x_np), atol=1e-5)
    np.testing.assert_allclose(c.to_numpy(), np.cos(x_np), atol=1e-5)
    assert f.stats["dispatches"] == 1
    assert f.stats["outputs_realized"] == 2
    assert f.last_glsl is not None and "out0[" in f.last_glsl and "out1[" in f.last_glsl


def test_fuse_broadcasting_and_sliced_views():
    rng = np.random.default_rng(11)
    M_np = rng.normal(size=(32, 16)).astype(np.float32)
    row_np = rng.normal(size=(1, 16)).astype(np.float32)
    col_np = rng.normal(size=(32, 1)).astype(np.float32)
    M, row, col = vnp.array(M_np), vnp.array(row_np), vnp.array(col_np)

    with vnp.fuse() as f:
        out = (M + row) * col

    np.testing.assert_allclose(out.to_numpy(), (M_np + row_np) * col_np, rtol=1e-5, atol=1e-5)
    assert f.stats["dispatches"] == 1

    # Zero-copy sliced view
    v_np = np.arange(200, dtype=np.float32)
    v = vnp.array(v_np)
    s1 = v[20:120]
    s2 = v[50:150]
    with vnp.fuse() as f2:
        out_s = vnp.sqrt(s1 + s2)
    np.testing.assert_allclose(out_s.to_numpy(), np.sqrt(v_np[20:120] + v_np[50:150]), atol=1e-5)
    assert f2.stats["dispatches"] == 1

    # 3D general nd4 broadcast
    a3_np = rng.normal(size=(4, 1, 8)).astype(np.float32)
    b3_np = rng.normal(size=(1, 6, 8)).astype(np.float32)
    with vnp.fuse() as f3:
        c3 = vnp.array(a3_np) * vnp.array(b3_np) + 1.0
    np.testing.assert_allclose(c3.to_numpy(), a3_np * b3_np + 1.0, rtol=1e-5, atol=1e-5)
    assert f3.stats["dispatches"] == 1


def test_fuse_where_clip_comparisons_and_math_ops():
    rng = np.random.default_rng(13)
    x_np = rng.uniform(0.2, 3.0, size=512).astype(np.float32)
    y_np = rng.uniform(-2.0, 2.0, size=512).astype(np.float32)
    x, y = vnp.array(x_np), vnp.array(y_np)

    with vnp.fuse() as f:
        cond = (y > 0.0)
        z = vnp.where(cond, vnp.power(x, 1.5), vnp.clip(vnp.arctan2(y, x), -1.0, 1.0))
        z = vnp.logaddexp(z, 0.5)

    exp_z = np.where(y_np > 0.0, np.power(x_np, 1.5), np.clip(np.arctan2(y_np, x_np), -1.0, 1.0))
    exp_z = np.logaddexp(exp_z, 0.5).astype(np.float32)
    np.testing.assert_allclose(z.to_numpy(), exp_z, rtol=1e-4, atol=1e-4)
    assert f.stats["dispatches"] == 1


def test_fuse_reductions_row_and_full_1stage_and_2stage():
    rng = np.random.default_rng(17)

    # 1. Row reduction (axis=-1): sum, mean, max, min, prod
    A_np = rng.uniform(0.5, 1.5, size=(64, 300)).astype(np.float32)
    B_np = rng.uniform(0.5, 1.5, size=(64, 300)).astype(np.float32)
    A, B = vnp.array(A_np), vnp.array(B_np)

    with vnp.fuse() as f_row:
        r_sum = vnp.sum((A - B) ** 2, axis=-1)
        r_mean = vnp.mean(A + B, axis=-1)
        r_max = vnp.max(A * B, axis=-1)
        r_min = vnp.min(A - B, axis=-1)

    np.testing.assert_allclose(r_sum.to_numpy(), np.sum((A_np - B_np) ** 2, axis=-1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r_mean.to_numpy(), np.mean(A_np + B_np, axis=-1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(r_max.to_numpy(), np.max(A_np * B_np, axis=-1), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(r_min.to_numpy(), np.min(A_np - B_np, axis=-1), rtol=1e-5, atol=1e-5)
    assert f_row.stats["dispatches"] == 4

    # 2. Full 1-stage reduction (<= 65,536 elements): MSE loss in 1 dispatch, 0 intermediates!
    y_np = rng.normal(size=4096).astype(np.float32)
    yh_np = rng.normal(size=4096).astype(np.float32)
    y, yh = vnp.array(y_np), vnp.array(yh_np)
    with vnp.fuse() as f1:
        mse1 = vnp.mean((y - yh) ** 2)
    np.testing.assert_allclose(float(mse1.item()), float(np.mean((y_np - yh_np) ** 2)), rtol=1e-4, atol=1e-4)
    assert f1.stats["dispatches"] == 1

    # 3. Full 2-stage reduction (> 65,536 elements)
    big_a = rng.normal(size=100_000).astype(np.float32)
    big_b = rng.normal(size=100_000).astype(np.float32)
    with vnp.fuse() as f2:
        mse2 = vnp.mean((vnp.array(big_a) - vnp.array(big_b)) ** 2)
    np.testing.assert_allclose(float(mse2.item()), float(np.mean((big_a - big_b) ** 2)), rtol=1e-4, atol=1e-4)
    assert f2.stats["dispatches"] == 2


def test_fuse_auto_realize_on_non_fusable_op():
    rng = np.random.default_rng(23)
    A_np = rng.normal(size=(16, 16)).astype(np.float32)
    B_np = rng.normal(size=(16, 16)).astype(np.float32)
    A, B = vnp.array(A_np), vnp.array(B_np)

    with vnp.fuse():
        C = vnp.relu(A + 0.5)
        assert C._lazy is not None
        # Passing lazy array into matmul auto-realizes seamlessly
        D = C @ B
        assert C._lazy is None

    np.testing.assert_allclose(D.to_numpy(), np.maximum(A_np + 0.5, 0.0) @ B_np, rtol=1e-4, atol=1e-4)


def test_fuse_cpu_fallback(monkeypatch):
    monkeypatch.setattr(sys.modules["vknumbers.fuse"], "is_vulkan_available", lambda: False)
    x_np = np.linspace(-2.0, 2.0, 128, dtype=np.float32)
    x = vnp.array(x_np)

    with vnp.fuse():
        y = vnp.exp(-x * x)
        s = vnp.mean(y)

    np.testing.assert_allclose(y.to_numpy(), np.exp(-x_np * x_np), atol=1e-5)
    np.testing.assert_allclose(float(s.item()), float(np.mean(np.exp(-x_np * x_np))), atol=1e-5)


def test_fuse_dynamic_256_byte_push_constants_and_cache_hit(monkeypatch):
    from vknumbers.fuse import max_push_constant_slots

    info = vnp.device_info()
    expected_slots = max(32, min(int(info["max_push_constants_size"]) // 4, 256))
    assert max_push_constant_slots() == expected_slots

    x_np = np.linspace(0.0, 3.0, 256, dtype=np.float32)
    x = vnp.array(x_np)
    scalars1 = [0.01 * (i + 1) for i in range(45)]
    scalars2 = [0.02 * (i + 2) for i in range(45)]

    if expected_slots >= 64:
        with vnp.fuse() as f1:
            acc1 = x
            for c in scalars1:
                acc1 = acc1 + c

        assert f1.last_glsl is not None
        assert "layout(push_constant) uniform PC" in f1.last_glsl
        # pc.n + 45 runtime float push constants = 184 bytes (> 128B legacy cap)
        assert f1.last_glsl.count("float s") == 45
        np.testing.assert_allclose(acc1.to_numpy(), x_np + sum(scalars1), rtol=1e-5, atol=1e-5)

        with vnp.fuse() as f2:
            acc2 = x
            for c in scalars2:
                acc2 = acc2 + c
        assert f2.stats["shaders_cached"] >= 1
        np.testing.assert_allclose(acc2.to_numpy(), x_np + sum(scalars2), rtol=1e-5, atol=1e-5)

    # Verify 128B cap override still executes accurately via inline scalar overflow fallback
    monkeypatch.setenv("VKCASCADE_MAX_PUSH_CONSTANT_BYTES", "128")
    assert max_push_constant_slots() == 32
    with vnp.fuse() as f3:
        acc3 = x
        for c in scalars1:
            acc3 = acc3 + c
    assert f3.last_glsl is not None
    assert f3.last_glsl.count("float s") <= 30
    np.testing.assert_allclose(acc3.to_numpy(), x_np + sum(scalars1), rtol=1e-5, atol=1e-5)

"""Tests for #2 (async SPIR-V command-buffer batching in libvknumpy) and #3 (zero-copy native SPIR-V replacing ncnn)."""

import numpy as np
import vknumpy as vnp
from vknumpy._backend import lib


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

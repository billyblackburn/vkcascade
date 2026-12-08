"""Tests for Philox-4x32-10 Vulkan GPU PRNG (vknumbers.random)."""

import numpy as np
import pytest
import vknumbers as vnp


def test_philox_zero_pcie_uploads_and_determinism():
    assert vnp.is_vulkan_available()

    rng1 = vnp.random.default_rng(42)
    rng2 = vnp.random.default_rng(42)

    u_before = vnp.memory_info()["upload_bytes"]
    a1 = rng1.uniform(-2.0, 3.0, size=(512, 128))
    b1 = rng1.normal(1.5, 2.0, size=(512, 128))
    c1 = rng1.integers(-10, 20, size=(1024,))
    d1 = rng1.bernoulli(0.25, size=(1024,))
    e1 = rng1.exponential(scale=3.0, size=(1024,))
    u_after = vnp.memory_info()["upload_bytes"]

    assert u_after == u_before, f"Expected 0 CPU->GPU uploads, saw {u_after - u_before} bytes"

    # Reproducibility from same seed
    a2 = rng2.uniform(-2.0, 3.0, size=(512, 128))
    b2 = rng2.normal(1.5, 2.0, size=(512, 128))
    c2 = rng2.integers(-10, 20, size=(1024,))
    np.testing.assert_array_equal(a1.to_numpy(), a2.to_numpy())
    np.testing.assert_array_equal(b1.to_numpy(), b2.to_numpy())
    np.testing.assert_array_equal(c1.to_numpy(), c2.to_numpy())

    # Stream counter advances so consecutive draws differ
    a3 = rng1.uniform(-2.0, 3.0, size=(512, 128))
    assert not np.array_equal(a1.to_numpy(), a3.to_numpy())


def test_philox_distributions_and_statistics():
    rng = vnp.random.default_rng(1234)
    n = 200_000

    # Uniform [-2, 4): mean = 1.0, var = 36/12 = 3.0
    u = rng.uniform(-2.0, 4.0, size=(n,)).to_numpy()
    assert u.min() >= -2.0 and u.max() < 4.0
    assert abs(float(u.mean()) - 1.0) < 0.03
    assert abs(float(u.var()) - 3.0) < 0.05

    # Normal(loc=-3.0, scale=2.5)
    z = rng.normal(-3.0, 2.5, size=(n,)).to_numpy()
    assert np.isfinite(z).all()
    assert abs(float(z.mean()) - (-3.0)) < 0.03
    assert abs(float(z.std()) - 2.5) < 0.03

    # Integers [-5, 5): mean = -0.5
    ri = rng.integers(-5, 5, size=(n,)).to_numpy()
    assert ri.min() == -5 and ri.max() == 4
    assert abs(float(ri.mean()) - (-0.5)) < 0.03

    # Bernoulli(0.35)
    br = rng.bernoulli(0.35, size=(n,)).to_numpy()
    assert set(np.unique(br).tolist()).issubset({0.0, 1.0})
    assert abs(float(br.mean()) - 0.35) < 0.01

    # Exponential(scale=2.5): mean = 2.5, std = 2.5
    ex = rng.exponential(2.5, size=(n,)).to_numpy()
    assert ex.min() >= 0.0 and np.isfinite(ex).all()
    assert abs(float(ex.mean()) - 2.5) < 0.04


def test_philox_permutation_choice_and_edge_cases():
    rng = vnp.random.default_rng(99)

    perm = rng.permutation(200).to_numpy()
    assert perm.shape == (200,)
    assert set(perm.tolist()) == set(range(200))

    samp = rng.choice(200, size=(50,), replace=False).to_numpy()
    assert samp.shape == (50,)
    assert len(set(samp.tolist())) == 50

    arr = vnp.arange(0, 20, dtype=vnp.float32)
    picked = rng.choice(arr, size=(10,), replace=False).to_numpy()
    assert picked.shape == (10,) and len(set(picked.tolist())) == 10

    # Edge cases: scalar (size=None), empty (size=0), float16/int64, module-level seed
    assert rng.random(size=None).shape == ()
    assert rng.normal(size=(0, 4)).shape == (0, 4)
    assert rng.integers(0, 10, size=0).shape == (0,)
    assert rng.uniform(size=(8,), dtype=np.float16).dtype == np.float16
    assert rng.integers(0, 10, size=(8,), dtype=np.int64).dtype == np.int64

    vnp.random.seed(7)
    r1 = vnp.random.randn(4, 4).to_numpy()
    vnp.random.seed(7)
    r2 = vnp.random.randn(4, 4).to_numpy()
    np.testing.assert_array_equal(r1, r2)

    with pytest.raises(ValueError):
        rng.integers(5, 5, size=(4,))
    with pytest.raises(ValueError):
        rng.choice(5, size=(6,), replace=False)

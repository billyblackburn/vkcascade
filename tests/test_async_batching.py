"""Implicit batching: results must be correct at every sync point."""

from __future__ import annotations

import numpy as np
import pytest

import vknumbers as vnp


@pytest.fixture(autouse=True)
def _async_off():
    yield
    vnp.set_async(False)


def test_readback_syncs_pending_work():
    a = np.random.default_rng(0).random(4096).astype(np.float32)
    b = np.random.default_rng(1).random(4096).astype(np.float32)
    x, y = vnp.array(a), vnp.array(b)

    vnp.set_async(True)
    c = vnp.add(x, y)
    np.testing.assert_allclose(np.asarray(c.to_numpy()), a + b, rtol=1e-6)


def test_chained_direct_ops_stay_in_one_batch():
    a = np.random.default_rng(2).random(4096).astype(np.float32)
    b = np.random.default_rng(3).random(4096).astype(np.float32)
    x, y = vnp.array(a), vnp.array(b)

    vnp.set_async(True)
    d = vnp.multiply(vnp.add(x, y), x)
    np.testing.assert_allclose(np.asarray(d.to_numpy()), (a + b) * a, rtol=1e-6)


def test_ggml_op_sees_pending_results():
    a = np.random.default_rng(4).random(4096).astype(np.float32)
    b = np.random.default_rng(5).random(4096).astype(np.float32)
    x, y = vnp.array(a), vnp.array(b)

    vnp.set_async(True)
    c = vnp.add(x, y)
    total = vnp.sum(c)  # ggml reads the buffer, so it must sync first
    assert np.isclose(float(np.asarray(total.to_numpy())), (a + b).sum(), rtol=1e-5)


def test_disabling_async_settles_everything():
    a = np.random.default_rng(6).random(1024).astype(np.float32)
    x = vnp.array(a)
    vnp.set_async(True)
    c = vnp.add(x, x)
    vnp.set_async(False)
    np.testing.assert_allclose(np.asarray(c.to_numpy()), a * 2, rtol=1e-6)

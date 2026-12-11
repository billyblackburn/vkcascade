"""Differential tests: the compat spellings must agree with NumPy."""

from __future__ import annotations

import numpy as np
import pytest

import vknumbers as vnp


def gpu(a):
    """Round-trip a vknumbers array to a NumPy array for comparison."""
    return np.asarray(a.to_numpy())


@pytest.mark.parametrize("name", ["amax", "amin", "ptp"])
def test_reductions_match_numpy(name):
    data = np.array([3.5, -1.25, 8.0, 0.5], dtype=np.float32)
    a = vnp.array(data)
    expected = getattr(np, name)(data)
    assert np.isclose(float(gpu(getattr(vnp, name)(a))), float(expected))


def test_reductions_along_axis():
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    a = vnp.array(data)
    assert np.array_equal(gpu(vnp.amax(a, axis=1)), np.amax(data, axis=1))
    assert np.array_equal(gpu(vnp.amin(a, axis=0)), np.amin(data, axis=0))
    assert np.array_equal(gpu(vnp.ptp(a, axis=1)), np.ptp(data, axis=1))


def test_fabs_and_fix():
    data = np.array([-2.7, 2.7, -0.5, 0.5], dtype=np.float32)
    a = vnp.array(data)
    assert np.allclose(gpu(vnp.fabs(a)), np.fabs(data))
    # `numpy.fix` is deprecated in favour of `trunc`; same semantics.
    assert np.allclose(gpu(vnp.fix(a)), np.trunc(data))


def test_around_matches_numpy():
    data = np.array([1.234, -2.567, 3.999], dtype=np.float32)
    a = vnp.array(data)
    assert np.allclose(gpu(vnp.around(a, 2)), np.around(data, 2))
    assert np.allclose(gpu(vnp.around(a)), np.around(data))


@pytest.mark.parametrize("name", ["deg2rad", "radians"])
def test_deg2rad(name):
    data = np.array([0.0, 45.0, 90.0, 180.0], dtype=np.float32)
    assert np.allclose(gpu(getattr(vnp, name)(vnp.array(data))),
                       getattr(np, name)(data))


@pytest.mark.parametrize("name", ["rad2deg", "degrees"])
def test_rad2deg(name):
    data = np.array([0.0, 1.0, np.pi / 2], dtype=np.float32)
    assert np.allclose(gpu(getattr(vnp, name)(vnp.array(data))),
                       getattr(np, name)(data))


def test_logspace():
    got = gpu(vnp.logspace(0.0, 3.0, num=4))
    assert np.allclose(got, np.logspace(0.0, 3.0, num=4), rtol=1e-5)


def test_logspace_other_base():
    got = gpu(vnp.logspace(0.0, 4.0, num=5, base=2.0))
    assert np.allclose(got, np.logspace(0.0, 4.0, num=5, base=2.0), rtol=1e-5)


def test_average_matches_numpy():
    data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    w = np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)
    assert np.isclose(float(gpu(vnp.average(vnp.array(data)))), np.average(data))
    assert np.isclose(float(gpu(vnp.average(vnp.array(data), weights=vnp.array(w)))),
                      np.average(data, weights=w))


def test_atleast_shapes_match_numpy():
    cases = [np.float32(5.0), np.arange(3, dtype=np.float32),
             np.arange(6, dtype=np.float32).reshape(2, 3),
             np.arange(8, dtype=np.float32).reshape(2, 2, 2)]
    for data in cases:
        for name in ("atleast_1d", "atleast_2d", "atleast_3d"):
            got = tuple(gpu(getattr(vnp, name)(vnp.array(data))).shape)
            want = tuple(getattr(np, name)(data).shape)
            assert got == want, f"{name} on shape {np.shape(data)}: {got} != {want}"


def test_atleast_multiple_arguments():
    a = vnp.atleast_2d(vnp.array(np.arange(3, dtype=np.float32)),
                       vnp.array(np.arange(2, dtype=np.float32)))
    assert isinstance(a, list) and len(a) == 2
    assert tuple(a[0].shape) == (1, 3)
    assert tuple(a[1].shape) == (1, 2)


@pytest.mark.parametrize("offset", [0, 1, -1, 2])
def test_diagonal_and_trace(offset):
    data = np.arange(12, dtype=np.float32).reshape(3, 4)
    a = vnp.array(data)
    assert np.allclose(gpu(vnp.diagonal(a, offset)), np.diagonal(data, offset))
    assert np.isclose(float(gpu(vnp.trace(a, offset))), np.trace(data, offset))


def test_broadcast_arrays():
    x = np.arange(3, dtype=np.float32).reshape(3, 1)
    y = np.arange(2, dtype=np.float32).reshape(1, 2)
    got = vnp.broadcast_arrays(vnp.array(x), vnp.array(y))
    want = np.broadcast_arrays(x, y)
    assert len(got) == len(want) == 2
    for g, w in zip(got, want):
        assert tuple(g.shape) == w.shape
        assert np.allclose(gpu(g), w)


@pytest.mark.parametrize("indexing", ["xy", "ij"])
def test_meshgrid(indexing):
    xs = np.array([0.0, 1.0, 2.0], dtype=np.float32)
    ys = np.array([10.0, 20.0], dtype=np.float32)
    got = vnp.meshgrid(vnp.array(xs), vnp.array(ys), indexing=indexing)
    want = np.meshgrid(xs, ys, indexing=indexing)
    assert len(got) == 2
    for g, w in zip(got, want):
        assert tuple(g.shape) == w.shape
        assert np.allclose(gpu(g), w)


def test_cross_vector_and_stack():
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert np.allclose(gpu(vnp.cross(vnp.array(a), vnp.array(b))), np.cross(a, b))

    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    B = np.array([[6.0, 5.0, 4.0], [3.0, 2.0, 1.0]], dtype=np.float32)
    got = gpu(vnp.cross(vnp.array(A), vnp.array(B)))
    assert got.shape == (2, 3)
    assert np.allclose(got, np.cross(A, B))


@pytest.mark.parametrize("shape_a,shape_b", [((2, 2), (2, 2)), ((2, 3), (4, 5)),
                                             ((3,), (4,)), ((2,), (3, 2))])
def test_kron(shape_a, shape_b):
    a = np.arange(np.prod(shape_a), dtype=np.float32).reshape(shape_a) + 1
    b = np.arange(np.prod(shape_b), dtype=np.float32).reshape(shape_b) + 1
    got = gpu(vnp.kron(vnp.array(a), vnp.array(b)))
    want = np.kron(a, b)
    assert got.shape == want.shape
    assert np.allclose(got, want)


def test_block_flat_and_grid():
    A = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    B = np.array([[0.0, 5.0], [6.0, 7.0]], dtype=np.float32)

    flat = gpu(vnp.block([vnp.array(A), vnp.array(B)]))
    assert np.allclose(flat, np.block([A, B]))

    grid = gpu(vnp.block([[vnp.array(A), vnp.array(B)],
                          [vnp.array(B), vnp.array(A)]]))
    assert np.allclose(grid, np.block([[A, B], [B, A]]))


def test_block_promotes_1d_leaves():
    x = np.arange(2, dtype=np.float32)
    y = np.arange(3, dtype=np.float32)
    got = gpu(vnp.block([[vnp.array(x), vnp.array(y)]]))
    assert np.allclose(got, np.block([[x, y]]))

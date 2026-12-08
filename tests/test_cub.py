"""Tests for vknumbers.cub — CUB/Thrust-style SPIR-V parallel primitives."""

import numpy as np
import pytest

import vknumbers as vnp
from vknumbers import cub

SIZES = [1, 7, 1024, 1025, 70_001, 1_100_003]


@pytest.mark.parametrize("n", SIZES)
def test_scan_exact_int32_and_float_ops(n):
    rng = np.random.default_rng(n)
    xi = rng.integers(-1000, 1000, n).astype(np.int32)
    xf = rng.standard_normal(n).astype(np.float32)
    gi, gf = vnp.asarray(xi), vnp.asarray(xf)
    assert np.array_equal(cub.inclusive_scan(gi).to_numpy(), np.cumsum(xi).astype(np.int32))
    ex = cub.exclusive_scan(gi).to_numpy()
    assert ex[0] == 0 and np.array_equal(ex[1:], np.cumsum(xi)[:-1].astype(np.int32))
    assert np.array_equal(cub.inclusive_scan(gi, "max").to_numpy(), np.maximum.accumulate(xi))
    assert np.array_equal(cub.inclusive_scan(gf, "min").to_numpy(), np.minimum.accumulate(xf))
    assert np.allclose(cub.inclusive_scan(gf).to_numpy(), np.cumsum(xf.astype(np.float64)), atol=1e-2 * max(1, n ** 0.5) / 30)
    # vnp.cumsum on int32 is now exact past 2**24
    big = np.full(n, 1 << 10, np.int32)
    assert int(vnp.cumsum(vnp.asarray(big)).to_numpy()[-1]) == n << 10


@pytest.mark.parametrize("n", SIZES)
def test_radix_sort_exact_stable_all_dtypes(n):
    rng = np.random.default_rng(n + 1)
    big = rng.integers(-2**31, 2**31 - 1, n, dtype=np.int64).astype(np.int32)
    xf = rng.standard_normal(n).astype(np.float32)
    dup = rng.integers(0, 5, n).astype(np.int32)
    assert np.array_equal(cub.radix_sort(vnp.asarray(big)).to_numpy(), np.sort(big))
    assert np.array_equal(cub.radix_sort(vnp.asarray(xf)).to_numpy(), np.sort(xf))
    assert np.array_equal(cub.radix_sort(vnp.asarray(xf), descending=True).to_numpy(), np.sort(xf)[::-1])
    assert np.array_equal(cub.argsort(vnp.asarray(dup)).to_numpy(), np.argsort(dup, kind="stable"))
    # vnp.argsort / vnp.sort (1D) route through the exact radix sort
    assert np.array_equal(vnp.argsort(vnp.asarray(big)).to_numpy(), np.argsort(big, kind="stable"))
    assert np.array_equal(vnp.sort(vnp.asarray(big)).to_numpy(), np.sort(big))
    vals = rng.standard_normal(n).astype(np.float32)
    sk, sv = cub.sort_by_key(vnp.asarray(dup), vnp.asarray(vals))
    o = np.argsort(dup, kind="stable")
    assert np.array_equal(sk.to_numpy(), dup[o]) and np.array_equal(sv.to_numpy(), vals[o])


def test_radix_sort_ieee_special_values():
    x = np.array([0.0, -0.0, np.inf, -np.inf, 1e-30, -1e-30, 3.0, -3.0, 1e38, -1e38], np.float32)
    out = cub.radix_sort(vnp.asarray(x)).to_numpy()
    assert np.array_equal(out, np.sort(x))
    assert np.signbit(out[np.where(out == 0)[0][0]])  # -0.0 sorts before +0.0


@pytest.mark.parametrize("n", [5, 4096, 500_001])
def test_compaction_rle_reduce_by_key_histogram(n):
    rng = np.random.default_rng(n + 2)
    xi = rng.integers(-5, 5, n).astype(np.int32)
    xf = rng.standard_normal(n).astype(np.float32)
    flags = (xi > 0).astype(np.int32)
    assert np.array_equal(cub.flagged_indices(vnp.asarray(flags)).to_numpy(), np.flatnonzero(flags))
    assert np.array_equal(cub.select_flagged(vnp.asarray(xf), vnp.asarray(flags)).to_numpy(), xf[flags > 0])
    assert np.array_equal(vnp.flatnonzero(vnp.asarray(xi)).to_numpy(), np.flatnonzero(xi))

    keys = np.sort(rng.integers(0, max(n // 20, 1), n)).astype(np.int32)
    ref_u, ref_i = np.unique(keys, return_index=True)
    ref_cnt = np.diff(np.append(ref_i, n))
    u, c = cub.run_length_encode(vnp.asarray(keys))
    assert np.array_equal(u.to_numpy(), ref_u) and np.array_equal(c.to_numpy(), ref_cnt)
    uk, s = cub.reduce_by_key(vnp.asarray(keys), vnp.asarray(xf), "sum")
    assert np.array_equal(uk.to_numpy(), ref_u)
    assert np.allclose(s.to_numpy(), np.add.reduceat(xf.astype(np.float64), ref_i), atol=1e-3)
    _, mx = cub.reduce_by_key(vnp.asarray(keys), vnp.asarray(xf), "max")
    assert np.array_equal(mx.to_numpy(), np.maximum.reduceat(xf, ref_i))
    _, mean = cub.reduce_by_key(vnp.asarray(keys), vnp.asarray(xf), "mean")
    assert np.allclose(mean.to_numpy(), np.add.reduceat(xf.astype(np.float64), ref_i) / ref_cnt, atol=1e-4)
    _, cnt = cub.reduce_by_key(vnp.asarray(keys), vnp.asarray(xf), "count")
    assert np.array_equal(cnt.to_numpy(), ref_cnt)

    offs = np.append(ref_i, n).astype(np.int32)
    seg = cub.segmented_reduce(vnp.asarray(xf), vnp.asarray(offs), "min").to_numpy()
    assert np.array_equal(seg, np.minimum.reduceat(xf, ref_i))

    h = cub.histogram_even(vnp.asarray(xf), 50, -2.0, 2.0).to_numpy()
    ref_h = np.histogram(xf[(xf >= -2) & (xf < 2)], 50, (-2.0, 2.0))[0]
    assert np.abs(h - ref_h).sum() <= 2 and h.sum() == ref_h.sum()

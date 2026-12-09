"""Autotune launch configurations for a 1-D kernel."""

from __future__ import annotations

import numpy as np
import pytest

import vknumbers as vnp
from vknumbers import global_id_x


@vnp.kernel(local_size=64)
def _saxpy_tune(out: "f32", a: "f32", b: "f32", alpha: float, n: int):
    i = global_id_x()
    if i < n:
        out[i] = alpha * a[i] + b[i]


@vnp.kernel(local_size=(8, 8))
def _two_dimensional(out: "f32", a: "f32", n: int):
    i = global_id_x()
    if i < n:
        out[i] = a[i] + 1.0


def _args(n: int = 65536):
    a = vnp.asarray(np.ones(n, dtype=np.float32))
    b = vnp.asarray(np.ones(n, dtype=np.float32))
    out = vnp.empty(n)
    return out, a, b


def test_autotune_returns_a_correct_variant(tmp_path, monkeypatch):
    monkeypatch.setenv("VKCASCADE_AUTOTUNE_CACHE", str(tmp_path / "cache.json"))
    out, a, b = _args()
    n = 65536

    result = vnp.autotune(
        _saxpy_tune, out, a, b, 2.0, n,
        elements=n, candidates=[64, 128], reps=3, warmup=1, cache=False,
    )

    assert result.local_size[0] in (64, 128)
    assert result.grid == ((n + result.local_size[0] - 1) // result.local_size[0], 1, 1)
    assert result.best_ms > 0 and result.baseline_ms > 0
    assert result.speedup > 0

    # The winner is dispatched before returning, so the output is complete.
    np.testing.assert_allclose(out.to_numpy(), 3.0, rtol=1e-6, atol=1e-6)
    assert result.timings and all(entry.get("ok") for entry in result.timings)


def test_autotune_cache_round_trip(tmp_path, monkeypatch):
    cache = tmp_path / "cache.json"
    monkeypatch.setenv("VKCASCADE_AUTOTUNE_CACHE", str(cache))
    out, a, b = _args()
    n = 65536

    first = vnp.autotune(
        _saxpy_tune, out, a, b, 2.0, n,
        elements=n, candidates=[64, 128], reps=3, warmup=1, cache=True,
    )
    second = vnp.autotune(
        _saxpy_tune, out, a, b, 2.0, n,
        elements=n, candidates=[64, 128], reps=3, warmup=1, cache=True,
    )

    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.local_size == first.local_size
    assert cache.exists()


def test_autotune_rejects_non_1d_kernels(tmp_path, monkeypatch):
    monkeypatch.setenv("VKCASCADE_AUTOTUNE_CACHE", str(tmp_path / "cache.json"))
    out, a, _b = _args(4096)
    with pytest.raises(ValueError, match="one-dimensional"):
        vnp.autotune(_two_dimensional, out, a, 4096, elements=4096, reps=1)


def test_autotune_rejects_non_kernels():
    with pytest.raises(TypeError):
        vnp.autotune(np.zeros(4, dtype=np.float32), elements=4)

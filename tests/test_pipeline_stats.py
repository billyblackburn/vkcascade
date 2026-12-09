"""Driver pipeline statistics (VK_KHR_pipeline_executable_properties)."""

from __future__ import annotations

import numpy as np
import pytest

import vknumbers as vnp
from vknumbers import global_id_x


@vnp.kernel(local_size=64)
def _saxpy(out: "f32", a: "f32", b: "f32", alpha: float, n: int):
    i = global_id_x()
    if i < n:
        out[i] = alpha * a[i] + b[i]


def _dispatch(n: int = 4096) -> None:
    a = vnp.ones(n)
    b = vnp.ones(n)
    out = vnp.empty(n)
    _saxpy[(n + 63) // 64](out, a, b, 2.0, n)
    vnp.flush()


def _stats():
    try:
        return vnp.kernel_stats(_saxpy)
    except RuntimeError as exc:
        if "does not expose" in str(exc):
            pytest.skip(str(exc))
        raise


def test_push_constant_size_matches_dispatch():
    a = vnp.ones(64)
    b = vnp.ones(64)
    out = vnp.empty(64)
    _bufs, push = _saxpy._prepare_dispatch((out, a, b, 2.0, 64))
    assert _saxpy.push_constant_size == len(push)


@vnp.kernel(local_size=64)
def _never_dispatched(out: "f32", a: "f32", b: "f32", alpha: float, n: int):
    i = global_id_x()
    if i < n:
        out[i] = alpha * a[i] + b[i] + 2.7182817


def test_stats_require_a_dispatch():
    # A distinct constant keeps this SPIR-V unique, so another test's cached
    # pipeline cannot satisfy the lookup.
    with pytest.raises(RuntimeError, match="dispatch"):
        vnp.kernel_stats(_never_dispatched)


def test_stats_report_driver_counters():
    _dispatch()
    stats = _stats()

    assert "executables" in stats and stats["executables"]
    executable = stats["executables"][0]
    assert executable["name"]
    assert isinstance(executable["subgroup_size"], int)

    counters = {item["name"]: item["value"] for item in executable["statistics"]}
    assert counters, "driver returned no statistics"
    assert any(isinstance(value, (int, float, bool)) for value in counters.values())

    # RADV/NVIDIA both expose register and spill counters under their own names.
    lowered = " ".join(counters).lower()
    assert "vgpr" in lowered or "register" in lowered


def test_stats_reject_non_kernels():
    with pytest.raises(TypeError):
        vnp.kernel_stats(np.zeros(4, dtype=np.float32))

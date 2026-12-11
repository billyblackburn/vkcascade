"""The advisor is a report, not a policy: it must run and explain itself."""

from __future__ import annotations

from vknumbers.advisor import advise


def test_advise_reports_a_table_and_a_recommendation():
    text = advise(sizes=[4096], op="add")
    assert "backend advisor" in text
    assert "sync gpu" in text and "async gpu" in text
    assert "4,096" in text
    assert "never switch host/device per call" in text


def test_advise_call_times_a_workload_inline():
    import numpy as np
    import vknumbers as vnp

    n = 4096
    x = vnp.zeros((n,), dtype="float32")
    y = vnp.zeros((n,), dtype="float32")
    text = vnp.advise_call(lambda: [vnp.add(x, y) for _ in range(10)],
                           repeats=3, label="tiny loop")
    assert "tiny loop" in text
    assert "wait after each op" in text and "queued" in text
    assert "ms" in text

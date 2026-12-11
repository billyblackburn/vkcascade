"""The advisor is a report, not a policy: it must run and explain itself."""

from __future__ import annotations

from vknumbers.advisor import advise


def test_advise_reports_a_table_and_a_recommendation():
    text = advise(sizes=[4096], op="add")
    assert "backend advisor" in text
    assert "sync gpu" in text and "async gpu" in text
    assert "4,096" in text
    assert "never switch host/device per call" in text

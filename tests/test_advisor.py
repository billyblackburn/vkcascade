"""The advisor is a report, not a policy: it must run and explain itself."""

from __future__ import annotations

from vknumbers.advisor import advise


def test_advise_reports_a_table_and_a_recommendation():
    text = advise(sizes=[4096], op="add")
    assert "backend advisor" in text
    assert "gpu sync" in text and "gpu queued" in text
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
    assert "gpu, waiting" in text and "gpu, queued" in text
    assert "ms" in text


def test_advised_records_a_block_and_attributes_ops(tmp_path, monkeypatch, capfd):
    import numpy as np
    import vknumbers as vnp

    monkeypatch.setenv("VKOPS_ADVISE_HISTORY", str(tmp_path / "history.json"))
    n = 4096
    x = vnp.zeros((n,), dtype="float32")
    y = vnp.zeros((n,), dtype="float32")

    with vnp.advised("adds"):
        for _ in range(10):
            vnp.add(x, y)

    out = capfd.readouterr().out
    assert "adds:" in out and "recorded op" in out
    assert "add" in out or "ggml-binary" in out

    text = vnp.advise_history()
    assert "adds" in text
    assert (tmp_path / "history.json").exists()


def test_history_survives_between_sessions(tmp_path, monkeypatch):
    import numpy as np
    import vknumbers as vnp

    path = tmp_path / "history.json"
    monkeypatch.setenv("VKOPS_ADVISE_HISTORY", str(path))
    x = vnp.zeros((64,), dtype="float32")

    with vnp.advised("tiny"):
        vnp.add(x, x)
    with vnp.advised("tiny"):
        vnp.add(x, x)

    text = vnp.advise_history(label="tiny")
    assert text.count("tiny") == 2
    assert "%" in text  # the second run shows a delta

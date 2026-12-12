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


def test_verdict_distinguishes_faster_from_worth_moving():
    from vknumbers.advisor import _verdict

    # device faster outright, even after paying one round trip
    assert _verdict(50, 400, 100) == "device, even from the host"
    # device faster, but moving would cost more than it saves
    assert _verdict(50, 100, 300) == "device if resident"
    # cpu faster, but moving would cost more than it saves
    assert _verdict(1200, 600, 3600) == "host if resident"
    # cpu faster and one move pays for itself
    assert _verdict(1200, 100, 50) == "host: move it back once"


def test_advised_reports_coverage_and_collapses_nested_ops(tmp_path, monkeypatch, capfd):
    import numpy as np
    import vknumbers as vnp
    from vknumbers.advisor import record_op

    monkeypatch.setenv("VKOPS_ADVISE_HISTORY", str(tmp_path / "history.json"))

    with vnp.advised("nested", history=False):
        with record_op("outer", 1024):
            with record_op("inner", 1024):
                pass

    out = capfd.readouterr().out
    assert "outer" in out
    assert "inner" not in out
    assert "recorded op" in out

    x = vnp.array(np.arange(4096, dtype=np.float32))
    with vnp.advised("sorting", history=False):
        vnp.sort(x)
    out = capfd.readouterr().out
    assert "sort" in out
    assert "argsort" not in out
    assert "take" not in out


def test_advise_measures_reductions_as_well_as_elementwise():
    text = advise(sizes=[65_536], op="sum")
    assert "65,536" in text
    assert "gpu GB/s" in text
    assert "verdict" in text


def test_advise_names_a_flat_bandwidth_plateau(monkeypatch):
    from vknumbers import advisor

    def fake_bench(gpu_op, cpu_op, n, unary=False):
        queued = n * 0.01  # constant bytes/us, so constant GB/s
        return queued * 2, queued, 100.0, 5000.0

    monkeypatch.setattr(advisor, "_bench_op", fake_bench)
    text = advisor.advise(sizes=[1_048_576, 4_194_304], op="add")
    assert "flat at" in text
    assert "bandwidth-bound rather than dispatch-bound" in text


def test_advise_data_is_the_json_cli(monkeypatch, capfd):
    import json
    from vknumbers import advisor

    def fake_bench(gpu_op, cpu_op, n, unary=False):
        return 100.0, 50.0, 10.0, 200.0

    monkeypatch.setattr(advisor, "_bench_op", fake_bench)
    data = advisor.advise_data(sizes=[4096], op="add")
    assert data["op"] == "add"
    assert data["measurements"][0]["n"] == 4096
    assert data["measurements"][0]["gpu_queued_us"] == 50.0
    assert data["measurements"][0]["verdict"] == "host if resident"
    json.dumps(data)  # must be serialisable

    assert advisor.main(["--json", "--sizes", "4096"]) == 0
    out = json.loads(capfd.readouterr().out)
    assert out["measurements"][0]["gpu_sync_us"] == 100.0


def test_advised_compares_against_the_previous_run(tmp_path, monkeypatch, capfd):
    import vknumbers as vnp

    monkeypatch.setenv("VKOPS_ADVISE_HISTORY", str(tmp_path / "history.json"))
    x = vnp.ones((4096,), dtype="float32")
    with vnp.advised("repeat"):
        vnp.sum(x)
    with vnp.advised("repeat"):
        vnp.sum(x)

    out = capfd.readouterr().out
    assert out.count("vs previous run:") == 1

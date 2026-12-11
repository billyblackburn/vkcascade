"""The backend decision must be inspectable, overridable and honest."""

from __future__ import annotations

import numpy as np
import pytest

import vknumbers as vnp


def test_default_constants_predict_a_crossover():
    const = vnp.Constants()
    assert const.crossover() > 0
    assert const.t_gpu(10_000_000) < const.t_cpu(10_000_000)
    assert const.t_gpu(16) > const.t_cpu(16)


def test_decision_explains_itself():
    decision = vnp.CostModelPolicy().choose("add", 1_000_000, None, vnp.Constants())
    assert decision.backend in ("gpu", "cpu")
    text = decision.explain()
    assert "add" in text and "1,000,000" in text and "ms vs cpu" in text


def test_forcing_a_backend_and_restoring_it():
    vnp.set_backend("cpu")
    try:
        assert vnp.choose("add", 1_000_000).backend == "cpu"
        with vnp.backend("gpu"):
            assert vnp.choose("add", 1_000_000).backend == "gpu"
        assert vnp.get_backend() == "cpu"
    finally:
        vnp.set_backend("auto")
    assert vnp.get_backend() == "auto"


def test_auto_mode_consults_the_policy():
    class AlwaysCPU:
        def choose(self, op, n, dtype, const):
            return vnp.Decision(op, n, "cpu", "test policy", 0.0, 0.0)

    previous = vnp.get_backend_policy()
    try:
        vnp.set_backend_policy(AlwaysCPU())
        decision = vnp.choose("add", 10_000_000)
        assert decision.backend == "cpu"
        assert decision.reason == "test policy"
    finally:
        vnp.set_backend_policy(previous)


def test_trace_prints_each_decision(capfd):
    vnp.set_backend_trace(True)
    try:
        vnp.choose("add", 4096)
    finally:
        vnp.set_backend_trace(False)
    assert "add" in capfd.readouterr().out


def test_report_shows_constants_and_recent_choices():
    vnp.choose("median", 2048)
    report = vnp.backend_report()
    for fragment in ("device", "crossover", "recent decisions", "median"):
        assert fragment in report


def test_calibrate_measures_this_machine():
    const = vnp.calibrate(sizes=[4096, 65536, 524288], repeats=2)
    assert const.measured
    assert const.launch_s > 0 and const.gpu_ns_per_elem > 0
    assert const.crossover() > 0
    report = vnp.backend_report()
    assert "launch" in report and "crossover" in report

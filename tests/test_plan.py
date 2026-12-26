import json
import sys

import pytest

from infer_lab import plan as plan_module
from infer_lab.config import Slo
from infer_lab.plan import accuracy_status, make_plan, min_requests, slo_counts, workload_of
from infer_lab.schema import RunRecord, append_run

HEADER = "request_id,error,prompt_tokens,output_tokens,start_s,end_s,chunk_times_s\n"


def _run(run_id, *, concurrency=None, request_rate=None, rps=10.0, **kw):
    base = dict(
        run_id=run_id, timestamp="2026-12-26T00:00:00Z", milestone="M", experiment="exp", repeat_idx=0,
        git_commit="abc", gpu="NVIDIA H100 80GB HBM3", gpu_count=1, interconnect="SXM", driver="1", cuda="1",
        runtime="vllm", runtime_version="1", model="org/Model-8B", precision="fp8", tp=1, dp=1,
        concurrency=concurrency, request_rate=request_rate, input_len=200.0, output_len=100.0,
        req_per_s=rps, tokens_per_s=rps * 100, joules_per_token=0.5, notes="cv_tokens_per_s=0.01",
    )  # fmt: skip
    return RunRecord(**{**base, **kw})


def _plan(runs, met=None, p95=None, sent=1000, **kw):
    """`met`: percent of the requests of a run that met the SLO, 100 unless given."""
    met = met or {}
    kw = {"rps": 25.0} | kw
    p95 = p95 or {r.run_id: 600.0 for r in runs}
    return make_plan(runs, lambda r: (round(met.get(r.run_id, 100.0) * sent / 100), sent), p95, **kw)


def test_picks_the_highest_level_that_meets_the_slo_and_rounds_up():
    runs = [_run("a", concurrency=16, rps=5), _run("b", concurrency=64, rps=10), _run("c", concurrency=256, rps=20)]
    [o] = _plan(runs, met={"c": 98.9}).options

    assert o.point.run_ids == ("b",)
    assert (o.units, o.gpus) == (3, 3)  # 25 / 10
    assert o.load_pct == pytest.approx(100 * 25 / 30)
    assert o.kw_p95 == pytest.approx(1.8)
    assert o.tokens_per_kwh == pytest.approx(3.6e6 / 0.5)
    assert o.usd_per_hour == pytest.approx(3 * 4.39)
    assert o.usd_per_1m_tokens == pytest.approx(3 * 4.39 / (25 * 100 * 3600) * 1e6)  # idle capacity is paid for


def test_attainment_and_throughput_are_means_over_the_accepted_repeats():
    runs = [
        _run("a", concurrency=4, rps=8),
        _run("b", concurrency=4, rps=12),
        _run("bad", concurrency=4, rps=99, notes="cv_tokens_per_s=0.2; discarded"),
    ]
    [o] = _plan(runs, met={"a": 98.0, "b": 100.0, "bad": 0.0}).options
    assert o.point.rps == 10
    assert o.point.attainment_pct == 99
    assert o.point.run_ids == ("a", "b")


def test_a_level_with_only_discarded_repeats_is_reported_not_used():
    runs = [_run("a", concurrency=4), _run("b", concurrency=8, rps=20, notes="cv_tokens_per_s=0.2; discarded")]
    p = _plan(runs)
    assert p.options[0].point.level == "c4"
    assert p.unstable == ["exp c8"]


def test_a_perfect_score_on_too_few_requests_does_not_count():
    assert (min_requests(99), min_requests(90)) == (300, 30)
    runs = [_run("a", concurrency=2), _run("b", concurrency=2, repeat_idx=1)]
    p = _plan(runs, sent=149)  # 298 over both repeats
    assert (p.options, p.rejected, p.too_few) == ([], [], ["exp c2 (298)"])
    assert _plan(runs, sent=150).options[0].point.slo_requests == 300
    assert _plan(runs, sent=149, target_pct=90.0).options


def test_poisson_levels_replace_closed_loop_ones_of_the_same_setup():
    runs = [
        _run("closed", concurrency=256, rps=20),
        _run("q5", request_rate=5, rps=4.8, experiment="exp-poisson"),
        _run("q8", request_rate=8, rps=7.5, experiment="exp-poisson"),
    ]
    [o] = _plan(runs, met={"q8": 50.0}).options
    assert (o.point.level, o.point.rps, o.gpus) == ("q5", 5, 5)  # the offered rate, not the completed one


def test_a_setup_that_never_meets_the_slo_is_rejected_with_its_best_level():
    p = _plan([_run("a", concurrency=1), _run("b", concurrency=4)], met={"a": 97.0, "b": 60.0})
    assert not p.options
    assert (p.rejected[0].best.level, p.rejected[0].best.attainment_pct) == ("c1", 97.0)


def test_two_gpu_setups_count_both_gpus():
    [o] = _plan([_run("a", concurrency=4, gpu_count=2, tp=2)]).options
    assert (o.units, o.gpus) == (3, 6)
    assert o.usd_per_hour == pytest.approx(6 * 4.39)
    assert o.kw_p95 == pytest.approx(1.8)  # a profile's power is already summed over the run's GPUs


def test_max_load_leaves_headroom_and_exact_fits_do_not_round_up():
    runs = [_run("a", concurrency=4)]
    assert _plan(runs, rps=30.0).options[0].gpus == 3
    assert _plan(runs, rps=30.0, max_load=0.5).options[0].gpus == 6
    assert _plan(runs, rps=21.0, max_load=0.7).options[0].gpus == 3  # 21 / (10 * 0.7) is a hair above 3 in floats


def test_demand_in_tokens_gives_the_same_plan():
    runs = [_run("a", concurrency=4)]
    assert _plan(runs, rps=None, tokens_per_s=2500.0) == _plan(runs, rps=25.0)
    with pytest.raises(ValueError):
        _plan(runs, rps=1.0, tokens_per_s=1.0)


def test_what_was_not_measured_stays_none():
    [o] = _plan([_run("a", concurrency=4, gpu="Tesla T4", joules_per_token=None)], p95={"other": 1.0}).options
    assert (o.kw_p95, o.tokens_per_kwh, o.usd_per_hour, o.usd_per_1m_tokens) == (None, None, None, None)


def test_filters_and_least_power_first():
    runs = [_run("big", concurrency=4), _run("small", concurrency=4, gpu="Tesla T4", model="org/Small-3B")]
    p95 = {"big": 600.0, "small": 70.0}
    assert [o.point.run_ids[0] for o in _plan(runs, p95=p95).options] == ["small", "big"]
    assert [o.point.run_ids[0] for o in _plan(runs, p95=p95, gpu="h100").options] == ["big"]
    assert [o.point.run_ids[0] for o in _plan(runs, p95=p95, model="small").options] == ["small"]


def test_workload_of_old_runs_comes_from_their_features():
    assert workload_of(_run("a", concurrency=1)) == "chat"
    assert workload_of(_run("a", concurrency=1, features=["prefix_caching", "shared_prefix=1024"])) == "agentic"
    assert workload_of(_run("a", concurrency=1, features=["long_context=3000"])) == "rag"
    assert workload_of(_run("a", concurrency=1, features=["long_context=1024"], workload="batch")) == "batch"


def test_embeddings_count_input_tokens_and_have_no_slo():
    run = _run(
        "e", concurrency=64, workload="embeddings", input_len=512.0, output_len=None, tokens_per_s=None,
        joules_per_token=None, joules_per_input_token=0.01,
    )  # fmt: skip
    p = make_plan([run], lambda r: pytest.fail("no SLO to check"), {}, tokens_per_s=5120.0, workload="embeddings")
    [o] = p.options
    assert o.point.attainment_pct is None
    assert (o.gpus, o.load_pct) == (1, 100)
    assert o.tokens_per_kwh == pytest.approx(3.6e8)


def test_attainment_counts_failures_and_both_limits(tmp_path):
    path = tmp_path / "requests.csv"
    path.write_text(
        HEADER
        + '0,,10,11,100.0,101.5,"[100.5, 100.6, 101.5]"\n'  # TTFT 500 ms, TPOT 100 ms: met
        + '1,,10,11,100.0,103.5,"[102.5, 103.5]"\n'  # TTFT 2,500 ms
        + '2,,10,11,100.0,102.5,"[100.5, 102.5]"\n'  # TPOT 200 ms
        + "3,HTTP 500,10,0,100.0,100.1,[]\n"
    )
    assert slo_counts(path, Slo(ttft_ms=2000, tpot_ms=101)) == (1, 4)
    assert slo_counts(path, Slo(ttft_ms=3000, tpot_ms=300)) == (3, 4)


def test_accuracy_status(monkeypatch):
    class Rec:
        def __init__(self, experiment, reference=None, limit=None):
            self.experiment, self.reference, self.limit = experiment, reference, limit

    class Held:
        def __init__(self, experiment, passed):
            self.experiment, self.passed = experiment, passed

    monkeypatch.setattr(plan_module, "gates", lambda records: [Held("awq", False), Held("awq", True)])
    records = [Rec("fp16"), Rec("awq", reference="fp16"), Rec("other")]
    assert accuracy_status({"awq"}, records) == "pass"  # the latest run counts
    assert accuracy_status({"fp16", "fp16-poisson"}, records) == "reference"
    assert accuracy_status({"other"}, records) == "not measured"


def test_cli_reads_results_and_cites_run_ids(tmp_path, monkeypatch, capsys):
    append_run(_run("run-1", concurrency=4), tmp_path / "runs.jsonl")
    raw = tmp_path / "raw" / "exp-stamp" / "run-1"
    raw.mkdir(parents=True)
    (raw / "requests.csv").write_text(HEADER + '0,,10,11,100.0,101.0,"[100.5, 101.0]"\n' * 300)
    (tmp_path / "profiles.jsonl").write_text(json.dumps({"run_id": "run-1", "p95_w": 650.0}) + "\n")
    argv = ["plan", "--rps", "25", "--results", str(tmp_path), "--usd-per-hour", "H100=2"]

    monkeypatch.setattr(sys, "argv", argv)
    plan_module.main()
    text = capsys.readouterr().out
    assert "run-1" in text and "6.00" in text and "closed loop" in text

    monkeypatch.setattr(sys, "argv", argv + ["--json"])
    plan_module.main()
    [option] = json.loads(capsys.readouterr().out)["options"]
    assert (option["gpus"], option["kw_p95"], option["usd_per_hour"]) == (3, 1.95, 6.0)

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from infer_lab import accuracy
from infer_lab.accuracy import (
    AccuracyRecord,
    final_number,
    gates,
    lm_eval_command,
    load_records,
    make_record,
    mcnemar_p,
    print_report,
    read_samples,
)
from infer_lab.config import load_experiment

CONFIGS = Path(__file__).parent.parent / "configs/experiments"
AWQ = load_experiment(CONFIGS / "t4_qwen3b_awq.yaml")
ENV = {"git_commit": "abc", "gpu": "Tesla T4", "runtime_version": "0.33.0", "model_revision": None, "lm_eval": "0.4.13"}


def _write_samples(path: Path, right: str, strict: str) -> None:
    """lm-eval's samples file: one line per question and filter, not in doc_id order. `right`: whether each reply
    gives the answer, 4; `strict`: lm-eval's strict-match score."""
    lines = [
        {
            "doc_id": i, "filter": name, "exact_match": float(score[i] == "1"), "prompt_hash": f"p{i}",
            "target": "2 + 2 = 4\n#### 4", "resps": [["So \\boxed{4} for 9." if ok == "1" else "So \\boxed{5}."]],
        }
        for name, score in [("flexible-extract", "0" * len(right)), ("strict-match", strict)]
        for i, ok in reversed(list(enumerate(right)))
    ]  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))


def _record(experiment, correct, minutes, reference=None, prompts_sha="p", limit=None):
    return AccuracyRecord(
        run_id=f"{experiment}-{minutes}",
        timestamp=datetime(2026, 12, 19, tzinfo=timezone.utc) + timedelta(minutes=minutes),
        experiment=experiment,
        reference=reference,
        git_commit="abc",
        gpu="Tesla T4",
        runtime="vllm",
        runtime_version="0.33.0",
        model="m",
        precision="fp16",
        harness_version="0.4.13",
        task="gsm8k",
        num_fewshot=5,
        limit=limit,
        max_gen_toks=1024,
        accuracy_pct=100 * correct.count("1") / len(correct),
        correct=correct,
        prompts_sha=prompts_sha,
    )


def test_awq_is_held_to_the_fp16_baseline():
    assert AWQ.accuracy_reference == load_experiment(CONFIGS / "t4_qwen3b_fp16.yaml").name


def test_lm_eval_sends_raw_gsm8k_prompts_to_the_server(tmp_path):
    cmd = lm_eval_command(AWQ, "http://127.0.0.1:8000", tmp_path, limit=16)
    args = json.loads(cmd[cmd.index("--model_args") + 1])
    assert cmd[cmd.index("--model") + 1] == "local-completions"
    assert args["base_url"] == "http://127.0.0.1:8000/v1/completions" and args["model"] == AWQ.model
    assert args["tokenized_requests"] is False  # text, tokenized by the server, as in the benchmarks
    assert cmd[cmd.index("--tasks") + 1] == "gsm8k" and cmd[cmd.index("--num_fewshot") + 1] == "5"
    assert args["max_gen_toks"] == 1024  # the default, 256, cuts solutions off before their answer
    assert "--log_samples" in cmd and "--apply_chat_template" not in cmd
    assert cmd[cmd.index("--limit") + 1] == "16"
    assert "--limit" not in lm_eval_command(AWQ, "http://127.0.0.1:8000", tmp_path)


def test_samples_become_one_record(tmp_path):
    _write_samples(tmp_path / "Qwen__Qwen2.5-3B-Instruct-AWQ/samples_gsm8k_2026-12-19T10-00-00.jsonl", "101", "001")
    record = make_record(AWQ, ENV, read_samples(tmp_path), limit=None)

    assert record.correct == "101"  # in doc_id order
    assert record.accuracy_pct == pytest.approx(200 / 3)
    assert record.strict_accuracy_pct == pytest.approx(100 / 3)
    assert record.flexible_accuracy_pct == 0  # lm-eval takes the 9 after the answer
    assert (record.experiment, record.reference) == (AWQ.name, "t4-qwen2.5-3b-fp16-vllm")
    assert record.harness_version == "0.4.13"
    same_prompts = make_record(AWQ, ENV, read_samples(tmp_path), limit=None)
    assert record.prompts_sha == same_prompts.prompts_sha


@pytest.mark.parametrize(
    ("reply", "number"),
    [
        ("so \\[ 8 = 64 \\]\n\nKylar needs to pay \\(\\boxed{64}\\) dollars for the 16 glasses.", 64),
        ("John is 495 miles from home at the end of those 4 hours.\n\n#### 495\n\n", 495),
        ("\\[\n\\boxed{195{,}000}\n\\]", 195000),
        ("\\boxed{\\$1,200.50}", 1200.5),
        ("\\boxed{64 \\text{ dollars}} in 3 days", 64),
        ("\\boxed{9 \\times 2 = 18}", 18),
        ("first \\boxed{3}, then \\boxed{7}", 7),
        ("She makes $18.00 every day.", 18),
        ("#### -5", -5),
        ("It takes 3 bolts, so the total is \\boxed{three}. That is 3.", 3),
        ("I do not know", None),
    ],
)
def test_final_number_is_the_answer_the_reply_gives(reply, number):
    assert final_number(reply) == number


def test_a_missing_question_is_an_error(tmp_path):
    _write_samples(tmp_path / "m/samples_gsm8k_x.jsonl", "11", "11")
    samples = read_samples(tmp_path)
    samples["flexible-extract"] = samples["flexible-extract"][1:]
    with pytest.raises(RuntimeError):
        make_record(AWQ, ENV, samples, limit=None)


def test_mcnemar_exact_p_values():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 5) == 1.0
    assert mcnemar_p(10, 0) == pytest.approx(2 / 1024)  # all 10 differences favour the same run
    assert mcnemar_p(3, 7) == pytest.approx(2 * (1 + 10 + 45 + 120) / 1024)
    assert mcnemar_p(7, 3) == mcnemar_p(3, 7)


def test_gate_pairs_answers_with_the_first_reference_run():
    ref1 = _record("fp16", "1" * 80 + "0" * 20, 0)
    ref2 = _record("fp16", "0" + "1" * 79 + "1" + "0" * 19, 1)  # 2 answers changed between identical runs
    worse = _record("awq", "000" + "1" * 77 + "1" + "0" * 19, 2, reference="fp16")  # 3 lost, 1 gained: 78%
    level = _record("awq", "0" + "1" * 79 + "1" + "0" * 19, 3, reference="fp16")  # 1 lost, 1 gained: 80%
    other_prompts = _record("awq", "1" * 100, 4, reference="fp16", prompts_sha="q")
    smoke = _record("awq", "1" * 100, 5, reference="fp16", limit=100)

    g_worse, g_level = gates([smoke, level, ref2, other_prompts, worse, ref1])  # file order does not matter

    assert (g_worse.only_reference, g_worse.only_candidate, g_worse.noise_flips) == (3, 1, 2)
    assert not g_worse.passed  # 78% is below 99% of 80% (79.2%)
    lo, hi = g_worse.diff_ci95_pp
    assert lo < -2.0 < hi
    assert g_level.passed and g_level.p_value == 1.0


def test_report_says_pass_or_fail_and_what_is_missing(capsys):
    ref = _record("fp16", "1" * 80 + "0" * 20, 0)
    cand = _record("awq", "1" * 80 + "0" * 20, 1, reference="fp16")
    waiting = _record("fp8", "1" * 50 + "0" * 50, 2, reference="bf16")
    assert not print_report([ref, cand, waiting])  # a run without its reference is not a finished check
    out = capsys.readouterr().out
    assert "awq vs fp16: 80.00% vs 80.00%, PASS" in out
    assert "answers changed between two runs of the reference: not measured" in out
    assert "fp8: no full run of its reference" in out
    assert print_report([ref, cand])


def test_a_report_with_nothing_to_compare_fails(tmp_path, monkeypatch, capsys):
    """The first dry run compared nothing, because its short runs are kept apart, and still ended as ok."""
    short = [
        _record("fp16", "1101", 0, limit=4),
        _record("awq", "1111", 1, reference="fp16", limit=4),
    ]
    (tmp_path / "smoke").mkdir()
    (tmp_path / "smoke/accuracy.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in short))

    def report(*args):
        monkeypatch.setattr("sys.argv", ["accuracy", "--report", "--results", str(tmp_path), *args])
        with pytest.raises(SystemExit) as done:
            accuracy.main()
        return done.value.code, capsys.readouterr().out

    code, out = report()
    assert code == 1 and "nothing to compare" in out
    code, out = report("--limit", "4")
    assert code == 0 and "awq vs fp16: 100.00% vs 75.00%, PASS" in out


def test_run_accuracy_serves_one_replica_and_keeps_a_compressed_log(tmp_path, monkeypatch):
    served = []

    class FakeServers:
        urls = ["http://127.0.0.1:8000"]

        def __init__(self, exp, log_dir):
            served.append(exp.dp)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    def fake_lm_eval(cmd, check):
        out = Path(cmd[cmd.index("--output_path") + 1])
        _write_samples(out / "Qwen__Qwen2.5-3B-Instruct-AWQ/samples_gsm8k_2026-12-19T10-00-00.jsonl", "1101", "0100")

    monkeypatch.setattr(accuracy, "ServerGroup", FakeServers)
    monkeypatch.setattr(accuracy.subprocess, "run", fake_lm_eval)
    monkeypatch.setattr(accuracy.env_info, "collect", lambda runtime, model: dict(ENV))

    record = accuracy.run_accuracy(AWQ.model_copy(update={"dp": 2}), tmp_path)

    assert served == [1]
    assert load_records(tmp_path / "accuracy.jsonl") == [record]
    assert record.accuracy_pct == pytest.approx(75.0)
    assert len(list(tmp_path.glob("raw/*/lm_eval/*/samples_gsm8k_*.jsonl.gz"))) == 1
    assert not list(tmp_path.glob("raw/*/lm_eval/*/*.jsonl"))
    assert (next(tmp_path.glob("raw/*")) / "env.json").exists()

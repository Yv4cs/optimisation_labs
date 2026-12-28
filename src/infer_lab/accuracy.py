"""Accuracy gate: GSM8K through the same server as the benchmarks, and each experiment held to a reference.

`--exp` starts the experiment's server, runs lm-evaluation-harness against it and appends one line to
results/accuracy.jsonl. `--report` compares every experiment that names an `accuracy_reference` with that
reference, question by question (docs/methodology.md D-017).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from . import env_info
from .config import Experiment, load_experiment
from .schema import Runtime, append_run
from .server import ServerGroup

TASK = "gsm8k"  # 1,319 grade-school maths questions, scored by exact match on the answer's number
NUM_FEWSHOT = 5  # the task's default
FLEXIBLE = "flexible-extract"  # lm-eval's own scores, kept for comparison: the last number in the reply,
STRICT = "strict-match"  # or only a number after "#### ", the format of the examples
MAX_GEN_TOKS = 1024  # lm-eval's default of 256 cuts longer solutions off before their answer
CONCURRENT = 64  # requests lm-eval keeps in flight, the same in every run: batching can flip a greedy answer
GATE_RATIO = 0.99  # keep at least 99% of the reference's accuracy, as MLPerf Inference requires


class AccuracyRecord(BaseModel):
    """One lm-eval run against a served experiment; one JSON line in results/accuracy.jsonl."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    run_id: str
    timestamp: datetime
    experiment: str
    reference: str | None = None  # the experiment this one is held to
    git_commit: str
    gpu: str
    runtime: Runtime
    runtime_version: str
    model: str
    model_revision: str | None = None
    precision: str
    harness_version: str  # lm_eval package version
    task: str
    num_fewshot: int
    limit: int | None = None  # the first N questions only (a plumbing check); None for the whole test split
    max_gen_toks: int
    accuracy_pct: float  # the number the reply gives as its answer (final_number)
    flexible_accuracy_pct: float | None = None  # lm-eval's flexible-extract
    strict_accuracy_pct: float | None = None  # lm-eval's strict-match
    correct: str  # "1" or "0" per question in doc_id order, for paired comparisons at report time
    prompts_sha: str  # digest of every prompt in order; only runs that sent the same prompts are compared
    notes: str = ""


@dataclass(frozen=True)
class Gate:
    experiment: str
    reference: str
    accuracy_pct: float
    reference_pct: float
    only_reference: int  # questions the reference answered right and this run wrong
    only_candidate: int  # the other way round
    p_value: float  # exact McNemar test on those two counts
    diff_ci95_pp: tuple[float, float]  # this run minus the reference, percentage points
    noise_flips: int | None  # answers that changed between the reference's first two runs

    @property
    def passed(self) -> bool:
        return self.accuracy_pct >= GATE_RATIO * self.reference_pct


def lm_eval_command(exp: Experiment, base_url: str, out_dir: Path, limit: int | None = None) -> list[str]:
    """Raw text prompts with no chat template, as the load generator sends them (D-003); the task sets greedy
    decoding and its stop sequences. lm-eval loads the tokenizer only to add the model's end-of-text string to
    those; prompts go as text and the server tokenizes them."""
    model_args = {
        "model": exp.model,
        "base_url": f"{base_url}/v1/completions",
        "num_concurrent": CONCURRENT,
        "max_retries": 3,
        "tokenizer_backend": "huggingface",
        "tokenized_requests": False,
        "max_gen_toks": MAX_GEN_TOKS,
        "timeout": 600,
    }
    cmd = [
        sys.executable, "-m", "lm_eval", "run",
        "--model", "local-completions",
        "--model_args", json.dumps(model_args),
        "--tasks", TASK,
        "--num_fewshot", str(NUM_FEWSHOT),
        "--batch_size", "1",
        "--log_samples",
        "--output_path", str(out_dir),
    ]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    return cmd


def read_samples(out_dir: Path) -> dict[str, list[dict]]:
    """lm-eval's per-question log (one line per question and filter), split by filter and sorted by doc_id."""
    paths = list(out_dir.rglob(f"samples_{TASK}_*.jsonl"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one lm-eval samples file under {out_dir}, found {len(paths)}")
    by_filter: dict[str, list[dict]] = defaultdict(list)
    with paths[0].open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                sample = json.loads(line)
                by_filter[sample["filter"]].append(sample)
    for samples in by_filter.values():
        samples.sort(key=lambda s: s["doc_id"])
    return dict(by_filter)


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def final_number(reply: str) -> float | None:
    """The number a reply gives as its answer: after the last "####", else in the last \\boxed{}, else the last one.

    Qwen2.5 often answers in \\boxed{} despite the examples, and may still name another number after it ("needs to
    pay \\boxed{64} dollars for the 16 glasses"), which lm-eval's flexible-extract would take as the answer.
    """
    text = re.sub(r"\{,\}|\\[,!]|[,$]", "", reply)  # 195{,}000, 195\,000, 195,000 and \$195 are plain numbers
    for marker in ("####", r"\boxed{"):
        if marker in text:
            answer = text.rsplit(marker, 1)[1].split("\n", 1)[0]
            if marker != "####":
                answer = answer.split("}", 1)[0].rsplit("=", 1)[-1]  # \boxed{9 \times 2 = 18}
            if found := _NUMBER.search(answer):
                return float(found.group())
    numbers = _NUMBER.findall(text)
    return float(numbers[-1]) if numbers else None


def make_record(exp: Experiment, env: dict, samples: dict[str, list[dict]], limit: int | None) -> AccuracyRecord:
    scored = samples[FLEXIBLE]  # every filter's lines carry the full reply
    if not scored or [s["doc_id"] for s in scored] != list(range(len(scored))):
        raise RuntimeError("lm-eval samples must cover questions 0..n-1 exactly once")
    correct = "".join(
        "1" if final_number(s["resps"][0][0]) == final_number(s["target"]) else "0" for s in scored
    )
    return AccuracyRecord(
        run_id=f"{exp.name}-{TASK}-{uuid.uuid4().hex[:6]}",
        timestamp=datetime.now(timezone.utc),
        experiment=exp.name,
        reference=exp.accuracy_reference,
        git_commit=env["git_commit"],
        gpu=env["gpu"],
        runtime=exp.runtime,
        runtime_version=env["runtime_version"],
        model=exp.model,
        model_revision=env.get("model_revision"),
        precision=exp.precision,
        harness_version=env["lm_eval"],
        task=TASK,
        num_fewshot=NUM_FEWSHOT,
        limit=limit,
        max_gen_toks=MAX_GEN_TOKS,
        accuracy_pct=100 * correct.count("1") / len(correct),
        flexible_accuracy_pct=_lm_eval_pct(scored),
        strict_accuracy_pct=_lm_eval_pct(samples.get(STRICT)),
        correct=correct,
        prompts_sha=hashlib.sha256("".join(s["prompt_hash"] for s in scored).encode()).hexdigest()[:16],
    )


def _lm_eval_pct(samples: list[dict] | None) -> float | None:
    return 100 * sum(s["exact_match"] for s in samples) / len(samples) if samples else None


def run_accuracy(exp: Experiment, results_dir: Path, limit: int | None = None) -> AccuracyRecord:
    """Serve `exp` as for a benchmark, run lm-eval against it and append the result to accuracy.jsonl."""
    exp = exp.model_copy(update={"dp": 1})  # replicas only split the questions; one server answers them all
    env = env_info.collect(exp.runtime, exp.model)
    if exp.runtime_version:
        env["runtime_version"] = exp.runtime_version
    env["lm_eval"] = env_info.package_version("lm_eval")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_root = results_dir / "raw" / f"{exp.name}-{TASK}-{stamp}"
    out_dir = raw_root / "lm_eval"

    with ServerGroup(exp, raw_root) as servers:
        subprocess.run(lm_eval_command(exp, servers.urls[0], out_dir, limit), check=True)
    record = make_record(exp, env, read_samples(out_dir), limit)
    (raw_root / "env.json").write_text(json.dumps(env, indent=2))
    for path in out_dir.rglob("samples_*.jsonl"):
        _gzip(path)  # every line repeats its few-shot prompt, so the log shrinks several times
    append_run(record, results_dir / "accuracy.jsonl")
    return record


def mcnemar_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test on the questions only one of two runs got right. If the runs were equally
    accurate, each such question would be equally likely to favour either, so min(only_a, only_b) would follow
    Binomial(only_a + only_b, 1/2)."""
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def diff_ci95_pp(only_reference: int, only_candidate: int, n: int) -> tuple[float, float]:
    """95% interval for candidate minus reference accuracy from paired answers (Wald), in percentage points."""
    d = (only_candidate - only_reference) / n
    se = math.sqrt(max(0.0, only_reference + only_candidate - n * d * d)) / n
    return 100 * (d - 1.96 * se), 100 * (d + 1.96 * se)


def gates(records: list[AccuracyRecord], limit: int | None = None) -> list[Gate]:
    """Every full run that names a reference, against the reference's first full run that sent the same prompts.
    With `limit`, the same for plumbing checks on that many questions."""
    full = sorted((r for r in records if r.limit == limit), key=lambda r: r.timestamp)
    out = []
    for cand in full:
        refs = [r for r in full if r.experiment == cand.reference and r.prompts_sha == cand.prompts_sha]
        if not refs:
            continue
        pairs = list(zip(refs[0].correct, cand.correct, strict=True))
        only_ref = sum(a == "1" and b == "0" for a, b in pairs)
        only_cand = sum(a == "0" and b == "1" for a, b in pairs)
        noise = sum(a != b for a, b in zip(refs[0].correct, refs[1].correct)) if len(refs) > 1 else None
        out.append(
            Gate(
                experiment=cand.experiment,
                reference=refs[0].experiment,
                accuracy_pct=cand.accuracy_pct,
                reference_pct=refs[0].accuracy_pct,
                only_reference=only_ref,
                only_candidate=only_cand,
                p_value=mcnemar_p(only_ref, only_cand),
                diff_ci95_pp=diff_ci95_pp(only_ref, only_cand, len(pairs)),
                noise_flips=noise,
            )
        )
    return out


def print_report(records: list[AccuracyRecord], limit: int | None = None) -> bool:
    """Print the comparisons; False if there was nothing to compare or a run still lacks its reference."""
    full = sorted((r for r in records if r.limit == limit), key=lambda r: r.timestamp)
    print(f"{TASK}, {NUM_FEWSHOT}-shot (docs/methodology.md D-017)")
    for r in full:
        print(f"  {r.experiment:40} {r.accuracy_pct:6.2f}%  {len(r.correct)} questions  {r.run_id}")
    held = gates(records, limit)
    for g in held:
        lo, hi = g.diff_ci95_pp
        print(
            f"{g.experiment} vs {g.reference}: {g.accuracy_pct:.2f}% vs {g.reference_pct:.2f}%, "
            f"{'PASS' if g.passed else 'FAIL'} (needs {GATE_RATIO * g.reference_pct:.2f}%)\n"
            f"  right only in the reference {g.only_reference}, only in this run {g.only_candidate}, "
            f"McNemar p = {g.p_value:.3g}, difference {lo:+.1f} to {hi:+.1f} points (95%)\n"
            f"  answers changed between two runs of the reference: "
            f"{'not measured' if g.noise_flips is None else g.noise_flips}"
        )
    missing = sorted({r.experiment for r in full if r.reference} - {g.experiment for g in held})
    for name in missing:
        print(f"{name}: no full run of its reference with the same prompts yet")
    if not held and not missing:
        print("nothing to compare: no run here names a reference")
    return bool(held) and not missing


def load_records(path: Path) -> list[AccuracyRecord]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [AccuracyRecord.model_validate_json(line) for line in f if line.strip()]


def _gzip(path: Path) -> None:
    with path.open("rb") as src, gzip.open(path.with_name(path.name + ".gz"), "wb") as dst:
        shutil.copyfileobj(src, dst)
    path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--exp", help="path to configs/experiments/*.yaml: serve it and run GSM8K against it")
    action.add_argument("--report", action="store_true", help="hold each experiment to its reference")
    parser.add_argument("--limit", type=int, help="first N questions only, a plumbing check kept in <results>/smoke/")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results_dir = Path(args.results) / "smoke" if args.limit else Path(args.results)
    if args.report:
        sys.exit(0 if print_report(load_records(results_dir / "accuracy.jsonl"), args.limit) else 1)
    record = run_accuracy(load_experiment(args.exp), results_dir, args.limit)
    print(f"{record.run_id}: {record.accuracy_pct:.2f}% of {len(record.correct)} questions", flush=True)


if __name__ == "__main__":
    main()

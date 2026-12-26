"""Capacity plan from measured runs: GPUs, power, energy and cost to serve a given demand within an SLO.

For every measured setup (GPU, engine, model, precision, layout) it picks the highest load level that met the
SLO, divides the demand by that level's throughput, and cites the runs behind the numbers. Nothing is interpolated
or extrapolated to other models, GPUs or request lengths (docs/methodology.md D-018).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .accuracy import AccuracyRecord, gates, load_records
from .config import Slo
from .loadgen import RequestResult
from .metrics import meets_slo
from .schema import RunRecord, Workload, load_runs

J_PER_KWH = 3.6e6
# (part of the GPU name, USD per GPU-hour); the first match counts.
# H100: RunPod Secure Cloud price of the recorded pod (findings F9).
# GPUs with no price here (the T4s were free on Kaggle) get no cost unless --usd-per-hour gives one.
DEFAULT_PRICES = (("H100", 4.39),)
NO_SLO: tuple[Workload, ...] = ("batch", "embeddings")  # no latency target (D-016)


@dataclass(frozen=True)
class Setup:
    """What is deployed. Runs of different experiments on the same setup are alternatives for its load level."""

    gpu: str
    gpu_count: int  # GPUs per deployed unit: 2 for TP=2 or DP=2
    runtime: str
    model: str
    precision: str
    tp: int
    dp: int
    features: tuple[str, ...]

    @property
    def label(self) -> str:
        layout = f" TP={self.tp}" if self.tp > 1 else ""
        layout += f" DP={self.dp}" if self.dp > 1 else ""
        extra = f" [{', '.join(self.features)}]" if self.features else ""
        return f"{self.runtime} {self.model} {self.precision}{layout}{extra}"


@dataclass(frozen=True)
class LevelStats:
    """Means over the accepted repeats of one load level."""

    experiment: str
    level: str  # "c256" or "q1.5"
    open_loop: bool
    rps: float  # Poisson: the offered rate; closed loop: requests completed per second
    tokens_per_request: float  # output tokens; input tokens for embeddings
    input_len: float | None
    attainment_pct: float | None  # None for workloads without an SLO
    slo_requests: int | None  # requests that share rests on, over all repeats
    joules_per_token: float | None
    p95_w: float | None  # 1-s power of one unit, from profiles.jsonl
    run_ids: tuple[str, ...]


@dataclass(frozen=True)
class Option:
    setup: Setup
    point: LevelStats
    units: int
    gpus: int
    load_pct: float  # demand / what the units can take at the measured level
    kw_p95: float | None
    tokens_per_kwh: float | None
    usd_per_hour: float | None
    usd_per_1m_tokens: float | None  # fleet cost / tokens demanded, so idle capacity is paid for
    accuracy: str


@dataclass(frozen=True)
class Rejected:
    setup: Setup
    best: LevelStats  # the level with the highest attainment, still below the target


@dataclass(frozen=True)
class Plan:
    options: list[Option]  # least power first
    rejected: list[Rejected]
    unstable: list[str]  # levels with no accepted repeat
    too_few: list[str]  # levels with too few requests to show the target, for setups that have no option


def workload_of(run: RunRecord) -> Workload:
    """Runs recorded before 2026-12-19 have no workload; their features name the dataset when not ShareGPT (D-016)."""
    if run.workload is not None:
        return run.workload
    if any(f.startswith("shared_prefix=") for f in run.features):
        return "agentic"
    if any(f.startswith("long_context=") for f in run.features):
        return "rag"
    return "chat"


def setup_of(run: RunRecord) -> Setup:
    return Setup(
        run.gpu, run.gpu_count, run.runtime, run.model, run.precision, run.tp, run.dp, tuple(sorted(run.features))
    )


def slo_counts(requests_csv: Path, slo: Slo) -> tuple[int, int]:
    """(requests that met `slo`, all requests sent, failures included), recomputed from the raw per-request file."""
    met = total = 0
    with requests_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            total += 1
            # TTFT and TPOT need only the first chunk, and parsing every list would take most of the run time.
            first = row["chunk_times_s"].strip("[]").split(",", 1)[0]
            result = RequestResult(
                request_id=int(row["request_id"]),
                prompt_tokens=int(row["prompt_tokens"]),
                output_tokens=int(row["output_tokens"]),
                start_s=float(row["start_s"]),
                chunk_times_s=[float(first)] if first else [],
                end_s=float(row["end_s"]),
                error=row["error"] or None,
            )
            met += meets_slo(result, slo)
    if not total:
        raise ValueError(f"{requests_csv} has no requests")
    return met, total


def min_requests(target_pct: float) -> int:
    """Rule of three: if none of 3/p requests misses the SLO, the true miss rate is below p with 95% confidence.
    With fewer, a level can look perfect only because it drew no long prompt."""
    return math.ceil(3 / (1 - target_pct / 100) - 1e-9)


def level_stats(
    runs: Sequence[RunRecord], slo_met: Callable[[RunRecord], tuple[int, int]], p95_w: dict[str, float | None]
) -> LevelStats:
    """`runs` are the accepted repeats of one level of one experiment."""
    first = runs[0]
    workload = workload_of(first)
    embeddings = workload == "embeddings"
    counts = [] if workload in NO_SLO else [slo_met(r) for r in runs]
    return LevelStats(
        experiment=first.experiment,
        level=first.level,
        open_loop=first.request_rate is not None,
        rps=first.request_rate or statistics.fmean(r.req_per_s for r in runs),
        tokens_per_request=statistics.fmean(r.input_len if embeddings else r.output_len for r in runs),
        input_len=_mean(r.input_len for r in runs),
        attainment_pct=statistics.fmean(100 * met / sent for met, sent in counts) if counts else None,
        slo_requests=sum(sent for _, sent in counts) if counts else None,
        joules_per_token=_mean(r.joules_per_input_token if embeddings else r.joules_per_token for r in runs),
        p95_w=_mean(p95_w.get(r.run_id) for r in runs),
        run_ids=tuple(r.run_id for r in runs),
    )


def make_plan(
    runs: Sequence[RunRecord],
    slo_met: Callable[[RunRecord], tuple[int, int]],
    p95_w: dict[str, float | None],
    *,
    rps: float | None = None,
    tokens_per_s: float | None = None,
    workload: Workload = "chat",
    gpu: str = "",
    model: str = "",
    target_pct: float = 99.0,
    max_load: float = 1.0,
    prices: Sequence[tuple[str, float]] = DEFAULT_PRICES,
    accuracy: Sequence[AccuracyRecord] = (),
) -> Plan:
    """Demand is either `rps` or `tokens_per_s` (output tokens; input tokens for embeddings). `gpu` and `model`
    keep the setups whose name contains them, ignoring case."""
    if (rps is None) == (tokens_per_s is None):
        raise ValueError("give the demand as either rps or tokens_per_s")

    by_level: dict[tuple[Setup, str, str], list[RunRecord]] = defaultdict(list)
    for r in runs:
        if workload_of(r) == workload and gpu.lower() in r.gpu.lower() and model.lower() in r.model.lower():
            by_level[(setup_of(r), r.experiment, r.level)].append(r)

    points: dict[Setup, list[LevelStats]] = defaultdict(list)
    unstable: list[str] = []
    too_few: dict[Setup, list[str]] = defaultdict(list)
    for (setup, experiment, level), repeats in by_level.items():
        accepted = [r for r in repeats if "discarded" not in r.notes and r.req_per_s is not None]
        if not accepted:
            unstable.append(f"{experiment} {level}")
            continue
        point = level_stats(accepted, slo_met, p95_w)
        if point.slo_requests is not None and point.slo_requests < min_requests(target_pct):
            too_few[setup].append(f"{experiment} {level} ({point.slo_requests})")
        else:
            points[setup].append(point)

    options, rejected = [], []
    for setup, levels in points.items():
        # Random arrivals are what production sees, so once a setup has them its closed-loop levels are not used.
        levels = [p for p in levels if p.open_loop] or levels
        feasible = [p for p in levels if p.attainment_pct is None or p.attainment_pct >= target_pct]
        if not feasible:
            rejected.append(Rejected(setup, max(levels, key=lambda p: p.attainment_pct)))
            continue
        point = max(feasible, key=lambda p: p.rps)
        demand_rps = rps if rps is not None else tokens_per_s / point.tokens_per_request
        units = max(1, math.ceil(demand_rps / (point.rps * max_load) - 1e-9))  # 1e-9: 3.0000000001 units are 3
        gpus = units * setup.gpu_count
        price = next((usd for name, usd in prices if name.lower() in setup.gpu.lower()), None)
        usd_per_hour = price * gpus if price is not None else None
        tokens_per_hour = demand_rps * point.tokens_per_request * 3600
        options.append(
            Option(
                setup=setup,
                point=point,
                units=units,
                gpus=gpus,
                load_pct=100 * demand_rps / (units * point.rps),
                kw_p95=point.p95_w * units / 1000 if point.p95_w is not None else None,
                tokens_per_kwh=J_PER_KWH / point.joules_per_token if point.joules_per_token else None,
                usd_per_hour=usd_per_hour,
                usd_per_1m_tokens=usd_per_hour / tokens_per_hour * 1e6 if usd_per_hour is not None else None,
                accuracy=accuracy_status({p.experiment for p in points[setup]}, accuracy),
            )
        )
    options.sort(key=lambda o: (o.kw_p95 is None, o.kw_p95, o.gpus))
    planned = {o.setup for o in options}
    return Plan(options, rejected, unstable, [x for s, names in too_few.items() if s not in planned for x in names])


def accuracy_status(experiments: set[str], records: Sequence[AccuracyRecord]) -> str:
    """The accuracy gate (D-017) for a setup measured by these experiments; the latest full run counts."""
    held = [g for g in gates(list(records)) if g.experiment in experiments]
    if held:
        return "pass" if held[-1].passed else "FAIL"
    references = {r.reference for r in records}
    if any(r.limit is None and r.experiment in experiments & references for r in records):
        return "reference"
    return "not measured"


def print_plan(
    plan: Plan, slo: Slo, target_pct: float, workload: Workload, prices: Sequence[tuple[str, float]]
) -> None:
    unit = "input tok" if workload == "embeddings" else "tok"
    if plan.options:
        print(
            f"{'#':>2} {'GPUs':>5} {'load':>5} {'kW p95':>8} {f'{unit}/kWh':>13} {'USD/h':>9} {f'USD/1M {unit}':>14} "
            f"{'level':>6} {'SLO met':>8}  {'accuracy':12}  setup"
        )
    for i, o in enumerate(plan.options, 1):
        met = "-" if o.point.attainment_pct is None else f"{o.point.attainment_pct:.1f}%"
        print(
            f"{i:>2} {o.gpus:>5} {o.load_pct:>4.0f}% {_num(o.kw_p95, 3):>8} {_num(o.tokens_per_kwh, 0):>13} "
            f"{_num(o.usd_per_hour, 2):>9} {_num(o.usd_per_1m_tokens, 3):>14} {o.point.level:>6} {met:>8}  "
            f"{o.accuracy:12}  {o.setup.gpu}, {o.setup.label}"
        )
    if workload not in NO_SLO:
        limits = f"TTFT ≤ {slo.ttft_ms:g} ms and TPOT ≤ {slo.tpot_ms:g} ms for {target_pct:g}% of requests"
        if plan.rejected:
            print(f"\nNo measured level met {limits}:")
        for r in plan.rejected:
            print(f"   best {r.best.attainment_pct:.1f}% at {r.best.level}  {r.setup.gpu}, {r.setup.label}")
    if plan.too_few:
        need = min_requests(target_pct)
        print(f"\nNot measured with enough requests to show {target_pct:g}% (needs {need}): {', '.join(plan.too_few)}")
    if plan.unstable:
        print(f"\nNot used, repeats disagreed (D-004): {', '.join(plan.unstable)}")

    if plan.options:
        print("\nEvidence (results/runs.jsonl):")
    for i, o in enumerate(plan.options, 1):
        p = o.point
        load = "Poisson arrivals" if p.open_loop else "closed loop"
        shape = f"{p.input_len:.0f} tokens in" if p.input_len is not None else "input length not recorded"
        if workload != "embeddings":
            shape += f", {p.tokens_per_request:.0f} out"
        gpus = f"{o.setup.gpu_count} GPU{'s' if o.setup.gpu_count > 1 else ''}"
        print(f"{i:>2} {load}, {shape}, {p.rps:.2f} req/s on {gpus}: {', '.join(p.run_ids)}")

    if plan.options:
        print("\nRead with care (D-018):")
        print("- Power and energy are GPU board only, at the measured level; a fleet at lower load is less efficient.")
        print("- Demand is assumed to have the request lengths listed under Evidence.")
        print(f"- Prices per GPU-hour: {', '.join(f'{name} USD {usd:g}' for name, usd in prices)}; '-' means no price.")
    if any(not o.point.open_loop for o in plan.options) and workload not in NO_SLO:
        print("- Closed-loop levels hold a steady number of requests; the rate a setup takes under random arrivals can")
        print("  differ (findings F11). Allow headroom (--max-load) until it has been measured with Poisson arrivals.")


def _mean(values) -> float | None:
    """None ("not measured") unless every repeat has the value."""
    values = list(values)
    return statistics.fmean(values) if values and None not in values else None


def _num(value: float | None, digits: int) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def _positive(text: str) -> float:
    value = float(text)
    if not (value > 0 and math.isfinite(value)):
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def _percent(text: str) -> float:
    value = _positive(text)
    if value >= 100:
        raise argparse.ArgumentTypeError("must be below 100: no number of requests can show 100%")
    return value


def _fraction(text: str) -> float:
    value = _positive(text)
    if value > 1:
        raise argparse.ArgumentTypeError("must be at most 1")
    return value


def _price(text: str) -> tuple[str, float]:
    name, sep, usd = text.partition("=")
    if not (name and sep):
        raise argparse.ArgumentTypeError("write it as GPU=USD, for example H100=4.39")
    return name, _positive(usd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    demand = parser.add_mutually_exclusive_group(required=True)
    demand.add_argument("--rps", type=_positive, help="demand in requests per second")
    demand.add_argument(
        "--tokens-per-s", type=_positive, help="demand in output tokens per second (input tokens for embeddings)"
    )
    parser.add_argument("--workload", choices=["chat", "rag", "agentic", "batch", "embeddings"], default="chat")
    parser.add_argument("--gpu", default="", help="only GPUs whose name contains this, e.g. H100")
    parser.add_argument("--model", default="", help="only models whose name contains this, e.g. Qwen3-8B")
    parser.add_argument("--slo-ttft-ms", type=_positive, default=Slo().ttft_ms)
    parser.add_argument("--slo-tpot-ms", type=_positive, default=Slo().tpot_ms)
    parser.add_argument("--attainment", type=_percent, default=99.0, help="percent of requests that must meet the SLO")
    parser.add_argument("--max-load", type=_fraction, default=1.0, help="plan each GPU at this share of its level")
    parser.add_argument(
        "--usd-per-hour", type=_price, action="append", default=[], metavar="GPU=USD", help="price per GPU-hour"
    )
    parser.add_argument("--json", action="store_true", help="print the plan as JSON")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    results = Path(args.results)
    slo = Slo(ttft_ms=args.slo_ttft_ms, tpot_ms=args.slo_tpot_ms)
    prices = (*args.usd_per_hour, *DEFAULT_PRICES)
    requests_csv = {p.parent.name: p for p in results.glob("raw/*/*/requests.csv")}
    profiles = results / "profiles.jsonl"
    lines = profiles.read_text().splitlines() if profiles.exists() else []
    p95_w = {p["run_id"]: p["p95_w"] for p in map(json.loads, lines)}

    plan = make_plan(
        load_runs(results / "runs.jsonl"),
        lambda run: slo_counts(requests_csv[run.run_id], slo),
        p95_w,
        rps=args.rps,
        tokens_per_s=args.tokens_per_s,
        workload=args.workload,
        gpu=args.gpu,
        model=args.model,
        target_pct=args.attainment,
        max_load=args.max_load,
        prices=prices,
        accuracy=load_records(results / "accuracy.jsonl"),
    )
    if plan == Plan([], [], [], []):
        sys.exit("no runs match this workload, GPU and model")
    if args.json:
        assumptions = {**vars(args), "usd_per_hour": prices}
        print(json.dumps({"assumptions": assumptions, **asdict(plan)}, indent=2))
        return
    print_plan(plan, slo, args.attainment, args.workload, prices)


if __name__ == "__main__":
    main()

"""Run one experiment: start servers, warm up, then for each level (a concurrency or a Poisson arrival rate) run
N repeats.

Every repeat becomes one line in runs.jsonl plus raw files in results/raw/<experiment>-<stamp>/<run_id>/.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import itertools
import json
import random
import statistics
import time
import uuid
from collections.abc import Iterator
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

from . import env_info
from .config import Experiment, Level, load_experiment
from .datasets import Prompt, load_prompts
from .loadgen import Endpoint, PoissonClients, RequestResult, poisson_arrivals, run_load, run_poisson
from .metrics import cv, summarize
from .power import GpuSampler, energy_joules
from .schema import RunRecord, append_run
from .server import ServerGroup

MAX_ATTEMPTS = 2  # one re-run of a level when repeats disagree (CV > max_cv)
IDLE_S = 10.0  # GPUs sampled with no requests in flight before each level (docs/methodology.md D-014)
LATE_WARN_MS = 50.0  # open loop: warn when a request left this long after it was due (the client fell behind)


def run_experiment(exp: Experiment, results_dir: Path, smoke: bool = False) -> None:
    levels = exp.levels()[:1] if smoke else exp.levels()
    repeats = 1 if smoke else exp.repeats
    attempts = 1 if smoke else MAX_ATTEMPTS
    per_level = [min(exp.num_requests(lv), 8) if smoke else exp.num_requests(lv) for lv in levels]

    # Fresh prompts for every warm-up and repeat, so prefix caching never reuses an earlier repeat.
    # Without prefix caching an old prompt costs as much as a new one, so only a re-run of a level may reuse them:
    # ShareGPT has about 56,700 usable prompts, fewer than a long Poisson sweep would set aside for re-runs.
    fresh_attempts = attempts if exp.prefix_caching or not exp.request_rates else 1
    pool_size = exp.warmup_requests + fresh_attempts * repeats * sum(per_level)
    max_prompt_tokens = (exp.max_model_len or 4096) - exp.dataset.output_len
    pool = itertools.cycle(load_prompts(exp.dataset, exp.model, pool_size, max_prompt_tokens))
    arrivals = random.Random(exp.dataset.seed)  # Poisson send times, seeded like the prompts: a rerun repeats them
    # What the CV gate compares between repeats: tokens generated, or for embeddings tokens read (D-016).
    throughput = "input_tokens_per_s" if exp.workload == "embeddings" else "tokens_per_s"

    env = env_info.collect(exp.runtime, exp.model) | {"client_processes": exp.client_processes}
    if exp.runtime_version:
        env["runtime_version"] = exp.runtime_version
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    raw_root = results_dir / "raw" / f"{exp.name}-{stamp}"

    split = PoissonClients(exp.client_processes) if exp.client_processes > 1 else nullcontext()
    with split as clients, ServerGroup(exp, raw_root) as servers:
        print(f"warm-up: {exp.warmup_requests} requests", flush=True)
        warmup = _take(pool, exp.warmup_requests)
        asyncio.run(
            run_load(servers.urls, exp.model, warmup, exp.warmup_requests, exp.dataset.output_len, _endpoint(exp))
        )
        for level, n in zip(levels, per_level):
            _sample_idle(exp, raw_root / f"idle-{level.label}.csv", 1.0 if smoke else IDLE_S)
            for attempt in range(attempts):
                records = [
                    _measure(exp, env, servers.urls, _take(pool, n), level, k, raw_root, arrivals, clients)
                    for k in range(repeats)
                ]
                tps = [getattr(r, throughput) for r in records if getattr(r, throughput) is not None]
                level_cv = cv(tps) if len(tps) > 1 else 0.0
                accepted = len(tps) == repeats and level_cv <= exp.max_cv
                for r in records:
                    r.notes = f"cv_{throughput}={level_cv:.3f}" + ("" if accepted else "; discarded")
                    append_run(r, results_dir / "runs.jsonl")
                slo_met = [round(r.slo_attainment_pct, 1) for r in records if r.slo_attainment_pct is not None]
                print(
                    f"{level.label} attempt={attempt} {throughput}={[round(x, 1) for x in tps]} "
                    f"slo_met_pct={slo_met} cv={level_cv:.3f} {'ok' if accepted else 'DISCARDED'}",
                    flush=True,
                )
                if accepted:
                    break
            else:
                if not smoke:
                    print(f"{level.label}: repeats still disagree after {attempts} attempts; investigate", flush=True)


def _measure(
    exp: Experiment,
    env: dict,
    urls: list[str],
    prompts: list[Prompt],
    level: Level,
    repeat_idx: int,
    raw_root: Path,
    arrivals: random.Random,
    clients: PoissonClients | None = None,
) -> RunRecord:
    run_id = f"{exp.name}-{level.label}-r{repeat_idx}-{uuid.uuid4().hex[:6]}"
    max_tokens = exp.dataset.output_len
    if level.request_rate is not None:  # draw the send times before the measurement starts
        send_times_s = poisson_arrivals(len(prompts), level.request_rate, arrivals)
    with GpuSampler(range(exp.gpu_count)) as sampler:
        if level.request_rate is None:
            load = run_load(urls, exp.model, prompts, level.concurrency, max_tokens, _endpoint(exp))
            results, wall_s = asyncio.run(load)
        elif clients is None:
            load = run_poisson(urls, exp.model, prompts, send_times_s, max_tokens, _endpoint(exp))
            results, wall_s = asyncio.run(load)
        else:
            results, wall_s = clients.run(urls, exp.model, prompts, send_times_s, max_tokens, _endpoint(exp))
    if clients is not None:  # leave out handing over the schedule and collecting the replies
        end_s = max(r.end_s for r in results)
        sampler.trim(end_s - wall_s, end_s)
    embeddings = exp.workload == "embeddings"
    # A batch job has no latency target, and an embedding has no first token or time per token (D-016).
    slo = None if exp.workload in ("batch", "embeddings") else exp.slo
    s = summarize(results, wall_s, slo)
    energy_j = energy_joules(sampler.samples)
    late_ms = max(((r.start_s - r.scheduled_s) * 1000 for r in results if r.scheduled_s is not None), default=0.0)
    if late_ms > LATE_WARN_MS:
        print(f"{run_id}: a request left {late_ms:.0f} ms after it was due; the client may be the bottleneck", flush=True)

    run_dir = raw_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_requests_csv(results, run_dir / "requests.csv")
    sampler.write_csv(run_dir / "power.csv")
    provenance = {**env, "energy_trapz_j": energy_j, "energy_counter_j": sampler.energy_counter_j}
    (run_dir / "env.json").write_text(json.dumps(provenance, indent=2))

    util = [x.util_pct for x in sampler.samples]
    return RunRecord(
        run_id=run_id,
        timestamp=datetime.now(timezone.utc),
        milestone=exp.milestone,
        experiment=exp.name,
        repeat_idx=repeat_idx,
        git_commit=env["git_commit"],
        gpu=env["gpu"],
        gpu_count=exp.gpu_count,
        interconnect=exp.interconnect,
        driver=env["driver"],
        cuda=env["cuda"],
        runtime=exp.runtime,
        runtime_version=env["runtime_version"],
        model=exp.model,
        model_revision=env.get("model_revision"),
        precision=exp.precision,
        tp=exp.tp,
        dp=exp.dp,
        features=exp.features(),
        concurrency=level.concurrency,
        request_rate=level.request_rate,
        workload=exp.workload,
        input_len=s.mean_prompt_tokens,
        output_len=s.mean_output_tokens,
        ttft_p50_ms=s.ttft_p50_ms,
        ttft_p99_ms=s.ttft_p99_ms,
        itl_p50_ms=s.itl_p50_ms,
        tpot_p50_ms=s.tpot_p50_ms,
        tpot_p99_ms=s.tpot_p99_ms,
        e2e_p50_ms=s.e2e_p50_ms,
        e2e_p99_ms=s.e2e_p99_ms,
        tokens_per_s=s.tokens_per_s,
        input_tokens_per_s=s.input_tokens_per_s,
        req_per_s=s.req_per_s,
        slo_ttft_ms=slo.ttft_ms if slo is not None else None,
        slo_tpot_ms=slo.tpot_ms if slo is not None else None,
        slo_attainment_pct=s.slo_attainment_pct,
        goodput_req_per_s=s.goodput_req_per_s,
        gpu_util_pct=statistics.fmean(util) if util else None,
        vram_gb=sampler.peak_vram_gb(),
        avg_power_w=energy_j / sampler.duration_s if sampler.duration_s > 0 else None,
        joules_per_token=energy_j / s.output_tokens if s.output_tokens else None,
        joules_per_input_token=energy_j / s.input_tokens if embeddings and s.input_tokens else None,
        cost_usd=exp.pod_hourly_usd * wall_s / 3600,
    )


def _endpoint(exp: Experiment) -> Endpoint:
    return "embeddings" if exp.workload == "embeddings" else "completions"


def _sample_idle(exp: Experiment, path: Path, seconds: float) -> None:
    """Record the GPUs with the servers up and no requests in flight; profile.py reads it as idle power."""
    with GpuSampler(range(exp.gpu_count)) as sampler:
        time.sleep(seconds)
    path.parent.mkdir(parents=True, exist_ok=True)
    sampler.write_csv(path)


def _take(pool: Iterator[Prompt], n: int) -> list[Prompt]:
    return [next(pool) for _ in range(n)]


def _write_requests_csv(results: list[RequestResult], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["request_id", "error", "prompt_tokens", "output_tokens", "scheduled_s", "start_s", "end_s", "chunk_times_s"]
        )
        for r in results:
            scheduled = "" if r.scheduled_s is None else r.scheduled_s
            writer.writerow(
                [r.request_id, r.error or "", r.prompt_tokens, r.output_tokens, scheduled, r.start_s, r.end_s,
                 json.dumps(r.chunk_times_s)]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True, help="path to configs/experiments/*.yaml")
    parser.add_argument("--results", default="results")
    parser.add_argument("--smoke", action="store_true", help="plumbing check; logs to <results>/smoke/")
    args = parser.parse_args()
    results_dir = Path(args.results) / "smoke" if args.smoke else Path(args.results)
    run_experiment(load_experiment(args.exp), results_dir, smoke=args.smoke)


if __name__ == "__main__":
    main()

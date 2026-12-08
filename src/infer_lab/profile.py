"""Power profile of each measured run: how much power the GPUs draw, how steady it is, and what limits it.

Reads the raw NVML samples (results/raw/<experiment>-<stamp>/<run_id>/power.csv) of every run in
results/runs.jsonl and writes one line per run to results/profiles.jsonl. Definitions: docs/methodology.md D-014.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .metrics import percentile
from .power import Sample, energy_joules, read_csv
from .schema import RunRecord, level_label, load_runs

BIN_S = 1.0  # an H100 reading is already a 1-s average, a T4 reading is instantaneous; 1-s means align them (D-014)
DRAIN_FRACTION = 0.9  # the drain starts after the last sample at 90% of the run's median power or more
SW_POWER_CAP = 0x4  # NVML clock-event reason bits
THERMAL = 0x20 | 0x40  # SW and HW thermal slowdown


@dataclass(frozen=True)
class PowerProfile:
    run_id: str
    experiment: str
    concurrency: int | None  # closed loop
    request_rate: float | None  # open loop, Poisson arrivals per second
    gpu_count: int
    duration_s: float
    # GPU board power, summed over the run's GPUs
    mean_w: float | None  # energy / duration
    p50_w: float | None  # over full 1-s bins
    p95_w: float | None
    max_1s_w: float | None
    peak_reading_w: float  # highest single tick (a 1-s average on H100, instantaneous on T4)
    idle_w: float | None  # median 1-s bin of the idle window before the level; None for runs recorded before it
    drain_s: float | None  # last sample at 90% of p50 or more, until the last sample
    power_cap_pct: float | None  # share of samples with the SW power cap bit; None if reasons were not recorded
    thermal_pct: float | None
    sm_clock_p50_mhz: float | None
    temp_max_c: float | None
    energy_j: float  # trapezoid over power.csv
    trapz_vs_counter_pct: float | None  # energy_j relative to NVML's own energy counter


def tick_power(samples: Sequence[Sample]) -> list[tuple[float, float]]:
    """(time, watts summed over GPUs) per sampling tick, in time order.

    The sampler reads every GPU with the same timestamp, so one timestamp is one tick.
    """
    by_t: dict[float, float] = defaultdict(float)
    for s in samples:
        by_t[s.t_s] += s.power_w
    return sorted(by_t.items())


def bin_means(ticks: Sequence[tuple[float, float]], width_s: float = BIN_S) -> list[float]:
    """Mean power of each full `width_s` bin from the first tick. The partial last bin is dropped."""
    if not ticks:
        return []
    t0 = ticks[0][0]
    groups: list[list[float]] = [[] for _ in range(int((ticks[-1][0] - t0) // width_s))]
    for t, w in ticks:
        k = int((t - t0) // width_s)
        if k < len(groups):
            groups[k].append(w)
    return [statistics.fmean(g) for g in groups if g]


def drain_time_s(ticks: Sequence[tuple[float, float]], level_w: float) -> float | None:
    """Seconds from the last tick at DRAIN_FRACTION × level_w or more until the final tick."""
    above = [t for t, w in ticks if w >= DRAIN_FRACTION * level_w]
    return ticks[-1][0] - above[-1] if above else None


def reason_share_pct(samples: Sequence[Sample], mask: int) -> float | None:
    """Percent of samples with any `mask` bit set; None when the reasons were not recorded."""
    reasons = [s.clock_event_reasons for s in samples]
    if not reasons or any(r is None for r in reasons):
        return None
    return 100 * sum(1 for r in reasons if r & mask) / len(reasons)


def profile_run(run: RunRecord, run_dir: Path) -> PowerProfile:
    samples = read_csv(run_dir / "power.csv")
    ticks = tick_power(samples)
    bins = bin_means(ticks)
    p50 = percentile(bins, 50) if bins else None
    duration_s = ticks[-1][0] - ticks[0][0]
    energy_j = energy_joules(samples)
    counter_j = json.loads((run_dir / "env.json").read_text()).get("energy_counter_j")
    idle_csv = run_dir.parent / f"idle-{run.level}.csv"
    idle_bins = bin_means(tick_power(read_csv(idle_csv))) if idle_csv.exists() else []
    clocks = [s.sm_clock_mhz for s in samples if s.sm_clock_mhz is not None]
    temps = [s.temp_c for s in samples if s.temp_c is not None]
    return PowerProfile(
        run_id=run.run_id,
        experiment=run.experiment,
        concurrency=run.concurrency,
        request_rate=run.request_rate,
        gpu_count=run.gpu_count,
        duration_s=duration_s,
        mean_w=energy_j / duration_s if duration_s > 0 else None,
        p50_w=p50,
        p95_w=percentile(bins, 95) if bins else None,
        max_1s_w=max(bins, default=None),
        peak_reading_w=max(w for _, w in ticks),
        idle_w=percentile(idle_bins, 50) if idle_bins else None,
        drain_s=drain_time_s(ticks, p50) if p50 else None,
        power_cap_pct=reason_share_pct(samples, SW_POWER_CAP),
        thermal_pct=reason_share_pct(samples, THERMAL),
        sm_clock_p50_mhz=statistics.median(clocks) if clocks else None,
        temp_max_c=max(temps, default=None),
        energy_j=energy_j,
        trapz_vs_counter_pct=(energy_j - counter_j) / counter_j * 100 if counter_j else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results = Path(args.results)

    run_dirs = {p.parent.name: p.parent for p in results.glob("raw/*/*/power.csv")}
    runs = load_runs(results / "runs.jsonl")
    profiles = [profile_run(r, run_dirs[r.run_id]) for r in runs if r.run_id in run_dirs]
    out = results / "profiles.jsonl"
    out.write_text("".join(json.dumps(asdict(p)) + "\n" for p in profiles))
    print(f"{len(profiles)} of {len(runs)} runs profiled -> {out}")

    diffs = [p.trapz_vs_counter_pct for p in profiles if p.trapz_vs_counter_pct is not None]
    if diffs:
        print(
            f"trapezoid vs NVML energy counter: median {statistics.median(diffs):+.2f}%, "
            f"range {min(diffs):+.2f}% to {max(diffs):+.2f}% over {len(diffs)} runs"
        )

    # Medians over the accepted repeats of each level; discarded repeats stay in the file, not the table.
    accepted = {r.run_id for r in runs if "discarded" not in r.notes}
    groups: dict[tuple[str, int | None, float | None], list[PowerProfile]] = defaultdict(list)
    for p in profiles:
        if p.run_id in accepted:
            groups[(p.experiment, p.concurrency, p.request_rate)].append(p)
    cols = ["p50_w", "p95_w", "peak_reading_w", "drain_s", "power_cap_pct", "sm_clock_p50_mhz"]
    print(f"{'experiment':42} {'level':>6} " + " ".join(f"{c:>16}" for c in cols))
    for (exp, c, q), ps in sorted(groups.items(), key=lambda g: (g[0][0], g[0][1] or 0, g[0][2] or 0)):
        cells = []
        for col in cols:
            vals = [getattr(p, col) for p in ps if getattr(p, col) is not None]
            cells.append(f"{statistics.median(vals):16.1f}" if vals else f"{'-':>16}")
        print(f"{exp:42} {level_label(c, q):>6} " + " ".join(cells))


if __name__ == "__main__":
    main()

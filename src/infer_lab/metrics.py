"""Turn per-request timings into the latency and throughput numbers we report."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from .config import Slo
from .loadgen import RequestResult


@dataclass(frozen=True)
class Summary:
    num_ok: int
    num_failed: int
    output_tokens: int  # summed over successful requests
    mean_prompt_tokens: float | None
    mean_output_tokens: float | None
    ttft_p50_ms: float | None
    ttft_p99_ms: float | None
    itl_p50_ms: float | None
    tokens_per_s: float | None
    req_per_s: float | None
    tpot_p50_ms: float | None = None
    tpot_p99_ms: float | None = None
    slo_attainment_pct: float | None = None  # share of all requests sent, failures included, that met the SLO
    goodput_req_per_s: float | None = None  # requests that met the SLO / wall time
    input_tokens: int = 0  # prompt tokens, summed over successful requests
    input_tokens_per_s: float | None = None
    e2e_p50_ms: float | None = None  # from sending a request to the end of its reply
    e2e_p99_ms: float | None = None


def ttft_ms(r: RequestResult) -> float:
    """Time from sending the request to its first streamed chunk, in ms."""
    return (r.chunk_times_s[0] - r.start_s) * 1000


def itl_ms(r: RequestResult) -> list[float]:
    """Gaps between consecutive chunks in ms (n chunks -> n-1 gaps).

    If a runtime packs several tokens into one chunk this is per-chunk, not per-token (docs/methodology.md D-008).
    """
    t = r.chunk_times_s
    return [(b - a) * 1000 for a, b in zip(t, t[1:])]


def tpot_ms(r: RequestResult) -> float | None:
    """Time per output token after the first, in ms: (end - first chunk) / (output tokens - 1).

    Unlike ITL it does not depend on how the client's reads grouped the chunks (docs/methodology.md D-013).
    None below 2 tokens.
    """
    if r.output_tokens < 2:
        return None
    return (r.end_s - r.chunk_times_s[0]) * 1000 / (r.output_tokens - 1)


def meets_slo(r: RequestResult, slo: Slo) -> bool:
    """Succeeded, with the first token within slo.ttft_ms and the rest at slo.tpot_ms per token or faster."""
    if not r.ok:
        return False
    tpot = tpot_ms(r)
    return ttft_ms(r) <= slo.ttft_ms and (tpot is None or tpot <= slo.tpot_ms)


def percentile(values: Sequence[float], p: float) -> float:
    """p in [0, 100], linear interpolation between closest ranks (numpy's default)."""
    xs = sorted(values)
    rank = (len(xs) - 1) * p / 100  # fractional index into the sorted list
    lo = math.floor(rank)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)


def cv(values: Sequence[float]) -> float:
    """Coefficient of variation = sample std (ddof=1) / mean.

    The runner re-runs a level when the repeats' tokens/s CV exceeds 5%.
    """
    return statistics.stdev(values) / statistics.fmean(values)


def summarize(results: Sequence[RequestResult], wall_time_s: float, slo: Slo | None = None) -> Summary:
    """Aggregate one load run.

    - latency stats use successful requests only; ITL p50 pools the gaps of all of them
    - tokens_per_s = successful output tokens / wall_time_s; req_per_s = successful requests / wall_time_s
    - with an SLO: attainment = requests that met it / all requests sent; goodput = requests that met it / wall_time_s
    - embeddings replies arrive whole and generate nothing: TTFT, ITL, TPOT and tokens_per_s stay None
    - with zero successful requests, every metric is None ("not measured")
    """
    ok = [r for r in results if r.ok]
    num_failed = len(results) - len(ok)
    if not ok:
        return Summary(0, num_failed, 0, None, None, None, None, None, None, None)

    output_tokens = sum(r.output_tokens for r in ok)
    input_tokens = sum(r.prompt_tokens for r in ok)
    streamed = [r for r in ok if r.chunk_times_s]
    ttfts = [ttft_ms(r) for r in streamed]
    gaps = [g for r in streamed for g in itl_ms(r)]
    tpots = [t for t in map(tpot_ms, streamed) if t is not None]
    e2e = [(r.end_s - r.start_s) * 1000 for r in ok]
    good = sum(meets_slo(r, slo) for r in ok) if slo is not None else None
    return Summary(
        num_ok=len(ok),
        num_failed=num_failed,
        output_tokens=output_tokens,
        mean_prompt_tokens=statistics.fmean(r.prompt_tokens for r in ok),
        mean_output_tokens=output_tokens / len(ok) if output_tokens else None,
        ttft_p50_ms=percentile(ttfts, 50) if ttfts else None,
        ttft_p99_ms=percentile(ttfts, 99) if ttfts else None,
        itl_p50_ms=percentile(gaps, 50) if gaps else None,
        tokens_per_s=output_tokens / wall_time_s if output_tokens else None,
        req_per_s=len(ok) / wall_time_s,
        tpot_p50_ms=percentile(tpots, 50) if tpots else None,
        tpot_p99_ms=percentile(tpots, 99) if tpots else None,
        slo_attainment_pct=100 * good / len(results) if good is not None else None,
        goodput_req_per_s=good / wall_time_s if good is not None else None,
        input_tokens=input_tokens,
        input_tokens_per_s=input_tokens / wall_time_s,
        e2e_p50_ms=percentile(e2e, 50),
        e2e_p99_ms=percentile(e2e, 99),
    )

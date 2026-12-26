"""SVG charts for docs/findings.md F10 and F11, each in a light and a dark version, with no plotting dependency.

`python -m infer_lab.figures` reads results/ and writes docs/img/f10-*.svg and f11-*.svg. The series colours are the first
three slots of a categorical palette checked for colour-blind separation on both surfaces.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from xml.sax.saxutils import escape

from .power import read_csv
from .profile import tick_power
from .schema import RunRecord, load_runs

THEMES = {
    "light": {
        "surface": "#fcfcfb", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9", "axis": "#c3c2b7",
        "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a", "axis": "#383835",
        "blue": "#3987e5", "orange": "#d95926", "aqua": "#199e70",
    },
}
FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
H100_LIMIT_W = 700  # H100 SXM board limit from the spec sheet; these runs did not record the enforced limit


class Frame:
    """Maps data values to pixels inside the plot box (left, top, right, bottom)."""

    def __init__(self, box: tuple[int, int, int, int], xmax: float, ymax: float):
        self.left, self.top, self.right, self.bottom = box
        self.xmax, self.ymax = xmax, ymax

    def x(self, v: float) -> float:
        return self.left + v / self.xmax * (self.right - self.left)

    def y(self, v: float) -> float:
        return self.bottom - v / self.ymax * (self.bottom - self.top)


def _svg(width: int, height: int, title: str, desc: str, t: dict, body: list[str]) -> str:
    style = (
        f"text {{ font-family: {FONT}; font-size: 12px; fill: {t['ink2']}; }} "
        f".tick {{ fill: {t['muted']}; font-variant-numeric: tabular-nums; }} .key {{ font-size: 13px; }}"
    )
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(desc)}</desc>',
            f"<style>{style}</style>",
            f'<rect width="{width}" height="{height}" rx="8" fill="{t["surface"]}"/>',
            *body,
            "</svg>",
            "",
        ]
    )


def _text(x: float, y: float, s: str, cls: str = "", anchor: str = "start") -> str:
    c = f' class="{cls}"' if cls else ""
    return f'<text{c} x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}">{escape(s)}</text>'


def _hline(f: Frame, y: float, color: str) -> str:
    py = round(f.y(y)) + 0.5  # half-pixel offset keeps a 1px line crisp
    return f'<line x1="{f.left}" x2="{f.right}" y1="{py}" y2="{py}" stroke="{color}" stroke-width="1"/>'


def _y_grid(f: Frame, t: dict, ticks: Sequence[float], fmt: Callable[[float], str]) -> list[str]:
    out = []
    for v in ticks:
        out.append(_hline(f, v, t["axis"] if v == 0 else t["grid"]))
        out.append(_text(f.left - 8, f.y(v) + 4, fmt(v), "tick", "end"))
    return out


def _x_ticks(f: Frame, ticks: Sequence[float], fmt: Callable[[float], str]) -> list[str]:
    return [_text(f.x(v), f.bottom + 18, fmt(v), "tick", "middle") for v in ticks]


def _polyline(points: Sequence[tuple[float, float]], color: str) -> str:
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return (
        f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linejoin="round" stroke-linecap="round"/>'
    )


def _dot(x: float, y: float, color: str, surface: str) -> str:
    # 2px ring in the surface colour keeps overlapping markers apart
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="{surface}" stroke-width="2"/>'


def _legend(x: float, y: float, entries: Sequence[tuple[str, str]], t: dict, dots: bool) -> list[str]:
    out = []
    for label, color in entries:
        out.append(_polyline([(x, y), (x + 18, y)], color))
        if dots:
            out.append(_dot(x + 9, y, color, t["surface"]))
        out.append(_text(x + 26, y + 4.5, label, "key"))
        x += 26 + 7.2 * len(label) + 24  # ~7.2 px per character at 13 px
    return out


def power_over_time(series: Sequence[tuple[str, str, str, Sequence[float]]], t: dict) -> str:
    """series: (legend label, end label, colour key, 1-s mean power in watts) per line."""
    width, height = 720, 380
    f = Frame((64, 72, 548, 326), xmax=32, ymax=750)
    body = _legend(64, 24, [(label, t[key]) for label, _, key, _ in series], t, dots=False)
    body.append(_text(f.left - 8, f.top - 16, "GPU power (W), 1-s means"))
    body += _y_grid(f, t, [0, 200, 400, 600], lambda v: f"{v:.0f}")
    body += _x_ticks(f, [0, 5, 10, 15, 20, 25, 30], lambda v: f"{v:.0f}")
    body.append(_text((f.left + f.right) / 2, height - 12, "Seconds into the run (1,024 requests, 256 at a time)",
                      anchor="middle"))
    body.append(_hline(f, H100_LIMIT_W, t["ink2"]))
    body.append(_text(f.right + 8, f.y(H100_LIMIT_W) + 4, f"{H100_LIMIT_W} W limit"))
    for _, end_label, key, bins in series:
        points = [(f.x(k + 0.5), f.y(w)) for k, w in enumerate(bins)]  # each 1-s mean at its bin centre
        body.append(_polyline(points, t[key]))
        body.append(_text(points[-1][0] + 8, points[-1][1] + 16, end_label))
    desc = "; ".join(f"{label}: {len(bins)} s, median {statistics.median(bins):.0f} W" for label, _, _, bins in series)
    return _svg(width, height, "H100 power over time at 256 concurrent requests", desc, t, body)


def power_vs_throughput(
    series: Sequence[tuple[str, str, Sequence[tuple[float, float, int]]]], note: Sequence[str], t: dict
) -> str:
    """series: (legend label, colour key, (power W, tokens/s, concurrency) per level); the first one gets
    concurrency labels. `note` is printed in the empty area left of the curves."""
    width, height = 720, 400
    f = Frame((72, 72, 600, 340), xmax=750, ymax=17_500)
    body = _legend(72, 24, [(label, t[key]) for label, key, _ in series], t, dots=True)
    body.append(_text(f.left - 8, f.top - 16, "Throughput (tok/s)"))
    body += _y_grid(f, t, [0, 5_000, 10_000, 15_000], lambda v: f"{v / 1000:.0f}K" if v else "0")
    body += _x_ticks(f, [0, 200, 400, 600], lambda v: f"{v:.0f}")
    body.append(_text((f.left + f.right) / 2, height - 12, "GPU power (W), median of 1-s means", anchor="middle"))
    lx = round(f.x(H100_LIMIT_W)) + 0.5
    body.append(f'<line x1="{lx}" x2="{lx}" y1="{f.top}" y2="{f.bottom}" stroke="{t["ink2"]}" stroke-width="1"/>')
    body.append(_text(lx + 8, f.top + 12, f"{H100_LIMIT_W} W limit"))
    for _, key, levels in series:
        body.append(_polyline([(f.x(w), f.y(tps)) for w, tps, _ in levels], t[key]))
        body += [_dot(f.x(w), f.y(tps), t[key], t["surface"]) for w, tps, _ in levels]
    (_, _, labelled), *_ = series
    for w, tps, c in labelled:
        dy = -8 if c == 1 else 4  # the 1-request point sits on the x axis, so its label goes above it
        body.append(_text(f.x(w) - 10, f.y(tps) + dy, "1 request" if c == 1 else str(c), anchor="end"))
    body += [_text(f.left + 16, f.y(8_000) + 18 * i, line) for i, line in enumerate(note)]
    desc = "; ".join(
        f"{label}: " + ", ".join(f"c={c} {w:.0f} W {tps:.0f} tok/s" for w, tps, c in levels) for label, _, levels in series
    )
    return _svg(width, height, "H100 throughput against power, 1 to 256 concurrent requests", desc, t, body)


def goodput_vs_rate(levels: Sequence[tuple[float, float, float]], t: dict) -> str:
    """levels: (requests/s offered, completed, met the SLO), in order of the rate offered."""
    width, height = 720, 380
    f = Frame((64, 72, 580, 316), xmax=3.2, ymax=2.6)
    lines = [("Completed", "blue", 1), ("Met the SLO", "orange", 2)]
    body = _legend(64, 24, [(label, t[key]) for label, key, _ in lines], t, dots=True)
    body.append(_text(f.left - 8, f.top - 16, "Requests per second"))
    body += _y_grid(f, t, [0, 0.5, 1, 1.5, 2, 2.5], lambda v: f"{v:g}")
    body += _x_ticks(f, [q for q, _, _ in levels], lambda v: f"{v:g}")
    body.append(_text((f.left + f.right) / 2, height - 12, "Requests per second offered, random arrivals",
                      anchor="middle"))
    for label, key, col in lines:
        points = [(f.x(lvl[0]), f.y(lvl[col])) for lvl in levels]
        body.append(_polyline(points, t[key]))
        body += [_dot(x, y, t[key], t["surface"]) for x, y in points]
        body.append(_text(points[-1][0] + 12, points[-1][1] + 4, label))
    q, _, good = max(levels, key=lambda lvl: lvl[2])
    body.append(_text(f.x(q), f.y(good) + 46, f"peak {good:.2f}/s", anchor="middle"))
    desc = "; ".join(f"{q:g} offered: {done:.2f} completed, {good:.2f} met the SLO" for q, done, good in levels)
    return _svg(width, height, "Requests completed and requests within the SLO on one T4", desc, t, body)


def _accepted(runs: Sequence[RunRecord]) -> list[RunRecord]:
    return [r for r in runs if "discarded" not in r.notes]


def _first_repeat_bins(results: Path, runs: Sequence[RunRecord], experiment: str, concurrency: int) -> list[float]:
    [run] = [r for r in _accepted(runs) if (r.experiment, r.concurrency, r.repeat_idx) == (experiment, concurrency, 0)]
    [power_csv] = results.glob(f"raw/*/{run.run_id}/power.csv")
    ticks = tick_power(read_csv(power_csv))
    t0 = ticks[0][0]
    bins: dict[int, list[float]] = defaultdict(list)
    for ts, w in ticks:
        bins[int(ts - t0)].append(w)
    return [statistics.fmean(bins[k]) for k in range(int(ticks[-1][0] - t0))]  # full seconds only


def _levels(runs: Sequence[RunRecord], profiles: dict[str, dict], experiment: str) -> list[tuple[float, float, int]]:
    by_c: dict[int, list[RunRecord]] = defaultdict(list)
    for r in _accepted(runs):
        if r.experiment == experiment:
            by_c[r.concurrency].append(r)
    return [
        (
            statistics.fmean(profiles[r.run_id]["p50_w"] for r in rs),  # means over repeats, as in findings.md
            statistics.fmean(r.tokens_per_s for r in rs),
            c,
        )
        for c, rs in sorted(by_c.items())
    ]


def _rates(runs: Sequence[RunRecord], experiment: str) -> list[tuple[float, float, float]]:
    by_rate: dict[float, list[RunRecord]] = defaultdict(list)
    for r in _accepted(runs):
        if r.experiment == experiment:
            by_rate[r.request_rate].append(r)
    return [
        (q, statistics.fmean(r.req_per_s for r in rs), statistics.fmean(r.goodput_req_per_s for r in rs))
        for q, rs in sorted(by_rate.items())
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="docs/img")
    args = parser.parse_args()
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = load_runs(results / "runs.jsonl")
    profiles = {p["run_id"]: p for p in map(json.loads, (results / "profiles.jsonl").read_text().splitlines())}
    over_time = [
        ("vLLM 0.33.0", "vLLM", "blue", _first_repeat_bins(results, runs, "h100-qwen3-8b-vllm-fp8", 256)),
        ("TensorRT-LLM 1.2.1, default CUDA graphs", "TensorRT-LLM", "orange",
         _first_repeat_bins(results, runs, "h100-qwen3-8b-trtllm-fp8", 256)),
    ]
    fp8, bf16 = _levels(runs, profiles, "h100-qwen3-8b-vllm-fp8"), _levels(runs, profiles, "h100-qwen3-8b-vllm-bf16")
    vs_throughput = [("vLLM FP8", "blue", fp8), ("vLLM BF16", "aqua", bf16)]
    (w64, tps64, _), (w256, tps256, _) = [lvl for lvl in bf16 if lvl[2] in (64, 256)]
    note = [
        "BF16, 256 → 64 requests:",
        f"power −{(1 - w64 / w256) * 100:.0f}%, throughput −{(1 - tps64 / tps256) * 100:.0f}%",
    ]
    rates = _rates(runs, "t4-qwen2.5-3b-fp16-vllm-poisson")
    for name, theme in THEMES.items():
        (out / f"f10-power-over-time-{name}.svg").write_text(power_over_time(over_time, theme))
        (out / f"f10-power-vs-throughput-{name}.svg").write_text(power_vs_throughput(vs_throughput, note, theme))
        (out / f"f11-goodput-{name}.svg").write_text(goodput_vs_rate(rates, theme))
    print(f"wrote 6 charts to {out}")


if __name__ == "__main__":
    main()

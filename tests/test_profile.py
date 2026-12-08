import json

import pytest

from infer_lab.power import GpuSampler, Sample
from infer_lab.profile import bin_means, drain_time_s, profile_run, reason_share_pct, tick_power
from infer_lab.schema import RunRecord


def _s(t, watts, gpu=0, reasons=0):
    return Sample(t_s=t, gpu=gpu, power_w=watts, util_pct=0.0, mem_used_gb=0.0, clock_event_reasons=reasons)


def _write(path, samples):
    sampler = GpuSampler([0])  # only write_csv is used, so NVML is never touched
    sampler.samples = samples
    path.parent.mkdir(parents=True, exist_ok=True)
    sampler.write_csv(path)


def test_ticks_sum_the_gpus_read_at_the_same_time():
    assert tick_power([_s(0, 60, gpu=0), _s(0, 40, gpu=1), _s(1, 50, gpu=0)]) == [(0, 100), (1, 50)]


def test_bins_are_full_seconds_and_the_partial_last_one_is_dropped():
    ticks = [(t / 10, 100 if t < 10 else 300) for t in range(25)]  # 0.0 to 2.4 s
    assert bin_means(ticks) == [100, 300]


def test_drain_is_the_time_after_the_last_sample_near_the_median():
    ticks = [(t / 10, 500 if t < 40 else 100) for t in range(50)]  # 3.9 s at 500 W, then 100 W until 4.9 s
    assert drain_time_s(ticks, 500) == pytest.approx(1.0)
    assert drain_time_s(ticks, 1000) is None  # never reaches 90% of 1000 W


def test_power_cap_share_reads_one_bit():
    samples = [_s(0, 1, reasons=0x4), _s(1, 1, reasons=0x4 | 0x1), _s(2, 1, reasons=0x0), _s(3, 1, reasons=0x20)]
    assert reason_share_pct(samples, 0x4) == 50
    assert reason_share_pct(samples, 0x20 | 0x40) == 25


def test_reasons_not_recorded_are_none_not_zero():
    old = Sample(t_s=0, gpu=0, power_w=70, util_pct=100, mem_used_gb=15)  # the first T4 files had no reasons column
    assert reason_share_pct([old], 0x4) is None


def test_profile_run(tmp_path):
    run_dir = tmp_path / "exp-stamp" / "run-1"
    # 300 W until 3.9 s, then 100 W until 4.9 s; every other sample power-capped
    samples = [_s(round(i * 0.1, 1), 300 if i < 40 else 100, reasons=0x4 if i % 2 == 0 else 0) for i in range(50)]
    _write(run_dir / "power.csv", samples)
    (run_dir / "env.json").write_text(json.dumps({"energy_counter_j": 1300.0}))
    _write(run_dir.parent / "idle-c4.csv", [_s(round(i * 0.1, 1), 70) for i in range(30)])
    run = RunRecord.model_construct(run_id="run-1", experiment="exp", concurrency=4, gpu_count=1)

    p = profile_run(run, run_dir)

    assert p.duration_s == pytest.approx(4.9)
    assert p.energy_j == pytest.approx(300 * 3.9 + 200 * 0.1 + 100 * 0.9)  # 1280 J
    assert p.mean_w == pytest.approx(1280 / 4.9)
    assert (p.p50_w, p.p95_w, p.max_1s_w, p.peak_reading_w) == (300, 300, 300, 300)  # the 100 W tail is a partial bin
    assert p.drain_s == pytest.approx(1.0)
    assert p.power_cap_pct == 50
    assert p.idle_w == 70
    assert p.trapz_vs_counter_pct == pytest.approx((1280 - 1300) / 1300 * 100)
    assert p.sm_clock_p50_mhz is None  # not recorded in these samples


def test_poisson_run_reads_the_idle_window_of_its_rate(tmp_path):
    run_dir = tmp_path / "exp-stamp" / "run-q"
    _write(run_dir / "power.csv", [_s(round(i * 0.1, 1), 300) for i in range(30)])
    (run_dir / "env.json").write_text("{}")
    _write(run_dir.parent / "idle-q1.5.csv", [_s(round(i * 0.1, 1), 70) for i in range(30)])
    run = RunRecord.model_construct(run_id="run-q", experiment="exp", request_rate=1.5, gpu_count=1)

    p = profile_run(run, run_dir)

    assert (p.concurrency, p.request_rate, p.idle_w) == (None, 1.5, 70)

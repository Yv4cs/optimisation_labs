import pytest

from infer_lab.power import GpuSampler, Sample, energy_joules, read_csv


def _s(t, gpu, watts):
    return Sample(t_s=t, gpu=gpu, power_w=watts, util_pct=0.0, mem_used_gb=0.0)


def test_constant_power():
    assert energy_joules([_s(0, 0, 100), _s(1, 0, 100), _s(2, 0, 100)]) == pytest.approx(200.0)


def test_linear_ramp_uses_trapezoids():
    assert energy_joules([_s(0, 0, 0), _s(1, 0, 100)]) == pytest.approx(50.0)


def test_gpus_are_integrated_separately_then_summed():
    samples = [_s(t, gpu, 100) for t in (0, 1, 2) for gpu in (0, 1)]
    assert energy_joules(samples) == pytest.approx(400.0)


def test_unsorted_samples():
    assert energy_joules([_s(2, 0, 100), _s(0, 0, 100), _s(1, 0, 100)]) == pytest.approx(200.0)


def test_too_few_samples_is_zero():
    assert energy_joules([]) == 0
    assert energy_joules([_s(0, 0, 100)]) == 0


def test_csv_round_trip(tmp_path):
    sampler = GpuSampler([0])  # only write_csv is used, so NVML is never touched
    sampler.samples = [
        Sample(t_s=1.5, gpu=0, power_w=300.25, util_pct=99.0, mem_used_gb=70.5, sm_clock_mhz=1980.0, temp_c=60.0,
               clock_event_reasons=0x4, energy_mj=12345.0)
    ]
    sampler.write_csv(tmp_path / "power.csv")
    assert read_csv(tmp_path / "power.csv") == sampler.samples


def test_old_csv_without_clock_columns(tmp_path):
    (tmp_path / "power.csv").write_text("t_s,gpu,power_w,util_pct,mem_used_gb\n0.5,1,70.0,100.0,15.0\n")
    [s] = read_csv(tmp_path / "power.csv")
    assert (s.gpu, s.power_w) == (1, 70.0)
    assert s.clock_event_reasons is None and s.sm_clock_mhz is None  # "not measured", not 0


def test_trim_keeps_the_load_and_recounts_its_energy():
    sampler = GpuSampler([0])
    sampler.samples = [Sample(t, 0, 100.0, 0.0, 0.0, energy_mj=t * 100_000) for t in (0.0, 1.0, 2.0, 3.0, 4.0)]
    sampler.trim(0.5, 3.5)
    assert [s.t_s for s in sampler.samples] == [1.0, 2.0, 3.0]
    assert sampler.energy_counter_j == pytest.approx(200.0) == energy_joules(sampler.samples)

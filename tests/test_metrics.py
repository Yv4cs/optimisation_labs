import pytest

from infer_lab.config import Slo
from infer_lab.loadgen import RequestResult
from infer_lab.metrics import cv, itl_ms, meets_slo, percentile, summarize, tpot_ms, ttft_ms


def _req(i, start, chunks, out_tokens, prompt_tokens=10, error=None):
    return RequestResult(
        request_id=i,
        prompt_tokens=prompt_tokens,
        output_tokens=out_tokens,
        start_s=start,
        chunk_times_s=chunks,
        end_s=chunks[-1] if chunks else start,
        error=error,
    )


def test_ttft_is_time_to_first_chunk():
    assert ttft_ms(_req(0, 1.0, [1.1, 1.15, 1.2], 3)) == pytest.approx(100.0)


def test_itl_is_gap_between_chunks():
    assert itl_ms(_req(0, 0.0, [0.1, 0.15, 0.25], 3)) == pytest.approx([50.0, 100.0])


def test_itl_single_chunk_has_no_gaps():
    assert itl_ms(_req(0, 0.0, [0.1], 1)) == []


def test_tpot_is_time_per_token_after_the_first():
    assert tpot_ms(_req(0, 0.0, [0.1, 0.2, 0.3], 3)) == pytest.approx(100.0)  # 2 more tokens in 200 ms
    assert tpot_ms(_req(0, 0.0, [0.1], 1)) is None


def test_slo_needs_both_limits_and_failures_count_against_attainment():
    slo = Slo(ttft_ms=500, tpot_ms=50)
    good = _req(0, 0.0, [0.1, 0.13, 0.16], 3)  # TTFT 100 ms, TPOT 30 ms
    late_first_token = _req(1, 0.0, [0.6, 0.63, 0.66], 3)  # TTFT 600 ms
    slow_tokens = _req(2, 0.0, [0.1, 0.2, 0.3], 3)  # TPOT 100 ms
    failed = _req(3, 0.0, [], 0, error="timeout")
    requests = [good, late_first_token, slow_tokens, failed]
    assert [meets_slo(r, slo) for r in requests] == [True, False, False, False]

    s = summarize(requests, wall_time_s=2.0, slo=slo)
    assert s.slo_attainment_pct == pytest.approx(25.0)  # 1 of the 4 sent
    assert s.goodput_req_per_s == pytest.approx(0.5)
    assert s.tpot_p50_ms == pytest.approx(30.0)  # median of 30, 30 and 100; the failed request has none


def test_percentile_linear_interpolation():
    values = list(range(1, 101))
    assert percentile(values, 50) == pytest.approx(50.5)
    assert percentile(values, 99) == pytest.approx(99.01)


def test_cv_uses_sample_std():
    assert cv([10, 10, 10]) == 0
    assert cv([9, 10, 11]) == pytest.approx(0.1)


def test_summarize_uses_successful_requests_only():
    ok1 = _req(0, 0.0, [0.1, 0.2], 2, prompt_tokens=10)
    ok2 = _req(1, 0.0, [0.3, 0.4, 0.5], 3, prompt_tokens=20)
    failed = _req(2, 0.0, [], 0, error="timeout")
    s = summarize([ok1, ok2, failed], wall_time_s=1.0)

    assert (s.num_ok, s.num_failed) == (2, 1)
    assert s.output_tokens == 5
    assert s.tokens_per_s == pytest.approx(5.0)
    assert s.req_per_s == pytest.approx(2.0)
    assert s.mean_prompt_tokens == pytest.approx(15.0)
    assert s.mean_output_tokens == pytest.approx(2.5)
    assert s.ttft_p50_ms == pytest.approx(200.0)  # median of 100 and 300
    assert s.itl_p50_ms == pytest.approx(100.0)  # pooled gaps: [100] + [100, 100]
    assert s.tpot_p50_ms == pytest.approx(100.0)
    assert s.e2e_p50_ms == pytest.approx(350.0)  # median of 200 and 500
    assert s.input_tokens_per_s == pytest.approx(30.0)
    assert s.slo_attainment_pct is None  # no SLO given


def test_embeddings_have_latency_and_input_throughput_but_no_token_timings():
    replies = [RequestResult(i, prompt_tokens=513, start_s=0.0, end_s=0.1 * (i + 1)) for i in range(3)]
    s = summarize(replies, wall_time_s=0.5)

    assert s.input_tokens == 1539 and s.input_tokens_per_s == pytest.approx(3078.0)
    assert s.e2e_p50_ms == pytest.approx(200.0)
    assert s.req_per_s == pytest.approx(6.0)
    assert [s.ttft_p50_ms, s.itl_p50_ms, s.tpot_p50_ms, s.tokens_per_s, s.mean_output_tokens] == [None] * 5


def test_summarize_with_no_success_is_not_measured():
    s = summarize([_req(0, 0.0, [], 0, error="refused")], wall_time_s=1.0)
    assert s.num_ok == 0
    assert s.ttft_p50_ms is None
    assert s.tokens_per_s is None

"""The goodput verdict: who passes, what a window scores, and when a change is kept."""

from __future__ import annotations

import pytest

from gitm.optimizer.goodput import (
    K26_H200_SLO,
    MIN_TAIL_REQUESTS,
    SLO,
    Window,
    goodput_verdict,
    passes,
    records_from_bench,
    score_window,
    tail_interval,
)
from gitm.tracer.vllm_stats import DEFAULT_TPOT_SLO_S, DEFAULT_TTFT_SLO_S, RequestRecord

SLO_PAIR = SLO(ttft_s=2.0, tpot_s=0.1)


def _rec(ttft: float = 0.5, tpot: float = 0.05, n: int = 11) -> RequestRecord:
    return RequestRecord(
        arrival_wall_s=0.0,
        first_token_wall_s=ttft,
        finished_wall_s=ttft + tpot * (n - 1),
        n_output_tokens=n,
    )


def _window(n_good: int, n_bad: int = 0, seconds: float = 100.0, n: int = 11) -> Window:
    bad = _rec(ttft=3.0, n=n)
    return Window([_rec(n=n)] * n_good + [bad] * n_bad, seconds)


def _verdict(base: list[Window], cand: list[Window], **kw):
    args = {"slo": SLO_PAIR, "min_gain": 0.02, "max_throughput_drop": 0.02, **kw}
    return goodput_verdict(base, cand, **args)


# --------------------------------------------------------------------------- #
# one request                                                                 #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (_rec(), True),
        (_rec(ttft=2.0, tpot=0.1), True),  # at the limit passes
        (_rec(ttft=2.01), False),
        (_rec(tpot=0.11), False),
    ],
)
def test_a_request_has_to_clear_both_limits(record, expected):
    assert passes(record, SLO_PAIR) is expected


def test_a_one_token_response_has_no_tpot_to_miss():
    assert passes(_rec(n=1), SLO_PAIR)


def test_a_request_cut_off_mid_stream_fails():
    record = RequestRecord(arrival_wall_s=0.0, first_token_wall_s=0.5, n_output_tokens=20)
    assert record.meets_slo(SLO_PAIR.ttft_s, SLO_PAIR.tpot_s)  # why passes() checks more
    assert not passes(record, SLO_PAIR)


def test_a_request_that_never_answered_fails():
    assert not passes(RequestRecord(arrival_wall_s=0.0), SLO_PAIR)


def test_a_one_token_request_that_never_finished_fails():
    # A build that reports the first token but not the finish, or a request still in
    # flight: one token, no TPOT expected, but it never completed.
    record = RequestRecord(arrival_wall_s=0.0, first_token_wall_s=0.5, n_output_tokens=1)
    assert record.meets_slo(SLO_PAIR.ttft_s, SLO_PAIR.tpot_s)  # why passes() checks more
    assert not passes(record, SLO_PAIR)


# --------------------------------------------------------------------------- #
# one window                                                                  #
# --------------------------------------------------------------------------- #
def test_goodput_is_passing_requests_over_window_length():
    score = score_window([_rec()] * 90 + [_rec(ttft=3.0)] * 10, SLO_PAIR, 50.0)
    assert score.n_requests == 100 and score.n_passed == 90
    assert score.goodput_rps == 90 / 50.0
    assert score.attainment == 0.9


def test_a_change_cannot_win_by_admitting_fewer_requests():
    # Goodput is a rate, so dropping work lowers it even though attainment rises.
    served = score_window([_rec()] * 90 + [_rec(ttft=3.0)] * 10, SLO_PAIR, 100.0)
    shed = score_window([_rec()] * 50, SLO_PAIR, 100.0)
    assert shed.attainment > served.attainment
    assert shed.goodput_rps < served.goodput_rps


def test_failed_requests_count_against_attainment_not_the_tail():
    score = score_window([_rec(), RequestRecord(arrival_wall_s=0.0)], SLO_PAIR, 10.0)
    assert score.attainment == 0.5
    assert score.ttft_p99_s == 0.5


def test_an_empty_window_is_zero_goodput_and_unknown_attainment():
    score = score_window([], SLO_PAIR, 10.0)
    assert score.goodput_rps == 0.0 and score.attainment is None
    assert score.ttft_p99_s is None and score.ttft_p99_interval_s is None


def test_a_window_needs_a_length():
    with pytest.raises(ValueError, match="window_s"):
        score_window([_rec()], SLO_PAIR, 0.0)


def test_the_k26_pair_says_where_it_came_from_and_is_not_the_placeholder():
    assert "job 334" in K26_H200_SLO.source
    assert (K26_H200_SLO.ttft_s, K26_H200_SLO.tpot_s) != (DEFAULT_TTFT_SLO_S, DEFAULT_TPOT_SLO_S)


def test_the_slo_has_no_default_to_fall_back_on():
    with pytest.raises(TypeError):
        goodput_verdict([_window(1)], [_window(1)], min_gain=0.0, max_throughput_drop=0.0)


# --------------------------------------------------------------------------- #
# the p99's interval                                                          #
# --------------------------------------------------------------------------- #
def test_interval_brackets_the_p99_and_narrows_with_samples():
    small = tail_interval(float(i) for i in range(1000))
    large = tail_interval(float(i) / 10 for i in range(10000))
    assert small[0] < 989.01 < small[1]
    assert large[0] < 989.91 < large[1]
    assert large[1] - large[0] < small[1] - small[0]


def test_interval_stays_inside_a_small_sample():
    assert tail_interval([1.0, 2.0, 3.0]) == (2.0, 3.0)
    assert tail_interval([7.0]) == (7.0, 7.0)
    assert tail_interval([]) is None


# --------------------------------------------------------------------------- #
# the verdict                                                                 #
# --------------------------------------------------------------------------- #
def test_a_sized_gain_is_kept():
    v = _verdict([_window(1000, 100)] * 2, [_window(1100)] * 2)
    assert v.state == "keep"
    assert v.goodput_delta_rps == pytest.approx(1.0)
    assert v.goodput_gain == pytest.approx(0.1)
    assert len(v.pairs) == 2


def test_a_gain_on_too_few_requests_is_not_kept():
    v = _verdict([_window(100, 10)] * 2, [_window(110)] * 2)
    assert v.state == "inconclusive"
    assert str(MIN_TAIL_REQUESTS) in v.reason


def test_failed_requests_do_not_count_toward_the_tail_sample():
    # 2,000 requests per arm, but only about 100 with a latency: the P99 sits on one.
    failed = [RequestRecord(arrival_wall_s=0.0)]
    base = [Window([_rec()] * 50 + failed * 950, 100.0)] * 2
    cand = [Window([_rec()] * 55 + failed * 945, 100.0)] * 2
    v = _verdict(base, cand)
    assert v.baseline.n_requests == 2000 and v.baseline.n_ttft_samples == 100
    assert v.state == "inconclusive"
    assert "100 TTFT" in v.reason and str(MIN_TAIL_REQUESTS) in v.reason


def test_one_token_replies_do_not_count_toward_the_tpot_sample():
    # Plenty of TTFT samples, but almost no request has a TPOT.
    base = [Window([_rec(n=1)] * 1000 + [_rec()] * 50 + [_rec(ttft=3.0, n=1)] * 50, 100.0)] * 2
    cand = [Window([_rec(n=1)] * 1050 + [_rec()] * 50, 100.0)] * 2
    v = _verdict(base, cand)
    assert v.baseline.n_ttft_samples == 2200 and v.baseline.n_tpot_samples == 100
    assert v.state == "inconclusive"
    assert "100 TPOT" in v.reason and "TTFT" not in v.reason


def test_a_limit_no_request_can_have_is_not_checked():
    # Every reply is one token, so there is no TPOT tail to size or read.
    base = [Window([_rec(n=1)] * 1000 + [_rec(ttft=3.0, n=1)] * 100, 100.0)] * 2
    cand = [Window([_rec(n=1)] * 1100, 100.0)] * 2
    assert _verdict(base, cand).state == "keep"


def test_a_loss_reverts_at_any_sample_size():
    assert _verdict([_window(50)], [_window(40, 10)]).state == "revert"


def test_a_gain_inside_the_noise_is_inconclusive():
    v = _verdict([_window(1000, 100)] * 2, [_window(1005, 95)] * 2)
    assert v.state == "inconclusive"


def test_a_gain_cannot_buy_a_raw_throughput_loss():
    # Goodput up, but every candidate output is half the length.
    v = _verdict([_window(1000, 100)] * 2, [_window(1100, n=6)] * 2)
    assert v.state == "revert"
    assert "tok/s" in v.reason


def test_a_candidate_that_breaks_a_baseline_inside_the_slo_reverts():
    base = [_window(1100)] * 2
    tail = [_rec(ttft=9.0)] * 60  # 2.7% of requests, so its P99 and interval sit at 9 s
    cand = [Window([_rec()] * 1200 + tail, 100.0)] * 2
    v = _verdict(base, cand)
    assert v.state == "revert"
    assert "TTFT P99" in v.reason


def test_a_baseline_past_the_slo_can_still_improve():
    # Both arms are over the limit, the candidate less so. A fixed limit alone would
    # reject every change at the load where one is needed most.
    base = [Window([_rec()] * 1000 + [_rec(ttft=9.0)] * 100, 100.0)] * 2
    cand = [Window([_rec()] * 1060 + [_rec(ttft=5.0)] * 40, 100.0)] * 2
    assert _verdict(base, cand).state == "keep"


def test_a_baseline_past_the_slo_still_cannot_get_worse():
    base = [Window([_rec()] * 1000 + [_rec(ttft=5.0)] * 100, 100.0)] * 2
    cand = [Window([_rec()] * 1060 + [_rec(ttft=9.0)] * 40, 100.0)] * 2
    assert _verdict(base, cand).state == "revert"


def test_a_candidate_from_zero_baseline_goodput_has_no_gain_ratio():
    base = [Window([_rec(ttft=3.0)] * 1100, 100.0)] * 2
    v = _verdict(base, [_window(1100)] * 2)
    assert v.state == "keep"
    assert v.goodput_gain is None


def test_one_more_passing_request_over_a_zero_baseline_is_not_a_gain():
    # Overloaded: nothing passes. A relative bar on zero is zero, so one request cleared it.
    base = [Window([_rec(ttft=3.0)] * 1100, 100.0)] * 2
    cand = [Window([_rec()] + [_rec(ttft=3.0)] * 1099, 100.0)] + [base[0]]
    assert _verdict(base, cand).state == "inconclusive"


def test_windows_must_pair_up():
    with pytest.raises(ValueError, match="paired"):
        _verdict([_window(1)], [_window(1), _window(1)])
    with pytest.raises(ValueError, match="paired"):
        _verdict([], [])


def test_noise_arguments_cannot_be_negative():
    with pytest.raises(ValueError, match="negative"):
        _verdict([_window(1)], [_window(1)], min_gain=-0.1)


# --------------------------------------------------------------------------- #
# past runs                                                                   #
# --------------------------------------------------------------------------- #
def test_bench_results_become_records():
    doc = {
        "start_times": [100.0, 101.0],
        "ttfts": [0.5, 0.0],
        "latencies": [1.5, 0.0],
        "output_lens": [11, 0],
        "errors": ["", "Traceback (most recent call last): ..."],
    }
    ok, failed = records_from_bench(doc)
    assert ok.ttft_s == pytest.approx(0.5)
    assert ok.tpot_s == pytest.approx(0.1)
    # The bench reports a failure with a TTFT of 0.0: it must not read as the fastest.
    assert failed.ttft_s is None and not passes(failed, SLO_PAIR)


def test_a_bench_result_without_per_request_columns_is_refused():
    with pytest.raises(ValueError, match="save-detailed"):
        records_from_bench({"ttfts": [0.5]})


def test_truncated_columns_are_refused():
    doc = {
        "start_times": [1.0, 2.0],
        "ttfts": [0.5],
        "latencies": [1.0, 1.0],
        "output_lens": [5, 5],
        "errors": ["", ""],
    }
    with pytest.raises(ValueError):
        records_from_bench(doc)

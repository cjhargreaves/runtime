"""The traffic-shift detector (ENG-98): fires on a shifted replay, quiet on a matched one.

Replays are drawn from the Mooncake fixture's fitted envelope (bursty: D=6.7) with
gitm.traffic.sample_trace. Synthetic replays only; the threshold is not calibrated on
real traffic, and these tests do not claim it is.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from gitm.traffic import fit, read_mooncake, sample_trace
from gitm.traffic.shift import (
    INCONCLUSIVE,
    N_BINS,
    SHIFTED,
    STABLE,
    ShiftConfig,
    TrafficProfile,
    detect_shift,
)

FIXTURE = Path(__file__).resolve().parents[1] / "benchmarks/traffic_replay/fixtures/mooncake_slice.jsonl"
BASE_S, WINDOW_S = 600.0, 300.0


@pytest.fixture(scope="module")
def envelope():
    return fit(read_mooncake(FIXTURE))


@pytest.fixture(scope="module")
def baseline(envelope):
    trace, _ = sample_trace(envelope, duration_s=BASE_S, seed=0)
    return TrafficProfile.from_trace(trace)


def _window_from_seed(seed):
    return _window(fit(read_mooncake(FIXTURE)), seed)


def _window(envelope, seed, **kw):
    trace, _ = sample_trace(envelope, duration_s=WINDOW_S, seed=seed, **kw)
    return TrafficProfile.from_trace(trace)


def test_matched_replays_stay_quiet_at_a_low_false_alarm_rate(envelope, baseline):
    fired = [s for s in range(1, 101) if detect_shift(baseline, _window(envelope, s)).shifted]
    assert len(fired) <= 5, f"false alarms on matched replays at seeds {fired}"


def test_a_short_baseline_does_not_raise_the_false_alarm_rate(envelope):
    """The baseline is a finite sample too; ignoring that fired on ~7-10% of matched windows."""
    fired = total = 0
    for b_seed in range(10):
        base_trace, _ = sample_trace(envelope, duration_s=120.0, seed=1000 + b_seed)
        base = TrafficProfile.from_trace(base_trace)
        for s in range(1, 11):
            total += 1
            fired += detect_shift(base, _window(envelope, s), ShiftConfig(null_draws=300)).shifted
    assert fired / total <= 0.03, f"{fired}/{total} matched windows fired against a 120 s baseline"


@pytest.mark.parametrize("kw, axis", [
    (dict(rate_mult=2.0), "rate"),
    (dict(rate_mult=0.5), "rate"),
    (dict(input_scale=2.0), "input"),
    (dict(input_scale=1.5), "input"),
    (dict(output_scale=0.4), "output"),
    (dict(output_scale=1.5), "output"),
])
def test_a_deliberately_shifted_replay_fires_and_names_the_axis(envelope, baseline, kw, axis):
    res = detect_shift(baseline, _window(envelope, 1, **kw))
    assert res.status == SHIFTED, res
    assert res.limiting_axis.startswith(axis)
    assert res.distance > res.threshold_used


@pytest.mark.parametrize("seed", range(1, 11))
def test_every_seed_of_a_large_shift_fires(envelope, baseline, seed):
    assert detect_shift(baseline, _window(envelope, seed, rate_mult=2.0, input_scale=2.0)).shifted


def test_a_small_drift_stays_below_the_threshold(envelope, baseline):
    res = detect_shift(baseline, _window(envelope, 1, rate_mult=1.1, input_scale=1.05))
    assert res.status == STABLE
    assert res.distance < 0.25


def test_a_short_window_is_inconclusive_not_a_verdict(envelope, baseline):
    trace, _ = sample_trace(envelope, duration_s=10.0, seed=3)
    short = TrafficProfile.from_trace(trace)
    res = detect_shift(baseline, short, ShiftConfig(min_requests=200))
    assert short.requests < 200
    assert res.status == INCONCLUSIVE and res.distance is None
    assert any(r.startswith("window_too_small") for r in res.reasons)


def test_a_small_window_raises_the_bar_it_must_clear(envelope, baseline):
    big = detect_shift(baseline, _window(envelope, 1))
    trace, _ = sample_trace(envelope, duration_s=80.0, seed=1)
    small = detect_shift(baseline, TrafficProfile.from_trace(trace), ShiftConfig(min_requests=50))
    assert small.noise_floor > big.noise_floor


def test_the_known_blind_spot_burstiness_alone_is_not_seen(envelope, baseline):
    """Same marginals, different bunching: this detector does not look at it."""
    res = detect_shift(baseline, _window(envelope, 1, burstiness=1.0))
    assert res.status == STABLE


def test_the_result_is_reproducible(envelope, baseline):
    w = _window(envelope, 1, rate_mult=2.0)
    assert detect_shift(baseline, w) == detect_shift(baseline, w)


def _cumulative(counts_by_edge):
    out, run = {}, 0
    for le in sorted(counts_by_edge):
        run += counts_by_edge[le]
        out[le] = run
    return out


EDGES = (16, 64, 256, 1024, 4096, math.inf)


def _vllm(span, in_counts, out_counts):
    return TrafficProfile.from_vllm_histograms(
        span_s=span,
        prompt_tokens=_cumulative(dict(zip(EDGES, in_counts, strict=True))),
        generation_tokens=_cumulative(dict(zip(EDGES, out_counts, strict=True))))


def test_vllm_histograms_match_and_shift():
    base = _vllm(600, [100, 300, 400, 300, 100, 20], [300, 500, 300, 100, 20, 0])
    same = _vllm(300, [52, 148, 205, 147, 52, 9], [150, 251, 149, 51, 10, 2])
    moved = _vllm(300, [5, 20, 80, 300, 400, 100], [220, 370, 220, 75, 15, 5])
    assert detect_shift(base, same).status == STABLE
    res = detect_shift(base, moved)
    assert res.status == SHIFTED and res.limiting_axis.startswith("input")


def test_vllm_histogram_counts_land_in_the_bin_of_their_upper_edge():
    p = _vllm(60, [0, 0, 5, 0, 0, 0], [5, 0, 0, 0, 0, 0])
    assert p.input_hist[16] == 5         # edge 256 -> bin 16 (half octaves)
    assert p.output_hist[8] == 5         # edge 16 -> bin 8
    assert p.requests == 5 and len(p.input_hist) == N_BINS


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="must not decrease"):
        TrafficProfile.from_vllm_histograms(
            span_s=1, prompt_tokens={16: 5, 64: 3}, generation_tokens={16: 5})
    with pytest.raises(ValueError, match="different requests"):
        TrafficProfile.from_vllm_histograms(
            span_s=1, prompt_tokens={16: 5}, generation_tokens={16: 4})
    with pytest.raises(ValueError, match="threshold"):
        ShiftConfig(threshold=1.5)
    with pytest.raises(ValueError, match="bins"):
        TrafficProfile(requests=1, span_s=1, input_hist=(1,), output_hist=(1,))


def _sparse_outputs(profile, keep):
    """The same traffic with only ``keep`` requests carrying an output length."""
    hist = list(profile.output_hist)
    total = sum(hist)
    scaled = [int(round(h * keep / total)) for h in hist]
    return TrafficProfile(profile.requests, profile.span_s, profile.input_hist, tuple(scaled),
                          profile.dispersion, profile.source)


def test_sparse_outputs_do_not_pass_for_a_full_set_of_observations(baseline):
    """Greptile P1: outputs were simulated at the request count, so a window with a few
    recorded outputs looked far more certain than it was and ordinary noise fired."""
    sparse_base = _sparse_outputs(baseline, 20)
    fired = 0
    for s in range(1, 41):
        window = _sparse_outputs(_window_from_seed(s), 20)
        res = detect_shift(sparse_base, window, ShiftConfig(null_draws=300))
        assert not any(c.startswith("output") for c in res.components), res.components
        assert any(r.startswith("output_not_compared") for r in res.reasons)
        fired += res.shifted
    assert fired <= 2


def test_enough_outputs_are_still_compared(envelope, baseline):
    res = detect_shift(baseline, _window(envelope, 1))
    assert "output_length" in res.components
    assert not any(r.startswith("output_not_compared") for r in res.reasons)


def test_the_windows_own_burstiness_raises_the_bar_for_the_rate(envelope):
    """A clumpy window's request count is far noisier than Poisson, so the same count
    difference clears the bar for a smooth window and not for a clumpy one."""
    hist = tuple([0] * 18 + [400] + [0] * (N_BINS - 19))
    base = TrafficProfile(requests=400, span_s=100.0, input_hist=hist, output_hist=hist,
                          dispersion=1.0)

    def window(dispersion):
        return TrafficProfile(requests=600, span_s=100.0, input_hist=tuple(
            int(x * 1.5) for x in hist), output_hist=tuple(int(x * 1.5) for x in hist),
            dispersion=dispersion)

    smooth, clumpy = detect_shift(base, window(1.0)), detect_shift(base, window(25.0))
    assert smooth.shifted
    assert clumpy.noise_floor > smooth.noise_floor
    assert not clumpy.shifted


# --- pair_distance: the raw distance with a caller-set cutoff (what ENG-183 asked for) ---


def _poisson_profile(requests, span_s, in_mult=1.0):
    base = [0] * N_BINS
    base[18], base[19], base[20] = 25, 50, 25
    hist = tuple(int(x * requests / 100 * (1.0 if in_mult == 1.0 else 1.0)) for x in base)
    if in_mult != 1.0:  # the same shape moved two bins up
        shifted = [0] * N_BINS
        for i, v in enumerate(hist):
            shifted[min(i + 2, N_BINS - 1)] += v
        hist = tuple(shifted)
    return TrafficProfile(requests=requests, span_s=span_s, input_hist=hist,
                          output_hist=tuple([0] * 18 + [requests] + [0] * (N_BINS - 19)))


def test_pair_distance_is_returned_where_detect_shift_says_inconclusive():
    from gitm.traffic.shift import pair_distance

    small = _poisson_profile(60, 60.0)
    base = _poisson_profile(400, 100.0)
    assert detect_shift(base, small).status == INCONCLUSIVE
    pd = pair_distance(base, small)
    assert pd.distance >= 0 and not pd.enough_data and pd.n_window == 60
    assert pd.noise_floor > 0


def test_pair_distance_agrees_with_detect_shift_when_there_is_enough_data():
    from gitm.traffic.shift import pair_distance

    base = _poisson_profile(400, 100.0)
    for win in (_poisson_profile(400, 100.0), _poisson_profile(400, 100.0, in_mult=2.0)):
        r, pd = detect_shift(base, win), pair_distance(base, win)
        assert pd.enough_data
        assert pd.distance == pytest.approx(r.distance)
        assert pd.similar == (r.status == STABLE)
        assert pd.noise_floor == pytest.approx(r.noise_floor)


def test_the_cutoff_is_the_callers_to_set():
    from gitm.traffic.shift import pair_distance

    base = _poisson_profile(400, 100.0)
    moved = _poisson_profile(400, 100.0, in_mult=2.0)
    tight, loose = pair_distance(base, moved, cutoff=0.05), pair_distance(base, moved, cutoff=0.99)
    assert tight.distance == loose.distance  # the raw number does not depend on the cutoff
    assert not tight.similar and loose.similar


def test_pair_distance_refuses_empty_windows_and_a_bad_cutoff():
    from gitm.traffic.shift import pair_distance

    base = _poisson_profile(400, 100.0)
    empty = TrafficProfile(requests=0, span_s=10.0, input_hist=tuple([0] * N_BINS),
                           output_hist=tuple([0] * N_BINS))
    with pytest.raises(ValueError):
        pair_distance(base, empty)
    with pytest.raises(ValueError):
        pair_distance(base, base, cutoff=0.0)


def test_pair_distance_gives_the_three_way_call_a_window_runner_needs():
    from gitm.traffic.shift import NOT_ENOUGH, NOT_SIMILAR, SIMILAR, pair_distance

    base = _poisson_profile(400, 100.0)
    assert pair_distance(base, _poisson_profile(400, 100.0)).verdict == SIMILAR
    assert pair_distance(base, _poisson_profile(400, 100.0, in_mult=2.0)).verdict == NOT_SIMILAR
    short = pair_distance(base, _poisson_profile(60, 100.0))
    assert short.verdict == NOT_ENOUGH and short.shortfall == 140  # 200 - 60
    assert pair_distance(base, _poisson_profile(400, 100.0)).shortfall == 0


def test_the_ledger_fields_carry_the_raw_distance_and_what_it_was_judged_against():
    from gitm.traffic.shift import pair_distance

    pd = pair_distance(_poisson_profile(400, 100.0), _poisson_profile(400, 100.0, in_mult=2.0),
                       cutoff=0.3)
    f = pd.ledger_fields()
    assert f["traffic_distance"] == pd.distance and f["traffic_cutoff"] == 0.3
    assert f["traffic_verdict"] == pd.verdict and f["traffic_noise_floor"] == pd.noise_floor
    assert f["traffic_requests_window"] == 400


# --- the null count: never below zero (Sebastian's review of #240) ---


def _same_shape(requests, span_s, dispersion):
    hist = tuple([0] * 18 + [requests] + [0] * (N_BINS - 19))
    return TrafficProfile(requests=requests, span_s=span_s, input_hist=hist, output_hist=hist,
                          dispersion=dispersion)


@pytest.mark.parametrize("base_dispersion", [1.0, 6.7])
def test_a_short_window_at_five_times_the_rate_is_shifted_even_when_bursty(base_dispersion):
    """400 requests over 100 s is 4 rps; 200 over 8.3 s is about 24 rps. The window's expected
    count under the null is about 33 with a spread of about 15, and a normal count clamped at
    zero put roughly 1% of the draws at exactly 0, which set the noise floor at 1.0."""
    base = _same_shape(400, 100.0, base_dispersion)
    window = _same_shape(200, 8.3, 6.7)
    r = detect_shift(base, window)
    assert r.noise_floor < 0.9, r
    assert r.shifted, r


@pytest.mark.parametrize("dispersion", [25.0, 6.7])
def test_the_noise_floor_is_below_the_maximum_for_a_two_and_a_five_times_surge(dispersion):
    base = _same_shape(400, 100.0, 1.0)
    for rate_multiple in (2, 5):
        window = _same_shape(200, 200 / (4.0 * rate_multiple), dispersion)  # 200 req, short span
        assert detect_shift(base, window).noise_floor < 1.0, (dispersion, rate_multiple)


def test_the_known_limit_a_very_large_surge_of_bursty_traffic_can_still_read_as_stable():
    """Not the zero-count artifact: a window sized by request count gets shorter the bigger the
    surge, so its expected count under the null shrinks, and for bursty traffic a count of 0 is
    then a plausible chance outcome. At D=6.7 a 20x surge has a noise floor of 1.0, and at
    D=25 so does 10x. Fixing this needs the null conditioned on the window's request count
    rather than its span; recorded here so nobody reads 'stable' as 'no surge' on such a window."""
    base = _same_shape(400, 100.0, 1.0)
    assert detect_shift(base, _same_shape(200, 200 / (4.0 * 20), 6.7)).noise_floor == 1.0
    assert not detect_shift(base, _same_shape(200, 200 / (4.0 * 10), 25.0)).shifted
    # smooth traffic (D=1) is not affected: 40x is still called
    assert detect_shift(base, _same_shape(200, 200 / (4.0 * 40), 1.0)).shifted


@pytest.mark.parametrize("mean, dispersion", [(33.2, 0.4), (33.2, 1.0), (33.2, 6.7),
                                              (400.0, 25.0), (3.0, 6.7)])
def test_the_null_count_has_the_requested_mean_and_variance_and_is_never_negative(
        mean, dispersion):
    import numpy as np

    from gitm.traffic.shift import _count

    rng = np.random.default_rng(1)
    draws = np.array([_count(rng, mean, dispersion) for _ in range(40_000)])
    assert (draws >= 0).all() and (draws == np.floor(draws)).all()
    assert draws.mean() == pytest.approx(mean, rel=0.05)
    want_var = mean * max(dispersion, 1.0)  # Poisson for D <= 1: variance cannot go below the mean
    assert draws.var() == pytest.approx(want_var, rel=0.1)
    if dispersion > 1.0 and mean >= 30:
        assert (draws == 0).mean() < 0.001  # no pile-up of zeros


def test_a_zero_expected_count_draws_zero():
    import numpy as np

    from gitm.traffic.shift import _count

    assert _count(np.random.default_rng(0), 0.0, 6.7) == 0.0
    assert _count(np.random.default_rng(0), -1.0, 1.0) == 0.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_a_dispersion_that_is_not_a_finite_non_negative_number_is_refused(bad):
    with pytest.raises(ValueError, match="dispersion"):
        _same_shape(100, 10.0, bad)

"""Synthetic varying traffic (gitm.traffic.varying, ENG-178), scored by ENG-98's metric.

Everything here is synthetic. Nothing was replayed on an engine; the tests check that the
trace is well formed and that the traffic-distance metric calls the changing stretches
different and the matching ones the same.
"""

from __future__ import annotations

import pytest

from gitm.traffic import write_timed_trace
from gitm.traffic.shift import TrafficProfile, detect_shift
from gitm.traffic.varying import DEFAULT_PHASES, Phase, phase_windows, slice_trace, varying_trace

WINDOW_S = 100.0
SEEDS = range(20)
PHASE_S = 120


def _seed_of(trace):
    return int(trace.meta.path.rsplit("=", 1)[1])


def _window(trace, phase_index, phases=DEFAULT_PHASES):
    """The first WINDOW_S seconds of a phase, cut at the phase's real edge on this trace."""
    start = phase_windows(seed=_seed_of(trace), phases=phases)[phase_index][1]
    return TrafficProfile.from_trace(slice_trace(trace, max(start, 0.0), max(start, 0.0) + WINDOW_S))


def _verdicts(trace):
    """Each phase's window against the first phase's window (the baseline)."""
    base = _window(trace, 0)
    return {i: detect_shift(base, _window(trace, i)) for i in range(1, 4)}


def test_same_seed_same_trace_and_a_different_seed_differs():
    a, b, c = varying_trace(seed=3), varying_trace(seed=3), varying_trace(seed=4)
    assert a.requests == b.requests and a.meta.sha256 == b.meta.sha256
    assert a.requests != c.requests and a.meta.sha256 != c.meta.sha256


def test_trace_is_well_formed_and_reconciles():
    t = varying_trace(seed=0)
    arr = t.arrivals
    assert arr[0] == 0.0 and arr == sorted(arr)
    assert len(t) == t.meta.rows_emitted == t.meta.rows_read
    assert all(r.input_tokens >= 1 and r.output_tokens >= 1 for r in t.requests)
    assert t.meta.source == "synthetic-varying"
    assert any("synthetic" in n for n in t.meta.notes)


def test_phases_have_the_rates_and_lengths_they_declare():
    t = varying_trace(seed=0)
    (_, q0, q1), (_, b0, b1), (_, l0, l1), _ = phase_windows(seed=0)
    quiet = slice_trace(t, max(q0, 0.0), q1)
    burst = slice_trace(t, b0, b1)
    long_ = slice_trace(t, l0, l1)
    assert 3.0 < quiet.rate_rps() < 5.0
    assert 9.0 < burst.rate_rps() < 15.0
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    assert med(long_.input_tokens) > 3 * med(quiet.input_tokens)
    assert med(long_.output_tokens) > 2 * med(quiet.output_tokens)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_metric_calls_the_burst_and_long_prompt_stretches_different(seed):
    v = _verdicts(varying_trace(seed=seed))
    for phase in (1, 2):  # the burst, then the long mixed prompts
        assert v[phase].shifted, (seed, phase, v[phase])


def test_the_metric_calls_matching_stretches_the_same_across_seeds():
    """The return to the baseline's own phase, and an independent quiet stretch."""
    fired = total = 0
    for seed in SEEDS:
        a, other = varying_trace(seed=seed), varying_trace(seed=seed + 100)
        base = _window(a, 0)
        for window in (_window(a, 3), _window(other, 0)):
            total += 1
            fired += detect_shift(base, window).shifted
    assert fired <= 0.05 * total, f"{fired}/{total} matching windows were called shifted"


def test_a_clumpy_window_at_an_unchanged_rate_is_not_called_a_rate_shift():
    """Same rate and lengths, but the window's arrivals come in clumps.

    The window's request count is far noisier than Poisson, so a count that happens to land
    high must not read as a rate shift. (shift.py does not compare burstiness itself; the
    default burst phase is caught by its 3x rate.)
    """
    phases = (
        Phase("smooth", 120, rate_rps=6.0, input_median=600),
        Phase("clumped", 120, rate_rps=6.0, input_median=600, burst_size=30, burst_spread_s=1.0),
    )
    fired, n = 0, 100
    for seed in range(n):
        t = varying_trace(seed=seed, phases=phases)
        base, win = _window(t, 0, phases), _window(t, 1, phases)
        assert win.dispersion > 3 * base.dispersion  # it really is clumpier
        fired += detect_shift(base, win).shifted
    # Measured: 16/100 when the noise used the baseline's dispersion for both sides, 4/100 now.
    assert fired <= 8, f"{fired}/{n} clumpy windows were called shifted"


def test_slice_trace_rebases_and_uses_the_nominal_window_as_its_span():
    t = varying_trace(seed=0)
    s = slice_trace(t, 100, 160)
    assert s.meta.span_s == 60.0
    assert all(0.0 <= r.arrival_s < 60.0 for r in s.requests)
    assert len(s) == sum(1 for r in t.requests if 100 <= r.arrival_s < 160)
    with pytest.raises(ValueError):
        slice_trace(t, 10, 10)


@pytest.mark.parametrize("bad", [
    Phase("x", 0, rate_rps=1, input_median=10),
    Phase("x", 10, rate_rps=0, input_median=10),
    Phase("x", 10, rate_rps=1, input_median=0),
    Phase("x", 10, rate_rps=1, input_median=10, burst_size=0),
])
def test_bad_phases_are_refused(bad):
    with pytest.raises(ValueError):
        varying_trace(phases=(bad,))
    with pytest.raises(ValueError):
        varying_trace(phases=())


def test_the_trace_writes_as_a_replayable_timed_trace(tmp_path):
    t = varying_trace(seed=0, phases=DEFAULT_PHASES[:2])
    out = tmp_path / "varying.jsonl"
    plan = write_timed_trace(t, out)
    assert out.exists() and out.stat().st_size > 0
    assert plan is not None


def test_the_command_writes_a_replay_file_and_prints_the_bench_command(tmp_path, capsys):
    from gitm.traffic.varying import main

    out = tmp_path / "v.jsonl"
    assert main(["--seed", "1", "--out", str(out), "--model", "some/model"]) == 0
    text = capsys.readouterr().out
    assert out.exists() and "vllm bench serve" in text and "some/model" in text
    assert "PASS" in text and "not run" in text


@pytest.mark.parametrize("seed", range(10))
def test_the_default_trace_survives_the_timed_trace_round_trip(tmp_path, seed):
    from gitm.traffic.replay import read_timed_trace
    from gitm.traffic.validate import REPLAY_THRESHOLDS, compare

    t = varying_trace(seed=seed)
    out = tmp_path / "v.jsonl"
    write_timed_trace(t, out)
    report = compare(t, read_timed_trace(out), thresholds=REPLAY_THRESHOLDS)
    assert report.passed, report.render()


@pytest.mark.parametrize("seed", range(30))
def test_every_phase_reaches_the_detectors_request_floor_in_reasonable_time(seed):
    """ENG-183 sizes windows by request count (about 200). The quiet stretches are the slowest
    to fill, so each phase must reach 200 requests quickly (measured worst case over 200
    seeds is about 63 s against a 120 s phase) or the runner would wait too long to compare."""
    t = varying_trace(seed=seed)
    for name, start, end in phase_windows(seed=seed):
        in_phase = [a - start for a in t.arrivals if start <= a < end]
        assert len(in_phase) >= 200, (name, len(in_phase))
        assert in_phase[199] <= 80.0, (name, in_phase[199])


def test_phase_windows_follow_the_rebase_to_the_first_arrival():
    """A quiet first phase can start seconds late; the later edges move with it."""
    phases = (Phase("slow", 60, rate_rps=0.05, input_median=100),
              Phase("next", 60, rate_rps=5.0, input_median=100))
    for seed in range(10):
        t = varying_trace(seed=seed, phases=phases)
        (n0, s0, e0), (n1, s1, e1) = phase_windows(seed=seed, phases=phases)
        assert (n0, n1) == ("slow", "next")
        assert e0 == s1 and e1 - s1 == pytest.approx(60) and e0 - s0 == pytest.approx(60)
        assert s0 < 0.0  # the first request came after the first phase began
        # every request in the second window really came from the second phase: rate matches
        nxt = slice_trace(t, s1, e1)
        assert 3.5 < nxt.rate_rps() < 6.5, (seed, s1, nxt.rate_rps())
        assert any(f"{s1:.0f}-{e1:.0f}s" in n for n in t.meta.notes)


@pytest.mark.parametrize("spread", [1.0, 30.0, 120.0, 400.0])
def test_bursts_keep_the_declared_rate_however_long_the_spread(spread):
    """A burst spread as long as the phase, or longer, must not thin the traffic."""
    phase = Phase("b", 120, rate_rps=6.0, input_median=100, burst_size=12, burst_spread_s=spread)
    counts = [len(varying_trace(seed=s, phases=(phase,))) for s in range(200, 260)]
    mean_rate = sum(counts) / len(counts) / 120
    assert 5.4 < mean_rate < 6.6, (spread, mean_rate)


def test_the_printed_command_quotes_paths_with_spaces(tmp_path, capsys):
    import shlex

    from gitm.traffic.varying import main

    out = tmp_path / "traffic runs" / "v.jsonl"
    out.parent.mkdir()
    assert main(["--out", str(out), "--model", "some/model"]) == 0
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "vllm bench serve" in ln)
    assert str(out) in shlex.split(line)


def _captured():
    """A small trace that has prefix chains, sessions and source latencies, like a real capture."""
    from gitm.traffic.schema import CanonicalRequest, Trace, TraceMeta

    reqs = [CanonicalRequest(arrival_s=float(i), input_tokens=900, output_tokens=40,
                             session_id=f"s{i % 3}" if i % 4 else None,
                             prefix_blocks=(1, 2) if i % 2 else (1, 100 + i),
                             source_e2e_latency_s=0.5 + i) for i in range(20)]
    meta = TraceMeta(source="captured", path="x.jsonl", sha256="ab", rows_read=25, rows_emitted=20,
                     drops={"bad": 5}, span_s=19.0, prefix_block_tokens=512,
                     has_prefix_identity=True, has_session_identity=True, session_rows=15,
                     sessions=3)
    return Trace(meta=meta, requests=reqs)


def test_a_slice_keeps_prefix_blocks_sessions_and_latencies_and_recounts_identity(tmp_path):
    from gitm.traffic.replay import read_timed_trace

    t = _captured()
    s = slice_trace(t, 4, 9)  # requests 4..8
    assert [r.prefix_blocks for r in s.requests] == [r.prefix_blocks for r in t.requests[4:9]]
    assert [r.session_id for r in s.requests] == [r.session_id for r in t.requests[4:9]]
    assert [r.source_e2e_latency_s for r in s.requests] == [r.source_e2e_latency_s
                                                           for r in t.requests[4:9]]
    assert s.requests[0].arrival_s == 0.0 and s.meta.span_s == 5.0
    m = s.meta
    assert m.has_prefix_identity and m.prefix_block_tokens == 512
    assert m.has_session_identity and m.session_rows == 3 and m.sessions == 3  # 4 and 8 have none
    assert m.drops == {} and m.rows_read == m.rows_emitted == 5
    # shared prefixes survive the write: the odd requests still share their (1, 2) chain
    write_timed_trace(s, tmp_path / "s.jsonl")
    back = read_timed_trace(tmp_path / "s.jsonl")
    assert [r.prefix_blocks for r in back.requests] == [r.prefix_blocks for r in s.requests]


def test_a_slice_with_no_sessions_or_prefixes_says_so():
    t = _captured()
    only = slice_trace(t, 0, 1)  # request 0: no session, a prefix chain
    assert not only.meta.has_session_identity and only.meta.sessions == 0
    bare = varying_trace(seed=0)
    s = slice_trace(bare, 0, 10)
    assert not s.meta.has_prefix_identity and s.meta.prefix_block_tokens is None


def test_a_slice_replays_with_the_rate_it_reported_once_made_replayable(tmp_path):
    from gitm.traffic.replay import read_timed_trace
    from gitm.traffic.validate import REPLAY_THRESHOLDS, compare
    from gitm.traffic.varying import replayable

    s = slice_trace(_captured(), 4, 9)  # requests at 4..8 in a [4, 9) window: nominal span 5 s
    assert s.meta.span_s == 5.0
    out = tmp_path / "s.jsonl"
    write_timed_trace(replayable(s), out)
    back = read_timed_trace(out)
    assert back.meta.span_s == 4.0  # the file only knows first to last
    report = compare(replayable(s), back, thresholds=REPLAY_THRESHOLDS)
    assert report.passed, report.render()
    # and the unprepared slice is the case that disagrees, which is why the helper exists
    assert s.rate_rps() != back.rate_rps()
    with pytest.raises(ValueError):
        replayable(slice_trace(_captured(), 100, 200))

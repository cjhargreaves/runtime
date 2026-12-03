"""CPU tests for the customer-side one-shot gain verifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from gitm.cutover.record import load_record, new_run_record, set_gain_verify
from gitm.cutover.switch import CutoverError, write_healthy_window_stub
from gitm.cutover.verify import (
    GainWindow,
    combine_gain_windows,
    decide_verdict,
    verify_gain,
)
from gitm.traffic.shift import (
    N_BINS,
    NOT_ENOUGH,
    NOT_SIMILAR,
    SIMILAR,
    PairDistance,
    ShiftConfig,
    TrafficProfile,
)


def _hist_at(bin_idx: int, n: int) -> tuple[int, ...]:
    return tuple(n if i == bin_idx else 0 for i in range(N_BINS))


def _profile(n: int = 200, span_s: float = 10.0, bin_idx: int = N_BINS // 2) -> TrafficProfile:
    h = _hist_at(bin_idx, n)
    return TrafficProfile(
        requests=n, span_s=span_s, input_hist=h, output_hist=h, dispersion=1.0,
    )


def _similar_profile(w: GainWindow) -> TrafficProfile:
    return _profile(n=max(w.requests, 200))


def _pd(*, verdict_like: str, n: int = 200) -> PairDistance:
    enough = verdict_like != NOT_ENOUGH
    similar = verdict_like == SIMILAR
    return PairDistance(
        distance=0.0 if similar else 0.9,
        components={"rate": 0.0 if similar else 0.9},
        limiting_axis="rate",
        n_baseline=n if enough else 10,
        n_window=n if enough else 10,
        noise_floor=0.1,
        cutoff=0.25,
        similar=similar,
        enough_data=enough,
        shortfall=0 if enough else 190,
    )


def test_decide_keep_on_gain_above_threshold():
    assert decide_verdict(gain=0.05, threshold=0.01, traffic=_pd(verdict_like=SIMILAR)) == (
        "keep", "gain",
    )


def test_decide_rollback_on_loss():
    assert decide_verdict(gain=-0.05, threshold=0.01, traffic=_pd(verdict_like=SIMILAR)) == (
        "rollback", "loss",
    )


def test_decide_no_gain_within_band():
    assert decide_verdict(gain=0.0, threshold=0.01, traffic=_pd(verdict_like=SIMILAR)) == (
        "rollback", "no_gain",
    )


def test_decide_inconclusive_on_traffic_shift():
    assert decide_verdict(gain=0.5, threshold=0.01, traffic=_pd(verdict_like=NOT_SIMILAR)) == (
        "inconclusive", "traffic_not_similar",
    )


def test_set_gain_verify_mirrors_state():
    rec = new_run_record(run_id="t")
    rec = set_gain_verify(rec, {"verdict": "keep", "reason": "gain"})
    assert rec["state"] == "promoted" and rec["gain_verify"]["verdict"] == "keep"
    rec = set_gain_verify(rec, {"verdict": "rollback", "reason": "loss"})
    assert rec["state"] == "rolled_back"
    rec = set_gain_verify(rec, {"verdict": "inconclusive", "reason": "traffic_not_similar"})
    assert rec["state"] == "inconclusive"


def _scripted_measure(values: list[float], *, requests: int = 200):
    scores = iter(values)

    def measure() -> GainWindow:
        return GainWindow(value=next(scores), span_s=10.0, requests=requests)

    return measure


def _fake_swap(state: str):
    def fn(**kwargs: Any) -> dict[str, Any]:
        from gitm.cutover.record import append_cutover_event, mutate_record, new_run_record

        path = Path(kwargs["run_record_path"])

        def mut(existing):
            rec = existing or new_run_record(run_id=kwargs.get("run_id") or "t")
            return append_cutover_event(
                rec, state=state, node_healthy_for_window=True, drained=True,
                from_url="http://a", to_url="http://b",
                cause=kwargs.get("cause", ""), reason=kwargs.get("reason", ""),
                health_before=True,
            )

        return {
            "swap": {"drained": True, "from": "http://a", "to": "http://b"},
            "record": mutate_record(path, mut),
        }

    return fn


@pytest.fixture
def health(tmp_path: Path) -> Path:
    return write_healthy_window_stub(tmp_path / "health.json", healthy=True)


def _run(tmp_path: Path, health: Path, values: list[float], **kw: Any):
    opts: dict[str, Any] = dict(
        admin_socket=tmp_path / "sock",
        stable_url="http://stable",
        canary_url="http://canary",
        node_health_window=health,
        run_record_path=tmp_path / "record.json",
        measure_window=_scripted_measure(values),
        traffic_profile=_similar_profile,
        objective="requests_within_slo_per_second",
        threshold=0.01,
        shift_config=ShiftConfig(min_requests=50, null_draws=50),
        promote_fn=_fake_swap("promoted"),
        rollback_fn=_fake_swap("rolled_back"),
    )
    opts.update(kw)
    return verify_gain(**opts)


def test_verify_keep_on_known_gain(tmp_path: Path, health: Path):
    result = _run(tmp_path, health, [100.0, 110.0])
    assert result.verdict == "keep" and result.reason == "gain"
    assert result.restart_count == 1 and result.gain == pytest.approx(0.10)
    gv = load_record(tmp_path / "record.json")["gain_verify"]
    assert gv["baseline_window"]["value"] == 100.0
    assert gv["verify_window"]["value"] == 110.0
    assert "traffic_verdict" in gv["traffic"]
    assert gv["rollback_status"] == "not_attempted"


def test_verify_no_gain_rolls_back(tmp_path: Path, health: Path):
    result = _run(tmp_path, health, [100.0, 110.0], threshold=0.15)
    assert result.verdict == "rollback" and result.reason == "no_gain"
    assert result.restart_count == 2
    assert result.threshold == 0.15


def test_verify_loss_rolls_back(tmp_path: Path, health: Path):
    result = _run(tmp_path, health, [100.0, 90.0])
    assert result.verdict == "rollback" and result.reason == "loss"
    assert result.restart_count == 2
    assert result.record["gain_verify"]["rollback_status"] == "succeeded"
    assert result.record["gain_verify"]["rollback_error"] is None


def test_verify_traffic_not_similar_is_inconclusive(tmp_path: Path, health: Path):
    def traffic_profile(w: GainWindow) -> TrafficProfile:
        if w.value >= 110:
            return _profile(n=200, bin_idx=30)
        return _profile(n=200, bin_idx=5)

    result = _run(
        tmp_path, health, [100.0, 120.0],
        traffic_profile=traffic_profile,
        max_verify_extends=0,
        shift_config=ShiftConfig(min_requests=50, null_draws=50, threshold=0.05),
    )
    assert result.verdict == "inconclusive"
    assert result.reason == "traffic_not_similar"
    assert result.restart_count == 2
    assert load_record(tmp_path / "record.json")["state"] == "inconclusive"


def test_verify_record_holds_required_acceptance_fields(tmp_path: Path, health: Path):
    _run(tmp_path, health, [100.0, 112.0])
    gv = load_record(tmp_path / "record.json")["gain_verify"]
    for key in (
        "baseline_window", "verify_window", "verdict", "restart_count",
        "stall_seconds", "objective", "confidence", "gain", "threshold",
    ):
        assert key in gv
    assert gv["stall_seconds"] >= 0
    assert gv["confidence"] is None
    assert gv["objective"] == "requests_within_slo_per_second"


def test_verify_extends_combine_request_counts(tmp_path: Path, health: Path):
    a = GainWindow(value=100.0, span_s=10.0, requests=120)
    b = GainWindow(value=100.0, span_s=10.0, requests=120)
    merged = combine_gain_windows([a, b])
    assert merged.requests == 240
    assert merged.span_s == 20.0
    assert merged.value == pytest.approx(100.0)

    calls = {"n": 0}

    def measure() -> GainWindow:
        calls["n"] += 1
        # 1) baseline with enough requests; 2–3) short verify halves that must combine
        if calls["n"] == 1:
            return GainWindow(value=100.0, span_s=5.0, requests=200)
        return GainWindow(value=100.0, span_s=5.0, requests=120)

    def traffic_profile(w: GainWindow) -> TrafficProfile:
        return _profile(n=w.requests)

    result = _run(
        tmp_path, health, [100.0],
        measure_window=measure,
        traffic_profile=traffic_profile,
        combine_windows=combine_gain_windows,
        max_verify_extends=1,
        shift_config=ShiftConfig(min_requests=200, null_draws=20),
    )
    assert calls["n"] == 3  # baseline + two verify halves
    assert result.verify_window.requests == 240
    assert result.verdict == "rollback" and result.reason == "no_gain"


@pytest.mark.parametrize("extension_requests", [None, 0, 200])
def test_idle_verify_window_uses_traffic_extension_policy(tmp_path: Path, health: Path, extension_requests):
    windows = [GainWindow(100.0, 20.0, 200), GainWindow(0.0, 10.0, 0)]
    if extension_requests is not None:
        windows.append(GainWindow(220.0 if extension_requests else 0.0, 10.0, extension_requests))
    pending = iter(windows)

    result = _run(
        tmp_path, health, [],
        measure_window=lambda: next(pending),
        traffic_profile=lambda w: _profile(n=w.requests, span_s=w.span_s),
        combine_windows=combine_gain_windows if extension_requests is not None else None,
    )

    proof = result.record["gain_verify"]
    assert proof["verify_extends"] == int(extension_requests is not None)
    if extension_requests:
        assert (result.verdict, result.reason) == ("keep", "gain")
        assert result.gain == pytest.approx(0.1)
        assert result.verify_window.requests == 200
    else:
        assert (result.verdict, result.reason) == ("inconclusive", NOT_ENOUGH)
        assert result.gain is None
        assert proof["traffic"]["traffic_verdict"] == NOT_ENOUGH
        assert proof["traffic"]["traffic_requests_window"] == 0
        assert proof["traffic"]["traffic_distance"] is None
        assert proof["rollback_status"] == "succeeded"


def test_verify_post_promote_failure_rolls_back_and_records(
    tmp_path: Path, health: Path,
):
    n = {"measure": 0, "rollback": 0}

    def measure() -> GainWindow:
        n["measure"] += 1
        if n["measure"] == 2:
            raise RuntimeError("request errors on candidate")
        return GainWindow(value=100.0, span_s=10.0, requests=200)

    def rollback(**kwargs: Any) -> dict[str, Any]:
        n["rollback"] += 1
        return _fake_swap("rolled_back")(**kwargs)

    with pytest.raises(RuntimeError, match="request errors on candidate"):
        _run(
            tmp_path, health, [100.0],
            measure_window=measure,
            rollback_fn=rollback,
        )
    assert n["rollback"] == 1
    rec = load_record(tmp_path / "record.json")
    assert rec["gain_verify"]["verdict"] == "inconclusive"
    assert "post_promote_error" in rec["gain_verify"]["reason"]


@pytest.mark.parametrize("swap_before_error", [False, True])
@pytest.mark.parametrize("measure_fails", [False, True])
def test_failed_rollback_preserves_decision_and_cutover_state(
    tmp_path: Path, health: Path, monkeypatch: pytest.MonkeyPatch,
    swap_before_error: bool, measure_fails: bool,
):
    def wait_healthy(url, **kwargs):
        assert url == "http://stable"
        if not swap_before_error:
            raise CutoverError("stable unavailable")

    def admin(_socket, method, path, body, **kwargs):
        assert swap_before_error
        assert method == "POST" and path == "/admin/upstream" and body["url"] == "http://stable"
        return {"from": "http://canary", "to": "http://stable", "drained": False, "still_inflight": 1}

    values = iter([100.0, 85.0])

    def measure() -> GainWindow:
        value = next(values)
        if value == 85.0 and measure_fails:
            raise RuntimeError("candidate measurement failed")
        return GainWindow(value=value, span_s=10.0, requests=200)

    monkeypatch.setattr("gitm.cutover.switch.wait_url_healthy", wait_healthy)
    monkeypatch.setattr("gitm.cutover.switch.admin_call", admin)
    rollback_error = "rollback drain failed" if swap_before_error else "stable unavailable"
    if measure_fails:
        error_type = RuntimeError
        match = f"candidate measurement failed; rollback recovery also failed: {rollback_error}"
    else:
        error_type = CutoverError
        match = rollback_error
    with pytest.raises(error_type, match=match):
        _run(tmp_path, health, [], measure_window=measure, rollback_fn=None)

    record = load_record(tmp_path / "record.json")
    assert record["state"] == ("rolled_back" if swap_before_error else "promoted")
    assert record["state"] == record["cutover_events"][-1]["state"]
    proof = record["gain_verify"]
    assert proof["baseline_window"]["value"] == 100.0
    assert proof["rollback_status"] == "failed"
    assert rollback_error in proof["rollback_error"]
    assert proof["restart_count"] == 1
    assert proof["stall_seconds"] >= 0
    if measure_fails:
        assert proof["verdict"] == "inconclusive"
        assert proof["verify_window"] is None
        assert proof["error"] == "candidate measurement failed"
    else:
        assert (proof["verdict"], proof["reason"]) == ("rollback", "loss")
        assert proof["verify_window"]["value"] == 85.0
        assert proof["gain"] == pytest.approx(-0.15)
        assert proof["traffic"]["traffic_verdict"] == SIMILAR


@pytest.mark.parametrize("swap_before_error", [False, True])
def test_failed_promote_restores_stable_only_if_traffic_moved(
    tmp_path: Path, health: Path, monkeypatch: pytest.MonkeyPatch, swap_before_error: bool,
):
    stable = "http://stable"
    canary = "http://canary"
    upstream = stable
    swaps = []
    checks = []

    def wait_healthy(url, **kwargs):
        if url == canary and not swap_before_error:
            raise CutoverError("candidate unavailable")

    def admin(_socket, method, path, body=None, **kwargs):
        nonlocal upstream
        if method == "GET":
            assert path == "/admin/state"
            checks.append(upstream)
            return {"upstream": upstream + "/"}
        assert method == "POST" and path == "/admin/upstream"
        old, upstream = upstream, body["url"]
        swaps.append(upstream)
        drained = upstream == stable
        return {"from": old, "to": upstream, "drained": drained, "still_inflight": int(not drained)}

    monkeypatch.setattr("gitm.cutover.switch.wait_url_healthy", wait_healthy)
    monkeypatch.setattr("gitm.cutover.switch.admin_call", admin)
    monkeypatch.setattr("gitm.cutover.verify.admin_call", admin)

    error = "promote drain failed" if swap_before_error else "candidate unavailable"
    with pytest.raises(CutoverError, match=error):
        _run(tmp_path, health, [100.0], promote_fn=None, rollback_fn=None)

    assert checks == [canary if swap_before_error else stable]
    assert swaps == ([canary, stable] if swap_before_error else [])
    assert upstream == stable
    record = load_record(tmp_path / "record.json")
    expected_events = ["promoted", "rolled_back"] if swap_before_error else []
    assert [event["state"] for event in record["cutover_events"]] == expected_events
    proof = record["gain_verify"]
    assert proof["verdict"] == "inconclusive"
    assert proof["reason"] == "promote_error:CutoverError"
    assert proof["verify_window"] is None and proof["rollback_error"] is None
    assert proof["restart_count"] == len(swaps)

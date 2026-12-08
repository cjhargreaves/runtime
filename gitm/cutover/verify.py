"""Customer-side one-shot gain verifier.

Baseline window → ENG-100 promote → verify window. Compare only when ENG-98
says traffic is similar. The caller supplies the objective, measurement and
minimum relative effect. Restart and rollback use :mod:`gitm.cutover.switch`.
"""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gitm.cutover.record import mutate_record, new_run_record, set_gain_verify
from gitm.cutover.switch import CutoverError, admin_call, promote, rollback
from gitm.traffic.shift import (
    NOT_ENOUGH,
    NOT_SIMILAR,
    SIMILAR,
    PairDistance,
    ShiftConfig,
    TrafficProfile,
    pair_distance,
)

MeasureFn = Callable[[], "GainWindow"]
ProfileFn = Callable[["GainWindow"], TrafficProfile]
CombineFn = Callable[[list["GainWindow"]], "GainWindow"]
SwapFn = Callable[..., dict[str, Any]]


@dataclass
class GainWindow:
    """One serving window measured against the caller's objective."""

    value: float
    span_s: float
    requests: int = 0
    metrics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "value": self.value,
            "span_s": self.span_s,
            "requests": self.requests,
        }
        if self.metrics:
            out["metrics"] = dict(self.metrics)
        return out


def combine_gain_windows(windows: list[GainWindow]) -> GainWindow:
    """Combine windows for a rate objective, weighted by duration."""
    if not windows:
        raise ValueError("combine_gain_windows requires at least one window")
    if len(windows) == 1:
        return windows[0]
    total = sum(w.value * w.span_s for w in windows)
    span = sum(w.span_s for w in windows)
    return GainWindow(
        value=(total / span) if span > 0 else 0.0,
        span_s=span,
        requests=sum(w.requests for w in windows),
        metrics={"combined_windows": len(windows)},
    )


@dataclass(frozen=True)
class VerifyResult:
    verdict: str
    reason: str
    gain: float | None
    threshold: float
    objective: str
    confidence: None
    restart_count: int
    stall_seconds: float
    baseline_window: GainWindow
    verify_window: GainWindow
    traffic: dict[str, Any]
    record: dict[str, Any]


def decide_verdict(
    *, gain: float, threshold: float, traffic: PairDistance,
) -> tuple[str, str]:
    if traffic.verdict == NOT_ENOUGH:
        return "inconclusive", "not_enough_requests"
    if traffic.verdict == NOT_SIMILAR:
        return "inconclusive", "traffic_not_similar"
    if traffic.verdict != SIMILAR:
        return "inconclusive", f"traffic_{traffic.verdict}"
    if gain > threshold:
        return "keep", "gain"
    if gain < -threshold:
        return "rollback", "loss"
    return "rollback", "no_gain"


def _compare_traffic(
    baseline: TrafficProfile, window: TrafficProfile, *, cutoff: float, config: ShiftConfig,
) -> tuple[PairDistance | None, dict[str, Any]]:
    if baseline.requests == 0 or window.requests == 0:
        return None, {
            "traffic_distance": None,
            "traffic_distance_axis": None,
            "traffic_noise_floor": None,
            "traffic_cutoff": cutoff,
            "traffic_verdict": NOT_ENOUGH,
            "traffic_requests_baseline": baseline.requests,
            "traffic_requests_window": window.requests,
        }
    comparison = pair_distance(baseline, window, cutoff=cutoff, config=config)
    return comparison, comparison.ledger_fields()


def verify_gain(
    *,
    admin_socket: Path | str,
    stable_url: str,
    canary_url: str,
    node_health_window: Path | str,
    run_record_path: Path | str,
    measure_window: MeasureFn,
    traffic_profile: ProfileFn,
    objective: str,
    threshold: float,
    combine_windows: CombineFn | None = None,
    max_verify_extends: int = 1,
    traffic_cutoff: float = 0.25,
    shift_config: ShiftConfig | None = None,
    drain_timeout_s: float = 120.0,
    run_id: str | None = None,
    baseline_config: dict[str, Any] | None = None,
    candidate_config: dict[str, Any] | None = None,
    promote_fn: SwapFn | None = None,
    rollback_fn: SwapFn | None = None,
) -> VerifyResult:
    """One baseline, one promote, one verify — keep, roll back, or inconclusive.

    ``traffic_profile`` is required: callers build a real ENG-98 profile (e.g.
    ``TrafficProfile.from_trace``). Do not invent length histograms here.
    ``objective`` names the higher-is-better score returned by ``measure_window``.
    ``threshold`` is a minimum fractional change (0.02 means 2%). A caller
    can opt into extensions by supplying an objective-aware ``combine_windows``.
    Same-URL restart callbacks must restore the baseline if promotion raises.
    """
    if not objective.strip():
        raise ValueError("objective must name the measured score")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    do_promote = promote_fn or promote
    do_rollback = rollback_fn or rollback
    rid = run_id or f"gain-verify-{uuid.uuid4().hex[:12]}"
    out = Path(run_record_path)
    base_cfg = baseline_config or {"url": stable_url}
    cand_cfg = candidate_config or {"url": canary_url}

    def _ensure(existing: dict[str, Any] | None) -> dict[str, Any]:
        return existing or new_run_record(
            run_id=rid, baseline_config=base_cfg, candidate_config=cand_cfg,
        )

    mutate_record(out, _ensure)

    baseline = measure_window()
    if not math.isfinite(baseline.value) or baseline.value <= 0:
        raise ValueError("baseline objective value must be finite and positive")

    restart_count = 0
    stall_seconds = 0.0
    promoted = False
    cfg = shift_config or ShiftConfig()
    verify_windows: list[GainWindow] = []
    verify: GainWindow | None = None
    traffic: dict[str, Any] | None = None
    extends = 0
    rollback_status = "not_attempted"

    def _restore_baseline(reason: str, cause: str) -> None:
        nonlocal restart_count, rollback_status
        rollback_status = "failed"
        do_rollback(
            admin_socket=admin_socket, stable_url=stable_url,
            node_health_window=node_health_window, run_record_path=out,
            reason=f"gain_verify:{reason}", drain_timeout_s=drain_timeout_s,
            cause=cause, run_id=rid, baseline_config=base_cfg, candidate_config=cand_cfg,
        )
        restart_count += 1
        rollback_status = "succeeded"

    def _save_decision(
        verdict: str, reason: str, gain: float | None, *,
        error: Exception | None = None, rollback_error: Exception | None = None,
    ) -> dict[str, Any]:
        payload = {
            "baseline_window": baseline.to_dict(),
            "verify_window": verify.to_dict() if verify is not None else None,
            "verdict": verdict,
            "reason": reason,
            "objective": objective,
            "confidence": None,
            "gain": gain,
            "threshold": threshold,
            "restart_count": restart_count,
            "stall_seconds": stall_seconds,
            "traffic": traffic,
            "verify_extends": extends,
            "rollback_status": rollback_status,
            "rollback_error": str(rollback_error)[:500] if rollback_error is not None else None,
        }
        if error is not None:
            payload["error"] = str(error)[:500]
        return mutate_record(out, lambda existing: set_gain_verify(_ensure(existing), payload))

    t0 = time.monotonic()
    try:
        do_promote(
            admin_socket=admin_socket, canary_url=canary_url,
            node_health_window=node_health_window, run_record_path=out,
            drain_timeout_s=drain_timeout_s, cause="gain_verify promote",
            run_id=rid, baseline_config=base_cfg, candidate_config=cand_cfg,
        )
        promoted = True
        stall_seconds += time.monotonic() - t0
        restart_count += 1

        verify = measure_window()
        verify_windows.append(verify)
        base_prof = traffic_profile(baseline)
        comparison, traffic = _compare_traffic(
            base_prof, traffic_profile(verify), cutoff=traffic_cutoff, config=cfg,
        )
        while (combine_windows is not None and traffic["traffic_verdict"] == NOT_ENOUGH
               and extends < max_verify_extends):
            verify_windows.append(measure_window())
            verify = combine_windows(verify_windows)
            comparison, traffic = _compare_traffic(
                base_prof, traffic_profile(verify), cutoff=traffic_cutoff, config=cfg,
            )
            extends += 1

        if comparison is None:
            gain = None
            verdict, reason = "inconclusive", NOT_ENOUGH
        else:
            if not math.isfinite(verify.value) or verify.value < 0:
                raise ValueError("verify objective value must be finite and nonnegative")
            gain = verify.value / baseline.value - 1.0
            verdict, reason = decide_verdict(gain=gain, threshold=threshold, traffic=comparison)
    except Exception as exc:
        phase = "post_promote" if promoted else "promote"
        err_reason = f"{phase}_error:{type(exc).__name__}"
        if not promoted:
            stall_seconds += time.monotonic() - t0
        t0 = time.monotonic()
        rb_err: Exception | None = None
        try:
            restore = promoted
            if not promoted and stable_url.rstrip("/") != canary_url.rstrip("/"):
                state = admin_call(admin_socket, "GET", "/admin/state", timeout=5.0)
                upstream = state["upstream"].rstrip("/")
                restore = upstream == canary_url.rstrip("/")
                if restore:
                    restart_count += 1
                elif upstream != stable_url.rstrip("/"):
                    raise CutoverError(f"unexpected proxy upstream after failed promote: {upstream}")
            # Same-URL restart callbacks own recovery if their promotion raises.
            if restore:
                _restore_baseline(err_reason, "failed_verdict" if promoted else "failed_promote")
        except Exception as rollback_exc:  # noqa: BLE001
            rb_err = rollback_exc
        stall_seconds += time.monotonic() - t0
        _save_decision("inconclusive", err_reason, None, error=exc, rollback_error=rb_err)
        if rb_err is not None:
            raise RuntimeError(
                f"{exc}; rollback recovery also failed: {rb_err}"
            ) from exc
        raise

    if verdict != "keep":
        t0 = time.monotonic()
        try:
            _restore_baseline(reason, "no_gain" if reason == "no_gain" else "failed_verdict")
        except Exception as exc:
            stall_seconds += time.monotonic() - t0
            _save_decision(verdict, reason, gain, rollback_error=exc)
            raise
        stall_seconds += time.monotonic() - t0

    record = _save_decision(verdict, reason, gain)
    return VerifyResult(
        verdict=verdict, reason=reason, gain=gain, threshold=threshold,
        objective=objective, confidence=None, restart_count=restart_count,
        stall_seconds=stall_seconds,
        baseline_window=baseline, verify_window=verify,
        traffic=dict(traffic), record=record,
    )

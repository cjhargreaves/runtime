#!/usr/bin/env python3
"""CPU smoke cases for the gain verifier using scripted objective values."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

# Allow running from a checkout without install.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gitm.cutover.record import load_record  # noqa: E402
from gitm.cutover.switch import write_healthy_window_stub  # noqa: E402
from gitm.cutover.verify import GainWindow, verify_gain  # noqa: E402
from gitm.traffic.shift import N_BINS, ShiftConfig, TrafficProfile  # noqa: E402

DEFAULT_CASES: list[dict[str, Any]] = [
    {
        "name": "known_gain",
        "stable_config": {"max_num_seqs": 64},
        "canary_config": {"max_num_seqs": "default"},
        "expect_verdict": "keep",
        "expect_reason": "gain",
        "scripted_values": [100.0, 115.0],
    },
    {
        "name": "equal",
        "stable_config": {"max_num_seqs": "default"},
        "canary_config": {"max_num_seqs": "default"},
        "expect_verdict": "rollback",
        "expect_reason": "no_gain",
        "scripted_values": [100.0, 100.2],
    },
    {
        "name": "known_loss",
        "stable_config": {"max_num_seqs": "default"},
        "canary_config": {"max_num_seqs": 64},
        "expect_verdict": "rollback",
        "expect_reason": "loss",
        "scripted_values": [100.0, 85.0],
    },
]


def _scripted_measure(values: list[float], *, requests: int = 200):
    vals = list(values)
    state = {"n": 0}

    def measure() -> GainWindow:
        idx = min(state["n"], len(vals) - 1)
        state["n"] += 1
        return GainWindow(value=vals[idx], span_s=10.0, requests=requests)

    return measure


def _stub_traffic_profile(w: GainWindow) -> TrafficProfile:
    """Same-shape stub profiles so ENG-98 is not the thing under test here."""
    n = max(w.requests, 200)
    mid = N_BINS // 2
    hist = tuple(n if i == mid else 0 for i in range(N_BINS))
    return TrafficProfile(
        requests=n, span_s=w.span_s if w.span_s > 0 else 10.0,
        input_hist=hist, output_hist=hist, dispersion=1.0,
    )


def _fake_swap(state: str):
    def fn(**kwargs: Any) -> dict[str, Any]:
        from gitm.cutover.record import append_cutover_event, mutate_record, new_run_record

        path = Path(kwargs["run_record_path"])

        def mut(existing):
            rec = existing or new_run_record(run_id=kwargs.get("run_id") or "case")
            return append_cutover_event(
                rec, state=state, node_healthy_for_window=True, drained=True,
                from_url=str(kwargs.get("stable_url") or kwargs.get("canary_url") or "http://a"),
                to_url=str(kwargs.get("canary_url") or kwargs.get("stable_url") or "http://b"),
                cause=kwargs.get("cause", ""), reason=kwargs.get("reason", ""),
                health_before=True,
            )

        record = mutate_record(path, mut)
        return {
            "swap": {"drained": True, "from": "http://a", "to": "http://b"},
            "record": record,
        }

    return fn


def _assert_record(path: Path, *, expect_verdict: str, expect_reason: str) -> dict[str, Any]:
    rec = load_record(path)
    gv = rec.get("gain_verify")
    if not isinstance(gv, dict):
        raise AssertionError(f"{path}: missing gain_verify")
    for key in (
        "baseline_window", "verify_window", "verdict", "restart_count", "stall_seconds",
    ):
        if key not in gv:
            raise AssertionError(f"{path}: gain_verify missing {key}")
    if gv["verdict"] != expect_verdict:
        raise AssertionError(
            f"{path}: verdict {gv['verdict']!r} != {expect_verdict!r}"
        )
    if gv.get("reason") != expect_reason:
        raise AssertionError(
            f"{path}: reason {gv.get('reason')!r} != {expect_reason!r}"
        )
    if expect_verdict == "keep" and gv["restart_count"] != 1:
        raise AssertionError(f"{path}: keep should have restart_count=1")
    if expect_verdict in {"rollback", "inconclusive"} and gv["restart_count"] != 2:
        raise AssertionError(f"{path}: {expect_verdict} should have restart_count=2")
    if gv["stall_seconds"] < 0:
        raise AssertionError(f"{path}: stall_seconds < 0")
    return gv


def run_stub_cases(
    cases: list[dict[str, Any]],
    *,
    out_dir: Path,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    health = write_healthy_window_stub(out_dir / "node_health_window.json", healthy=True)
    results = []
    for case in cases:
        name = case["name"]
        record_path = out_dir / f"{name}_record.json"
        measure = _scripted_measure(list(case["scripted_values"]))
        result = verify_gain(
            admin_socket=out_dir / "unused.sock",
            stable_url="http://127.0.0.1:8001",
            canary_url="http://127.0.0.1:8002",
            node_health_window=health,
            run_record_path=record_path,
            measure_window=measure,
            traffic_profile=_stub_traffic_profile,
            objective="scripted_score",
            threshold=0.01,
            shift_config=ShiftConfig(min_requests=50, null_draws=50),
            baseline_config=dict(case.get("stable_config") or {}),
            candidate_config=dict(case.get("canary_config") or {}),
            promote_fn=_fake_swap("promoted"),
            rollback_fn=_fake_swap("rolled_back"),
            run_id=f"gain-verify-{name}",
        )
        gv = _assert_record(
            record_path,
            expect_verdict=case["expect_verdict"],
            expect_reason=case["expect_reason"],
        )
        results.append({
            "name": name,
            "verdict": result.verdict,
            "reason": result.reason,
            "gain": result.gain,
            "restart_count": result.restart_count,
            "stall_seconds": result.stall_seconds,
            "record": str(record_path),
            "gain_verify": gv,
        })
        gain = f"{result.gain:+.3%}" if result.gain is not None else "unavailable"
        print(f"PASS {name}: verdict={result.verdict} reason={result.reason} "
              f"gain={gain} restarts={result.restart_count}")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=Path, default=None,
                    help="JSON list of cases (defaults to built-in three)")
    ap.add_argument("--out-dir", type=Path, default=None)
    a = ap.parse_args(argv)

    if a.cases is not None:
        cases = json.loads(a.cases.read_text(encoding="utf-8"))
    else:
        cases = DEFAULT_CASES

    out_dir = a.out_dir or Path(tempfile.mkdtemp(prefix="gain-verify-"))
    results = run_stub_cases(cases, out_dir=out_dir)
    summary = out_dir / "summary.json"
    summary.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

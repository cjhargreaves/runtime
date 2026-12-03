"""ENG-72-shaped run record for cutover promote / rollback events."""

from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA = "gitm.run-record.v1"
_VALID_STATES = frozenset({"promoted", "rolled_back", "canary", "proposed", "baseline",
                           "invalid", "inconclusive"})


def new_run_record(
    *,
    run_id: str,
    canary_instance: str = "canary",
    control_instances: list[str] | None = None,
    baseline_config: dict[str, Any] | None = None,
    candidate_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Empty cutover run record — no fabricated loop verdicts."""
    return {
        "schema": SCHEMA,
        "run_id": run_id,
        "canary_instance": canary_instance,
        "control_instances": list(control_instances or ["stable"]),
        "baseline_config": dict(baseline_config or {}),
        "candidate_config": dict(candidate_config or {}),
        "state": "canary",
        "node_healthy_for_window": None,
        "cutover_events": [],
        "gain_verify": None,
    }


def set_gain_verify(record: dict[str, Any], gain_verify: dict[str, Any]) -> dict[str, Any]:
    """Attach the one-shot gain-verifier payload without touching cutover_events."""
    out = dict(record)
    out["gain_verify"] = dict(gain_verify)
    # After a rollback error, only the cutover events establish the traffic state.
    if gain_verify.get("rollback_error") is not None:
        return out
    verdict = gain_verify.get("verdict")
    if verdict == "inconclusive":
        out["state"] = "inconclusive"
    elif verdict == "keep":
        out["state"] = "promoted"
    elif verdict == "rollback":
        out["state"] = "rolled_back"
    return out


def append_cutover_event(
    record: dict[str, Any],
    *,
    state: str,
    node_healthy_for_window: bool,
    drained: bool,
    from_url: str,
    to_url: str,
    cause: str = "",
    reason: str = "",
    still_inflight: int = 0,
    health_before: bool | None = None,
) -> dict[str, Any]:
    """Set terminal ``state`` and append one cutover evidence event."""
    if state not in _VALID_STATES:
        raise ValueError(f"state must be one of {sorted(_VALID_STATES)}, got {state!r}")
    out = dict(record)
    events = list(out.get("cutover_events") or [])
    events.append({
        "t": time.time(),
        "state": state,
        "drained": drained,
        "still_inflight": still_inflight,
        "from_url": from_url,
        "to_url": to_url,
        "cause": cause,
        "reason": reason,
        "health_before": health_before,
        "node_healthy_for_window": node_healthy_for_window,
    })
    out["cutover_events"] = events
    out["state"] = state
    out["node_healthy_for_window"] = node_healthy_for_window
    return out


def load_record(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{p} is not a JSON object")
    return data


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Take an exclusive cross-process lock on a sidecar for path."""
    lock_path = Path(str(path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def _write_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def save_record(path: Path | str, record: dict[str, Any]) -> None:
    p = Path(path)
    with file_lock(p):
        _write_record(p, record)


def mutate_record(
    path: Path | str,
    mutator: Callable[[dict[str, Any] | None], dict[str, Any]],
) -> dict[str, Any]:
    """Load (or None), mutate, and save under one cross-process lock."""
    p = Path(path)
    with file_lock(p):
        current = load_record(p) if p.exists() else None
        updated = mutator(current)
        _write_record(p, updated)
        return updated

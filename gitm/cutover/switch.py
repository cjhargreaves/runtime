"""Promote / rollback over the cutover proxy admin socket."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from gitm.cutover.record import (
    append_cutover_event,
    file_lock,
    mutate_record,
    new_run_record,
)
from gitm.optimizer.qualify_run import node_health_window_ok


class CutoverError(RuntimeError):
    """Promote or rollback refused or failed to drain."""


def admin_call(
    admin_socket: Path | str,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    *,
    timeout: float = 200.0,
) -> Any:
    """HTTP over a unix domain socket to the proxy admin app."""
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover
        raise CutoverError(
            "cutover needs httpx; pip install 'gitm-labs[cutover]'"
        ) from exc

    sock = Path(admin_socket)
    transport = httpx.HTTPTransport(uds=str(sock))
    with httpx.Client(transport=transport, base_url="http://proxy", timeout=timeout) as client:
        if method.upper() == "GET":
            r = client.get(path)
        else:
            r = client.request(method.upper(), path, json=body or {})
        r.raise_for_status()
        if not r.content:
            return None
        return r.json()


def _persist_event(
    out: Path,
    *,
    state: str,
    swap: dict[str, Any],
    drained: bool,
    health_before: bool,
    cause: str,
    reason: str = "",
    run_id: str | None,
    baseline_config: dict[str, Any] | None,
    candidate_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Append the swap outcome under lock, including a failed drain."""

    def mutator(existing: dict[str, Any] | None) -> dict[str, Any]:
        record = existing or new_run_record(
            run_id=run_id or f"cutover-{uuid.uuid4().hex[:12]}",
            baseline_config=baseline_config,
            candidate_config=candidate_config,
        )
        return append_cutover_event(
            record,
            state=state,
            node_healthy_for_window=health_before,
            drained=drained,
            from_url=str(swap["from"]),
            to_url=str(swap["to"]),
            cause=cause,
            reason=reason,
            still_inflight=int(swap.get("still_inflight") or 0),
            health_before=health_before,
        )

    return mutate_record(out, mutator)


def _switch(
    *,
    action: str,
    state: str,
    admin_socket: Path | str,
    destination_url: str,
    node_health_window: Path | str,
    run_record_path: Path | str,
    drain_timeout_s: float,
    cause: str,
    reason: str = "",
    run_id: str | None,
    baseline_config: dict[str, Any] | None,
    candidate_config: dict[str, Any] | None,
    destination_timeout_s: float,
) -> dict[str, Any]:
    window = Path(node_health_window)
    # Each proxy has one switch at a time, including the drain and record write.
    with file_lock(Path(admin_socket).resolve()):
        health_before = node_health_window_ok(window)
        if action == "promote" and not health_before:
            raise CutoverError(f"ENG-81 node health not healthy (before promote): {window}")
        wait_url_healthy(destination_url, timeout_s=destination_timeout_s)
        swap = admin_call(
            admin_socket, "POST", "/admin/upstream",
            {"url": destination_url, "drain_timeout_s": drain_timeout_s},
            timeout=drain_timeout_s + 30.0,
        )
        drained = bool(swap.get("drained"))
        # Traffic already moved — persist the real outcome before reporting failure.
        record = _persist_event(
            Path(run_record_path),
            state=state,
            swap=swap,
            drained=drained,
            health_before=health_before,
            cause=cause,
            reason=reason,
            run_id=run_id,
            baseline_config=baseline_config,
            candidate_config=candidate_config,
        )
        if not drained:
            raise CutoverError(
                f"{action} drain failed: still_inflight={swap.get('still_inflight')} "
                f"from={swap.get('from')} to={swap.get('to')}"
            )
        return {"swap": swap, "record": record}


def promote(
    *,
    admin_socket: Path | str,
    canary_url: str,
    node_health_window: Path | str,
    run_record_path: Path | str,
    drain_timeout_s: float = 120.0,
    cause: str = "promote",
    run_id: str | None = None,
    baseline_config: dict[str, Any] | None = None,
    candidate_config: dict[str, Any] | None = None,
    destination_timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Flip proxy upstream to ``canary_url`` after ENG-81 healthy checks."""
    return _switch(
        action="promote",
        state="promoted",
        admin_socket=admin_socket,
        destination_url=canary_url,
        node_health_window=node_health_window,
        run_record_path=run_record_path,
        drain_timeout_s=drain_timeout_s,
        cause=cause,
        run_id=run_id,
        baseline_config=baseline_config,
        candidate_config=candidate_config,
        destination_timeout_s=destination_timeout_s,
    )


def rollback(
    *,
    admin_socket: Path | str,
    stable_url: str,
    node_health_window: Path | str,
    run_record_path: Path | str,
    reason: str,
    drain_timeout_s: float = 120.0,
    cause: str = "failed_verdict",
    run_id: str | None = None,
    baseline_config: dict[str, Any] | None = None,
    candidate_config: dict[str, Any] | None = None,
    destination_timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Flip proxy upstream back to ``stable_url`` after a failed verdict."""
    return _switch(
        action="rollback",
        state="rolled_back",
        admin_socket=admin_socket,
        destination_url=stable_url,
        node_health_window=node_health_window,
        run_record_path=run_record_path,
        drain_timeout_s=drain_timeout_s,
        cause=cause,
        reason=reason,
        run_id=run_id,
        baseline_config=baseline_config,
        candidate_config=candidate_config,
        destination_timeout_s=destination_timeout_s,
    )


def wait_url_healthy(url: str, *, timeout_s: float = 60.0) -> None:
    """Poll ``GET {url}/health`` until 2xx or timeout."""
    base = url.rstrip("/")
    deadline = time.time() + timeout_s
    last: Exception | None = None
    while time.time() < deadline:
        try:
            with urlopen(Request(base + "/health", method="GET"), timeout=5) as r:
                if 200 <= getattr(r, "status", 200) < 300:
                    return
        except (URLError, OSError) as exc:
            last = exc
        time.sleep(0.25)
    raise CutoverError(f"upstream not healthy within {timeout_s:.0f}s: {base} ({last})")


def run_demo(
    *,
    admin_socket: Path | str,
    canary_url: str,
    stable_url: str,
    node_health_window: Path | str,
    run_record_path: Path | str,
    drain_timeout_s: float = 120.0,
    fail_reason: str = "failed_verdict:demo",
    run_id: str | None = None,
    destination_timeout_s: float = 60.0,
) -> dict[str, Any]:
    """One promote then one forced-failed-verdict rollback (ticket pass harness)."""
    promoted = promote(
        admin_socket=admin_socket,
        canary_url=canary_url,
        node_health_window=node_health_window,
        run_record_path=run_record_path,
        drain_timeout_s=drain_timeout_s,
        cause="demo promote",
        run_id=run_id,
        baseline_config={"url": stable_url},
        candidate_config={"url": canary_url},
        destination_timeout_s=destination_timeout_s,
    )
    rolled = rollback(
        admin_socket=admin_socket,
        stable_url=stable_url,
        node_health_window=node_health_window,
        run_record_path=run_record_path,
        reason=fail_reason,
        drain_timeout_s=drain_timeout_s,
        cause="failed_verdict",
        run_id=run_id,
        destination_timeout_s=destination_timeout_s,
    )
    record = rolled["record"]
    states = [e["state"] for e in record.get("cutover_events") or []]
    if "promoted" not in states or "rolled_back" not in states:
        raise CutoverError(f"demo run record missing both states: {states}")
    if not all(e.get("drained") for e in record["cutover_events"]):
        raise CutoverError("demo run record has a non-drained cutover event")
    return {"promote": promoted["swap"], "rollback": rolled["swap"], "record": record}


def write_healthy_window_stub(path: Path | str, *, healthy: bool = True) -> Path:
    """Test/ops helper: write a minimal ENG-81 window row."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "healthy": healthy,
        "failed_signals": [] if healthy else ["stub"],
        "node": "stub",
        "job_id": "stub",
    }) + "\n", encoding="utf-8")
    return p

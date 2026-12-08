"""The gap stage: the chip's ceiling for this endpoint, and how far below it the endpoint runs.

The analysis is ENG-238's (:mod:`gitm.telemetry.gap`). This module only gives it what it
reads, from the offline config, and turns its answer into a stage result:

* a run record: this run's ID, the target as ``baseline_config``, and ``target.chip``
  and ``target.gpus`` as ``gitm.gpu``;
* the collector windows on ``telemetry.node`` that lie wholly inside ``telemetry.window``;
* the manifests listed under ``gap.ceilings``.

It writes ``gap/gap.md`` (the page), ``gap/gap.json`` (the numbers) and
``gap/telemetry.json`` (the snapshot, so the page can be rebuilt with
``python -m gitm.telemetry.gap --telemetry``).

    skipped   no telemetry section: there are no windows to measure
    blocked   an SGLang target (the analysis reads vLLM's metric names, ENG-244), no
              manifest given, or no given manifest matches this config, chip and GPU count
    failed    the collector could not be read, or the windows are for another endpoint
    ok        a page was written

A ceiling matches on the config hash, so :func:`baseline_config` is the one place that
turns a target into the config a manifest has to be derived for. The calibration
manifests in the repo name a sequential test workload in their config, so by design they
match only those test runs, not a customer's window.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gitm.offline.config import OfflineConfig, Target, parse_window
from gitm.offline.stages import OK, StageResult, blocked, skipped
from gitm.telemetry import gap as analysis
from gitm.telemetry.calibration import ceilings_from_manifest

OWNER = "Nicholas"
ISSUE = "ENG-238"
SGLANG_ISSUE = "ENG-244"

Fetch = Callable[[str, str], dict[str, Any]]


def baseline_config(target: Target, ceiling_traffic: str | None = None) -> dict[str, Any]:
    """The target, and the ceiling's traffic if given, as the config a ceiling manifest
    is matched on."""
    kwargs: dict[str, Any] = {"tensor_parallel_size": target.gpus} if target.engine == "vllm" else {}
    config = {"model": target.model, "hf_revision": target.revision, "engine": target.engine,
              "engine_version": target.version, "engine_kwargs": kwargs | dict(target.launch_args)}
    if ceiling_traffic:
        config["traffic"] = ceiling_traffic
    return config


def record(cfg: OfflineConfig, run_id: str) -> dict[str, Any]:
    t = cfg.target
    return {"run_id": run_id, "state": "baseline",
            "baseline_config": baseline_config(t, cfg.gap.ceiling_traffic),
            "window_ids": [], "gitm.gpu": {"name": t.chip, "count": t.gpus}}


def run(cfg: OfflineConfig, run_id: str, run_dir: Path, *,
        fetch: Fetch | None = None) -> StageResult:
    tel, target = cfg.telemetry, cfg.target
    inputs: dict[str, Any] = {"telemetry": tel.model_dump() if tel else None,
                              "ceilings": list(cfg.gap.ceilings)}
    if target.engine == "sglang":
        return blocked("gap", owner=OWNER, issue=SGLANG_ISSUE, inputs=inputs, note=(
            "the gap analysis reads vLLM's metric names; reading SGLang's is ENG-244"))
    if tel is None:
        return skipped("gap", needs="a collector window (telemetry)",
                       why="the config gives a trace only")
    if not cfg.gap.ceilings:
        return blocked("gap", owner=OWNER, issue=ISSUE, inputs=inputs, note=(
            f"no ceiling manifest given (gap.ceilings). The planner has to derive one for "
            f"{target.model} on {target.gpus}x {target.chip} with this config"))

    rec = record(cfg, run_id)
    start, end = parse_window(tel.window)
    span = analysis.Span(tel.node, start, end)
    sql = analysis.snapshot_sql(run_id, (), span)
    snapshot = (fetch or analysis.fetch_snapshot)(tel.collector, sql)

    out = run_dir / "gap"
    out.mkdir(parents=True, exist_ok=True)
    (out / "telemetry.json").write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    ceilings = [c for p in cfg.gap.ceilings
                for c in ceilings_from_manifest(json.loads(Path(p).read_text(encoding="utf-8")))]
    try:
        a = analysis.analyze(rec, snapshot, ceilings)
    except LookupError as exc:  # no manifest for this config, chip and GPU count
        return blocked("gap", owner=OWNER, issue=ISSUE, inputs=inputs, note=str(exc))

    (out / "gap.md").write_text(analysis.render_page(a), encoding="utf-8")
    numbers = analysis._jsonable(a)
    (out / "gap.json").write_text(json.dumps(numbers, indent=2), encoding="utf-8")
    return StageResult("gap", OK, inputs=inputs, outputs={
        "page": str(out / "gap.md"), "json": str(out / "gap.json"),
        "telemetry": str(out / "telemetry.json"),
        "gap": a.gap, "headroom": a.headroom, "dominant": a.dominant.phase,
    }, note=f"{len(snapshot.get('windows') or [])} window(s); gap {a.gap:.0%}, "
            f"mostly {a.dominant.phase}")

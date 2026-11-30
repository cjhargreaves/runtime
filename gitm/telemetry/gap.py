"""Gap analysis (ENG-238): one endpoint's derived ceiling against what the collector saw.

    python -m gitm.telemetry.gap RECORD --ceilings MANIFEST --db "$DATABASE_URL" -o gap.md

RECORD is the run's ``record.json`` (ENG-72): its run_id, ``baseline_config``, ``gitm.gpu``
and, when the loop wrote them, ``window_ids``. Without window ids the windows are joined by
time: the collector's windows on the run's node that fall inside the ``started_at`` and
``finished_at`` of the ``inputs.json`` beside the record. MANIFEST is a planner ceiling manifest in the
calibration format (``deploy/collector/calibration/``). Ceilings are read, never computed
here, and a ceiling only applies to the same config hash on the same chip and GPU count;
with no match the command fails rather than print a page with no ceiling.

The measured side is only what the collector stored: per-window counter deltas (prompt and
generated tokens, prefix-cache hits) over the windows' wall time, and DCGM activity gauges
for context. ``--db`` reads them with ``psql``; ``--save-telemetry`` keeps that snapshot so
the page can be rebuilt with ``--telemetry FILE`` and no database.

Measured rates are wall rates. Prefill and decode share the GPU, so each phase's rate is
its tokens over the whole window, and ``measured / ceiling`` is the share of the wall time
that phase's tokens would need at its ceiling. The shares add: their sum is the time the
same tokens need at the ceiling, as a fraction of the time they took.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from gitm.telemetry.calibration import (
    CalibrationRow,
    Ceiling,
    ceilings_from_manifest,
    config_hash,
    find_ceiling,
    insert_sql,
    vendor_of,
)

TOKENS = "gen_ai.client.token.usage"
BY_SOURCE = "vllm.prompt_tokens_by_source"
CACHE_HITS = "vllm.prefix_cache_hits"
REQUESTS = "gen_ai.server.request.count"
PREEMPTIONS = "vllm.num_preemptions"
#: Busy time: a tick with a request running. The ceiling is a busy-time rate (ENG-104), so
#: idle time is missing demand, not gap, and stays out of it.
RUNNING = "vllm.num_requests_running"
#: DCGM profiling gauges, 0..1, reported as context. They are whole-window, not per phase.
ACTIVITY = {
    "nvidia.tensor_pipe_active": "Tensor pipe active",
    "nvidia.dram_active": "DRAM active",
    "nvidia.sm_active": "SM active",
    "nvidia.gr_engine_active": "Graphics engine active",
}
STATE = {"hw.gpu.power": "Power (W)", "nvidia.sm_clock": "SM clock (MHz)"}
KEYS = (TOKENS, BY_SOURCE, CACHE_HITS, REQUESTS, PREEMPTIONS, *ACTIVITY, *STATE)
PHASES = ("prefill", "decode")
_NODE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]*$")
_UUID = re.compile(r"^[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}$")


def _lit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@dataclass(frozen=True)
class Span:
    """A run's host and its start and finish: the timestamp join, for a run whose record
    carries no window ids (the ENG-95 harness writes ``window_ids: []``)."""

    node: str
    start: datetime
    end: datetime

    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any]) -> Span | None:
        node, start, end = inputs.get("node"), inputs.get("started_at"), inputs.get("finished_at")
        if not (node and start and end):
            return None
        if not _NODE.match(node):
            raise ValueError(f"node {node!r} is not a host name")
        span = cls(node, _utc(start), _utc(end))
        if span.end <= span.start:
            raise ValueError(f"the run finished ({end}) before it started ({start})")
        return span


def _utc(ts: str) -> datetime:
    t = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError(f"{ts!r} has no time zone")
    return t.astimezone(timezone.utc)


def snapshot_sql(run_id: str, window_ids: Sequence[str] = (), span: Span | None = None) -> str:
    """One query, one JSON object: the run's windows and its metric rows, grouped per window.

    Rows are grouped by (window, key, device, attributes): a counter or histogram has one
    row per window, so ``value`` is its delta; a gauge has one per tick, so ``value / n`` is
    its mean. Grouping keeps the snapshot small enough to save next to the page.

    ``busy`` is per window, not per series: a scrape counts as busy if any engine's
    running-requests gauge was above zero at it. vLLM can report one gauge per engine,
    and the token counters cover all of them.
    """
    for w in window_ids:
        if not _UUID.match(w):
            raise ValueError(f"window id {w!r} is not a uuid")
    if window_ids:
        where, selected = f"window_id = ANY(ARRAY[{', '.join(map(_lit, window_ids))}]::uuid[])", "window_ids"
    elif span is not None:
        # Whole windows inside the run only: one that straddles its start or finish holds
        # someone else's traffic, or none.
        # A qualified node (COLLECTOR_HOST=gm1.example) is compared whole; a short one
        # matches a collector that wrote the qualified name.
        host = "host_name" if "." in span.node else "split_part(host_name, '.', 1)"
        where = (f"{host} = {_lit(span.node)} "
                 f"AND window_start >= {_lit(span.start.isoformat())}::timestamptz "
                 f"AND window_end <= {_lit(span.end.isoformat())}::timestamptz")
        selected = "time"
    else:
        where, selected = f"run_id = {_lit(run_id)}", "run_id"
    keys = ", ".join(map(_lit, KEYS))
    return f"""WITH w AS (
  SELECT window_id, host_name, model_name, engine_name, engine_version,
         window_start, window_end, extract(epoch FROM window_end - window_start) AS seconds,
         ticks_expected, ticks_taken, scrape_failures
  FROM windows WHERE {where}
), m AS (
  SELECT m.window_id, m.key, m.device_id, m.attributes,
         sum(m.value) AS value, sum(m.sample_count) AS sample_count, count(*) AS n
  FROM metrics m JOIN w USING (window_id)
  WHERE m.key IN ({keys})
  GROUP BY m.window_id, m.key, m.device_id, m.attributes
), b AS (
  SELECT m.window_id, count(DISTINCT m.sample_ts) AS n,
         count(DISTINCT m.sample_ts) FILTER (WHERE m.value > 0) AS busy_n
  FROM metrics m JOIN w USING (window_id)
  WHERE m.key = {_lit(RUNNING)}
  GROUP BY m.window_id
)
SELECT json_build_object(
  'run_id', {_lit(run_id)}, 'selected_by', {_lit(selected)},
  'windows', (SELECT coalesce(json_agg(w ORDER BY window_start), '[]'::json) FROM w),
  'metrics', (SELECT coalesce(json_agg(m), '[]'::json) FROM m),
  'busy', (SELECT coalesce(json_agg(b), '[]'::json) FROM b));"""


def fetch_snapshot(db_url: str, sql: str) -> dict[str, Any]:
    """Run the snapshot query with psql. A failure is reported without the URL, which can
    hold a password, so it stays out of job logs."""
    try:
        out = subprocess.run(
            ["psql", db_url, "-X", "-A", "-t", "-q", "-v", "ON_ERROR_STOP=1", "-c", sql],
            check=True, capture_output=True, text=True,
        ).stdout
    except FileNotFoundError:
        raise ValueError("psql is not installed; use --telemetry with a saved snapshot") from None
    except subprocess.CalledProcessError as e:
        err = (e.stderr or "").replace(db_url, "<db url>").strip()
        raise ValueError(f"psql failed (exit {e.returncode}) reading the snapshot from --db: "
                         f"{err or 'no error output'}") from None
    return json.loads(out)


@dataclass(frozen=True)
class Measured:
    """What the collector saw over the run's closed windows."""

    seconds: float
    #: Seconds with a request running; equal to ``seconds`` when the engine gave no gauge.
    busy_seconds: float
    #: Windows with no running-requests gauge, counted as busy throughout.
    windows_without_busy: int
    windows: int
    prompt_tokens: float
    cached_prompt_tokens: float
    cache_basis: str
    generation_tokens: float
    requests: float
    preemptions: float
    host: str
    model: str | None
    engine: str | None
    engine_version: str | None
    first_window: str | None
    ticks_taken: int
    ticks_expected: int
    scrape_failures: int
    #: device_id -> {key: mean}, for the devices the endpoint ran on.
    devices: dict[int, dict[str, float]] = field(default_factory=dict)

    @property
    def computed_prompt_tokens(self) -> float:
        return self.prompt_tokens - self.cached_prompt_tokens

    def tokens(self, phase: str) -> float:
        return self.computed_prompt_tokens if phase == "prefill" else self.generation_tokens

    def busy_rate(self, phase: str) -> float:
        return self.tokens(phase) / self.busy_seconds

    def wall_rate(self, phase: str) -> float:
        return self.tokens(phase) / self.seconds

    @property
    def busy_fraction(self) -> float:
        return self.busy_seconds / self.seconds

    @property
    def coverage(self) -> float | None:
        return self.ticks_taken / self.ticks_expected if self.ticks_expected else None

    def mean(self, key: str) -> float | None:
        vals = [d[key] for d in self.devices.values() if key in d]
        return sum(vals) / len(vals) if vals else None


def measure(snapshot: Mapping[str, Any], gpu_count: int, notes: list[str]) -> Measured:
    """Sum the run's counter deltas over its closed windows. Refuses what it can't read."""
    windows = {w["window_id"]: w for w in snapshot.get("windows", [])
               if w.get("ticks_expected") is not None}  # coverage is NULL while a window is open
    open_ = len(snapshot.get("windows", [])) - len(windows)
    if open_:
        notes.append(f"{open_} window(s) were still open and are left out.")
    if not windows:
        raise ValueError(f"{snapshot.get('run_id')}: the collector has no closed windows for this run")
    for col in ("host_name", "model_name", "engine_name", "engine_version"):
        seen = {w.get(col) for w in windows.values()} - {None}
        if len(seen) > 1:
            raise ValueError(f"the run's windows mix {col}s {sorted(seen)}; one endpoint per page")
    # A window closed after a failed final scrape has its time but none of its counter
    # deltas. Its work is lost either way; keeping its time would count it as idle.
    counted = {r["window_id"] for r in snapshot.get("metrics", []) if r["key"] == TOKENS}
    blind = sorted(str(w["window_start"]) for wid, w in windows.items() if wid not in counted)
    windows = {wid: w for wid, w in windows.items() if wid in counted}
    if not windows:
        raise ValueError("the collector recorded no token counters for these windows; "
                         "was it attached to the engine's /metrics?")
    if blind:
        notes.append(f"{len(blind)} window(s) have no token counters (a failed scrape at their "
                     f"close?) and are left out, time and all: from {', '.join(blind)}.")
    # Two collectors on one host, both on this endpoint, write overlapping windows: summing
    # them counts the same tokens and seconds twice. Adjacent windows (end == start) are fine.
    def _end(w: Mapping[str, Any]) -> datetime:
        if w.get("window_end"):
            return _utc(str(w["window_end"]))
        return _utc(str(w["window_start"])) + timedelta(seconds=float(w["seconds"]))

    ordered = sorted(windows.values(), key=lambda w: _utc(str(w["window_start"])))
    for a, b in zip(ordered, ordered[1:], strict=False):
        if _utc(str(b["window_start"])) < _end(a):
            raise ValueError(
                f"windows {a['window_id']} (from {a['window_start']}) and {b['window_id']} "
                f"(from {b['window_start']}) overlap: more than one collector on this host? "
                "Give the record its window_ids, or stop the other collector")
    first = ordered[0]

    totals: dict[str, float] = defaultdict(float)
    by_source: dict[str, float] = defaultdict(float)
    gauges: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for r in snapshot.get("metrics", []):
        if r["window_id"] not in windows:
            continue
        key, value, attrs = r["key"], float(r["value"]), r.get("attributes") or {}
        if key == TOKENS:
            totals[attrs.get("token_type", "?")] += value
        elif key == BY_SOURCE:
            by_source[attrs.get("source", "?")] += value
        elif key in (CACHE_HITS, REQUESTS, PREEMPTIONS):
            totals[key] += value
        elif r.get("device_id") is not None:
            acc = gauges[int(r["device_id"])][key]
            acc[0] += value
            acc[1] += int(r.get("n") or 1)

    if not totals["generation"] and not totals["prompt"]:
        raise ValueError("the collector recorded no token counters for these windows; "
                         "was it attached to the engine's /metrics?")
    if by_source:
        cached, basis = sum(by_source.values()) - by_source.get("local_compute", 0.0), \
            "prompt tokens by source (local_compute)"
    elif CACHE_HITS in totals:
        cached, basis = totals[CACHE_HITS], "prompt tokens minus prefix-cache hits"
    else:
        cached, basis = 0.0, "all prompt tokens (no prefix-cache counter)"
        notes.append("No prefix-cache counter: prefill counts every prompt token, cached or not.")

    # Share of each window's scrapes with a request running on any engine.
    if "busy" not in snapshot:
        raise ValueError("the snapshot has no per-window busy count; save it again with --db")
    busy = {r["window_id"]: int(r.get("busy_n") or 0) / int(r["n"])
            for r in snapshot["busy"] if r["window_id"] in windows and r.get("n")}

    seconds = sum(float(w["seconds"]) for w in windows.values())
    if not busy:
        busy_seconds = seconds
        notes.append("No running-requests gauge: rates are over wall time, so idle time counts "
                     "as gap.")
    else:
        if len(busy) < len(windows):
            notes.append(f"{len(windows) - len(busy)} window(s) have no running-requests gauge "
                         "and count as busy throughout.")
        busy_seconds = sum(float(w["seconds"]) * busy.get(wid, 1.0) for wid, w in windows.items())
    if busy_seconds <= 0:
        raise ValueError("no request was running in any of the run's windows")

    devices = {d: {k: s / n for k, (s, n) in keys.items() if n} for d, keys in gauges.items()}
    if not devices:
        notes.append("No DCGM rows: the GPU count is the run record's alone, and there is no "
                     "counter context.")
    elif len(devices) < gpu_count:
        raise ValueError(f"the run record says {gpu_count} GPUs, DCGM saw {len(devices)}")
    elif len(devices) > gpu_count:
        # The collector reads every GPU on the host; the endpoint may use fewer.
        ranked = sorted(devices, key=lambda d: -max(devices[d].get(k, 0.0) for k in ACTIVITY))
        idle = sorted(ranked[gpu_count:])
        devices = {d: devices[d] for d in sorted(ranked[:gpu_count])}
        notes.append(f"DCGM saw {len(ranked)} GPUs on the host; counters are for the {gpu_count} "
                     f"busiest ({', '.join(map(str, devices))}), not {', '.join(map(str, idle))}.")

    return Measured(
        seconds=seconds, busy_seconds=busy_seconds, windows_without_busy=len(windows) - len(busy),
        windows=len(windows),
        prompt_tokens=totals["prompt"], cached_prompt_tokens=cached, cache_basis=basis,
        generation_tokens=totals["generation"], requests=totals[REQUESTS],
        preemptions=totals[PREEMPTIONS], host=first["host_name"], model=first.get("model_name"),
        engine=first.get("engine_name"), engine_version=first.get("engine_version"),
        first_window=str(first["window_start"]),
        ticks_taken=sum(int(w.get("ticks_taken") or 0) for w in windows.values()),
        ticks_expected=sum(int(w.get("ticks_expected") or 0) for w in windows.values()),
        scrape_failures=sum(int(w.get("scrape_failures") or 0) for w in windows.values()),
        devices=devices,
    )


@dataclass(frozen=True)
class PhaseGap:
    phase: str
    #: Busy-time rate, the basis the ceiling is on.
    measured_tok_s: float
    wall_tok_s: float
    ceiling: Ceiling

    @property
    def ceilings(self) -> dict[str, float]:
        """Each resource's own ceiling, for the table and the overlapped bound."""
        c = self.ceiling
        found = {"compute": c.compute_tok_s, "hbm": c.hbm_tok_s, "interconnect": c.interconnect_tok_s}
        return {k: v for k, v in found.items() if v is not None}

    @property
    def _link_binds(self) -> bool:
        link = self.ceiling.interconnect_tok_s
        return link is not None and link < self.ceiling.ceiling_tok_s

    @property
    def binding(self) -> str:
        """As derived. The planner's ceiling can sit below both its parts (summed step by
        step, ENG-105) and bind ``mixed``, so it is read, not taken as the lower part."""
        return "interconnect" if self._link_binds else self.ceiling.binding

    @property
    def ceiling_tok_s(self) -> float:
        c = self.ceiling
        return c.interconnect_tok_s if self._link_binds else c.ceiling_tok_s

    @property
    def mostly(self) -> tuple[str, float] | None:
        """For a ``mixed`` ceiling, the resource that fills most of its step time, and how much.

        A part's rate over the summed step time is that resource's summed time as a share of
        the step time (``compute_s / step_s``). The two shares add to more than one wherever an
        op's smaller floor hides under its larger one, so only the larger is named."""
        if self.binding != "mixed":
            return None
        c = self.ceiling
        shares = {"compute": c.ceiling_tok_s / c.compute_tok_s, "hbm": c.ceiling_tok_s / c.hbm_tok_s}
        top = max(shares, key=shares.__getitem__)
        return top, shares[top]

    @property
    def share(self) -> float:
        """Share of the wall time this phase's tokens would need at its ceiling."""
        return self.measured_tok_s / self.ceiling_tok_s


@dataclass(frozen=True)
class GapAnalysis:
    run_id: str
    state: str | None
    chip: str
    gpu_count: int
    config_hash: str
    driver_version: str | None
    runtime_version: str | None
    measured: Measured
    phases: tuple[PhaseGap, ...]
    notes: tuple[str, ...]
    #: One request at a time (``max_num_seqs`` 1): prefill and decode never share a step, so
    #: the additive bound is the ceiling, not just its conservative end.
    sequential: bool = False

    @property
    def ceiling_time(self) -> float:
        """Busy time the same tokens need at the ceiling, as a fraction of the time they took.

        Adds the phases, as if they never ran in the same step. With chunked prefill they
        do, and a compute-bound prefill can hide under an HBM-bound decode, so this is the
        conservative bound until ENG-206 gives the composition rule.
        """
        return sum(p.share for p in self.phases)

    @property
    def overlapped_time(self) -> float:
        """The other extreme: phases fully overlapped, each resource loaded by both.

        A resource only one phase has a ceiling for still counts that phase's load: a
        decode already past its link ceiling can't be explained by overlap."""
        return max(sum(p.measured_tok_s / p.ceilings[r] for p in self.phases if r in p.ceilings)
                   for r in ("compute", "hbm", "interconnect"))

    @property
    def ceiling_exceeded(self) -> bool:
        """Measured beats the ceiling: the additive one on a sequential run, where the phases
        can't overlap, else even the overlapped bound. The ceiling is wrong for this config."""
        return (self.ceiling_time if self.sequential else self.overlapped_time) > 1

    @property
    def gap(self) -> float:
        return 1 - self.ceiling_time

    @property
    def headroom(self) -> float:
        """Throughput at the ceiling for this token mix, as a multiple of the measured."""
        return 1 / self.ceiling_time

    @property
    def dominant(self) -> PhaseGap:
        return max(self.phases, key=lambda p: p.share)


def _no_ceiling(phase: str, cfg_hash: str, chip: str, gpu_count: int, ceilings: Sequence[Ceiling]) -> str:
    have = sorted({f"{c.phase} on {c.config_hash[:12]} ({c.gpu_count}x {c.chip})" for c in ceilings})
    return (f"no {phase} ceiling for config {cfg_hash[:12]} on {gpu_count}x {chip}. The planner "
            f"must derive one for this exact config and hardware. Manifests given: "
            f"{'; '.join(have) or 'none'}")


def _sequential(config: Mapping[str, Any]) -> bool:
    kwargs = config.get("engine_kwargs") or {}
    try:
        return int(kwargs.get("max_num_seqs", 0)) == 1
    except (TypeError, ValueError):
        return False


def _check_endpoint(config: Mapping[str, Any], m: Measured, notes: list[str]) -> None:
    """The windows must be the endpoint the record ran. Host and time pick windows, not an
    endpoint: a collector pointed elsewhere on the same host gives windows that agree with
    each other and say nothing about this run."""
    pairs = (("model", m.model, config.get("model")), ("engine", m.engine, config.get("engine")),
             ("engine version", m.engine_version, config.get("engine_version")))
    wrong = [f"{label} {seen!r} (the record ran {want!r})" for label, seen, want in pairs
             if seen is not None and want is not None and str(seen) != str(want)]
    if wrong:
        raise ValueError("the collector's windows are for a different endpoint: " + "; ".join(wrong))
    unchecked = [label for label, seen, want in pairs if seen is None and want is not None]
    if unchecked:
        notes.append(f"The windows carry no {', '.join(unchecked)}, so they are matched to the "
                     "run by host and time alone.")


def analyze(record: Mapping[str, Any], snapshot: Mapping[str, Any],
            ceilings: Sequence[Ceiling]) -> GapAnalysis:
    run_id = record.get("run_id")
    gpu = record.get("gitm.gpu") or {}
    if not run_id or not gpu.get("name") or not gpu.get("count"):
        raise ValueError("the run record needs run_id and gitm.gpu name and count")
    if "baseline_config" not in record:
        raise ValueError(f"{run_id}: the run record has no baseline_config to match a ceiling on")
    if record.get("state") == "invalid":
        why = "; ".join(record.get("invalid_reasons") or []) or "no reason given"
        raise ValueError(f"{run_id}: the harness marked this run invalid: {why}")
    if snapshot.get("run_id") not in (None, run_id):
        raise ValueError(f"the telemetry is for {snapshot['run_id']}, the record for {run_id}")
    chip, count = gpu["name"], int(gpu["count"])
    vendor_of(chip)  # refuses a chip it can't place
    cfg_hash = config_hash(record["baseline_config"])

    found = {}
    for phase in PHASES:
        match = find_ceiling(ceilings, cfg_hash, phase, chip, count)
        if match is None:
            raise LookupError(_no_ceiling(phase, cfg_hash, chip, count, ceilings))
        found[phase] = match

    notes: list[str] = []
    if snapshot.get("selected_by") == "time":
        notes.append("The record carries no window ids: windows are the collector's on this host "
                     "that fall wholly inside the run's start and finish.")
    if record.get("node_healthy_for_window") is False:
        notes.append("The loop marked the node unhealthy for this window.")
    m = measure(snapshot, count, notes)
    _check_endpoint(record["baseline_config"], m, notes)
    phases = tuple(PhaseGap(p, m.busy_rate(p), m.wall_rate(p), found[p]) for p in PHASES)
    if count > 1 and any(p.ceiling.interconnect_tok_s is None for p in phases):
        notes.append("No interconnect ceiling yet (ENG-206); the binding resource is the lower of "
                     "compute and HBM.")
    a = GapAnalysis(
        run_id=run_id, state=record.get("state"), chip=chip, gpu_count=count, config_hash=cfg_hash,
        driver_version=record.get("driver_version"), runtime_version=record.get("cuda_version"),
        measured=m, phases=phases, notes=(), sequential=_sequential(record["baseline_config"]),
    )
    if a.ceiling_exceeded and a.sequential:
        notes.append("Measured is above the derived ceiling on a sequential run (one request at a "
                     "time), where prefill and decode never share a step: the ceiling is wrong for "
                     "this config, not the endpoint beyond it.")
    elif a.ceiling_exceeded:
        notes.append("Measured is above the derived ceiling even with the phases fully overlapped: "
                     "the ceiling is wrong for this config, not the endpoint beyond it.")
    elif a.ceiling_time > 1:
        notes.append("Measured beats the additive bound but not the overlapped one. Either prefill "
                     "and decode shared steps, which the collector can't see, or the additive "
                     "ceiling is too low; the gap is at most the overlapped bound's.")
    return replace(a, notes=tuple(notes))


def calibration_rows(a: GapAnalysis) -> list[CalibrationRow]:
    """The gap's two phases as calibration_records rows, on the collector busy-time basis.

    None when any window had no running-requests gauge: its rate then includes idle time,
    and a ``collector_busy`` row would show a change in idle time as a change in speed."""
    if a.measured.windows_without_busy:
        return []
    return [CalibrationRow(
        run_id=a.run_id, phase=p.phase, measured_basis="collector_busy", measured_tok_s=p.measured_tok_s,
        config_hash=a.config_hash, vendor=vendor_of(a.chip), chip=a.chip, gpu_count=a.gpu_count,
        derived_compute_tok_s=p.ceiling.compute_tok_s, derived_hbm_tok_s=p.ceiling.hbm_tok_s,
        # The compute and HBM ceiling as derived; the table has no interconnect column yet.
        derived_ceiling_tok_s=p.ceiling.ceiling_tok_s, binding=p.ceiling.binding,
        ceiling_method=p.ceiling.method, driver_version=a.driver_version,
        runtime_version=a.runtime_version, measured_at=a.measured.first_window,
    ) for p in a.phases if p.measured_tok_s > 0]


def _rate(x: float) -> str:
    return f"{x:,.0f}" if x >= 100 else f"{x:,.1f}"


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}" if abs(x) >= 0.1 else f"{x:.1%}"


_RESOURCE = {"compute": "compute", "hbm": "HBM", "interconnect": "interconnect",
             "mixed": "mixed (compute and HBM)", "tie": "compute and HBM equally"}


def _binds(p: PhaseGap) -> str:
    """What binds a phase, naming the resource that fills most of a mixed ceiling's time."""
    if (top := p.mostly) is None:
        return _RESOURCE[p.binding]
    return f"mixed, mostly {_RESOURCE[top[0]]} ({_pct(top[1])} of the step time)"


def _headline(a: GapAnalysis) -> str:
    d = a.dominant
    if a.ceiling_exceeded and a.sequential:
        return (f"**Measured is above the derived ceiling ({_pct(a.ceiling_time)} of the busy time "
                f"at the ceiling) on a run with one request at a time, where prefill and decode "
                f"never share a step. The ceiling is wrong for this config; there is no gap to "
                f"report.**")
    if a.ceiling_exceeded:
        return (f"**Measured is above the derived ceiling, even with prefill and decode fully "
                f"overlapped ({_pct(a.overlapped_time)} of the ceiling time). The ceiling is wrong "
                f"for this config; there is no gap to report.**")
    upper = 1 - a.overlapped_time
    if a.ceiling_time > 1:
        return (f"**Measured beats the additive bound, which holds only if prefill and decode "
                f"never share a step. The gap is at most {_pct(upper)}, with the phases fully "
                f"overlapped.**")
    overlap = "" if a.sequential else f" ({_pct(upper)} if prefill hid fully under decode)"
    return (f"**At its derived ceiling this endpoint would serve the same tokens in "
            f"{_pct(a.ceiling_time)} of its busy time. The gap is {_pct(a.gap)}: up to "
            f"{a.headroom:.1f}x the throughput for this token mix{overlap}. "
            f"{d.phase.capitalize()} takes most of the ceiling time, and "
            f"{_binds(d)} binds it.**")


def _tick(m: Measured) -> str:
    return f"{m.seconds / m.ticks_expected:,.1f} s" if m.ticks_expected else "tick"


def render_page(a: GapAnalysis) -> str:
    m = a.measured
    engine = " ".join(x for x in (m.engine, m.engine_version) if x) or "unknown engine"
    ceiling = a.phases[0].ceiling
    lines = [
        f"# Gap analysis: {m.model or 'unknown model'} on {a.gpu_count}x {a.chip}",
        "",
        f"Run `{a.run_id}`, {engine} on `{m.host}`: {m.windows} collector windows, "
        f"{m.seconds:,.0f} s from {m.first_window}, busy {_pct(m.busy_fraction)} of it, "
        f"tick coverage {_pct(m.coverage)}.",
        "",
        _headline(a),
        "",
        "| Phase | Measured (tok/s) | Ceiling | Compute ceiling | HBM ceiling | Interconnect ceiling "
        "| Binds | Measured / ceiling | Wall rate (tok/s) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for p in a.phases:
        link = p.ceiling.interconnect_tok_s
        link_s = _rate(link) if link is not None else ("n/a (1 GPU)" if a.gpu_count == 1 else "not derived")
        lines.append(f"| {p.phase} | {_rate(p.measured_tok_s)} | {_rate(p.ceiling_tok_s)} | "
                     f"{_rate(p.ceiling.compute_tok_s)} | "
                     f"{_rate(p.ceiling.hbm_tok_s)} | {link_s} | {_binds(p)} | "
                     f"{_pct(p.share)} | {_rate(p.wall_tok_s)} |")
    lines.append(f"| **both** | | | | | | | **{_pct(a.ceiling_time)}** | |")

    lines += [
        "",
        "## How it is measured",
        "",
        f"- **Measured** is what the collector stored for this run: counter deltas summed over "
        f"its windows, over the time a request was running ({m.busy_seconds:,.0f} s), the basis "
        f"the ceiling is on. Idle time is missing demand, not gap; the wall rate is beside it. "
        f"Prefill counts the prompt tokens the engine computed ({m.cache_basis}: "
        f"{m.computed_prompt_tokens:,.0f} of {m.prompt_tokens:,.0f}); decode counts the "
        f"{m.generation_tokens:,.0f} generated tokens. {m.requests:,.0f} requests finished, with "
        f"{m.preemptions:,.0f} preemptions.",
        f"- **Busy time is sampled, so it is an estimate.** A scrape (one every "
        f"{_tick(m)}) counts as busy when a request is running at it, and each busy scrape stands "
        f"for its whole tick. Requests shorter than a tick"
        + (f" (here {m.busy_seconds / m.requests:,.2f} s of busy time per finished request)"
           if m.requests else "")
        + " can start and finish between scrapes, so the busy time, and the rates over it, "
        "can be off by up to a tick per request.",
        "- **Measured / ceiling** is the share of the busy time a phase's tokens would need at "
        "its ceiling. The shares are added, as if the phases never shared a step; "
        + ("with one request at a time they never do. " if a.sequential else
           "that is the conservative bound until ENG-206 gives the composition rule. ")
        + "The gap is a bound, not a promised gain.",
        f"- **Ceilings** are read from the planner, not computed here: {ceiling.method}, for "
        f"config `{a.config_hash[:12]}` on {ceiling.gpu_count}x {ceiling.chip}. The ceiling and "
        f"its binding resource are as the planner derived them; a ceiling summed step by step "
        f"can sit below both its compute and HBM parts.",
    ]

    rows = [(label, m.mean(k)) for k, label in (*ACTIVITY.items(), *STATE.items())]
    rows = [(label, v) for label, v in rows if v is not None]
    if rows:
        lines += ["", "## What the GPU counters say", "",
                  "| " + " | ".join(label for label, _ in rows) + " |",
                  "|" + "---:|" * len(rows),
                  "| " + " | ".join(_pct(v) if "(" not in label else f"{v:,.0f}" for label, v in rows) + " |",
                  "",
                  f"DCGM means over {len(m.devices)} GPU(s) and the whole windows, idle time included, "
                  "sampled at 1 Hz. They are context for the binding resource, not phase-attributed "
                  "counts."]

    versions = ", ".join(f"{k} {v}" for k, v in (("driver", a.driver_version),
                                                 ("CUDA", a.runtime_version)) if v)
    notes = list(a.notes)
    if m.scrape_failures:
        notes.append(f"{m.scrape_failures} scrape failure(s) across the windows.")
    if notes or versions:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
        if versions:
            lines.append(f"- Run on {versions}; run state `{a.state}`.")
    return "\n".join(lines) + "\n"


def _jsonable(a: GapAnalysis) -> dict[str, Any]:
    m = a.measured
    return {
        "run_id": a.run_id, "chip": a.chip, "gpu_count": a.gpu_count, "config_hash": a.config_hash,
        "ceiling_time": a.ceiling_time, "overlapped_time": a.overlapped_time, "gap": a.gap,
        "headroom": a.headroom, "ceiling_exceeded": a.ceiling_exceeded,
        "phases": [{"phase": p.phase, "measured_tok_s": p.measured_tok_s, "wall_tok_s": p.wall_tok_s,
                    "ceiling_tok_s": p.ceiling_tok_s, "ceilings": p.ceilings, "binding": p.binding,
                    "mostly": dict(zip(("resource", "share"), p.mostly, strict=True)) if p.mostly else None,
                    "share": p.share,
                    "ceiling_method": p.ceiling.method} for p in a.phases],
        "measured": asdict(m) | {"busy_fraction": m.busy_fraction},
        "notes": list(a.notes),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gitm.telemetry.gap", description=__doc__.split("\n")[0])
    parser.add_argument("record", type=Path, help="the run's record.json")
    parser.add_argument("--ceilings", action="append", type=Path, required=True, metavar="MANIFEST",
                        help="planner ceiling manifest (repeatable)")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--db", metavar="URL", help="read the run's telemetry from Postgres with psql")
    src.add_argument("--telemetry", type=Path, metavar="FILE", help="a snapshot saved by --save-telemetry")
    src.add_argument("--sql", action="store_true", help="print the snapshot query and stop")
    parser.add_argument("--save-telemetry", type=Path, metavar="FILE", help="keep the snapshot next to the page")
    parser.add_argument("-o", "--out", type=Path, help="write the page here (default: stdout)")
    parser.add_argument("--json", type=Path, metavar="FILE", help="also write the numbers as JSON")
    parser.add_argument("--rows", action="store_true", help="print calibration_records INSERTs to stdout")
    args = parser.parse_args(argv)

    record = json.loads(args.record.read_text(encoding="utf-8"))
    inputs_path = args.record.with_name("inputs.json")
    inputs = json.loads(inputs_path.read_text(encoding="utf-8")) if inputs_path.is_file() else {}
    sql = snapshot_sql(str(record.get("run_id")), record.get("window_ids") or (), Span.from_inputs(inputs))
    if args.sql:
        print(sql)
        return 0
    try:
        snapshot = (fetch_snapshot(args.db, sql) if args.db
                    else json.loads(args.telemetry.read_text(encoding="utf-8")))
    except ValueError as e:
        print(f"gap: {e}", file=sys.stderr)
        return 2
    if args.save_telemetry:
        args.save_telemetry.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    ceilings = [c for path in args.ceilings
                for c in ceilings_from_manifest(json.loads(path.read_text(encoding="utf-8")))]
    try:
        analysis = analyze(record, snapshot, ceilings)
    except (LookupError, ValueError) as e:
        print(f"gap: {e}", file=sys.stderr)
        return 2
    page = render_page(analysis)
    if args.out:
        args.out.write_text(page, encoding="utf-8")
    elif not args.rows:
        sys.stdout.write(page)
    if args.json:
        args.json.write_text(json.dumps(_jsonable(analysis), indent=2), encoding="utf-8")
    if args.rows:
        rows = calibration_rows(analysis)
        if not rows:
            print(f"gap: no calibration rows: {analysis.measured.windows_without_busy} window(s) "
                  "have no running-requests gauge, so the rate is not busy time", file=sys.stderr)
        for row in rows:
            print(insert_sql(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The offline pipeline: the six restart-first MVP stages, in order, behind one run ID.

    1 telemetry   collector store -> the windows the stages below read
    2 gap         telemetry -> the chip's ceiling and the gap to it  (gitm.offline.gap)
    3 traffic     a trace, recorded or built from telemetry      (gitm.offline.traffic)
    4 replica     our node behaves like the customer's on that traffic
    5 search      the offline loop on that traffic                (gitm.offline.search)
    6 verify      the winner landed with one restart, gain measured

Everything a run needs comes from one file (:mod:`gitm.offline.config`). The
run writes it back out as ``config.json`` with every default filled in, each
stage writes ``<run dir>/<NN>-<stage>.json`` (:mod:`gitm.offline.stages`)
before the next one starts, and ``pipeline.json`` lists them all at the end.

The SLO is decided once, and every stage that judges against it reads that one
decision from ``pipeline.json``: the config's pair when it gives one, otherwise
the baseline's own P99s. The baseline is measured by the replica stage, so
until that stage lands an SLO the config leaves out is recorded as pending on
it, not filled in with a number nobody measured.

A stage whose piece is not built yet says so: ``blocked``, with the owner and
issue building it. That is not a failure of the run. ENG-73's Nov 20 acceptance
is the vLLM wiring with each stage's output *and every blocked handoff named*,
so a run today ends with telemetry, replica and verify blocked, traffic and
search done, and gap done or blocked on the piece it lacks for this target. As
a stage lands, its entry in :data:`PENDING` is replaced by the module that runs
it, and nothing else here changes.

A stage that cannot start because what it reads was not produced is
``skipped``, naming what it needed. A stage that raises is ``failed``; the
error is in its file and the stages after it still report.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

from gitm._paths import runs_dir
from gitm.offline import gap, search, traffic
from gitm.offline.config import OfflineConfig, resolved
from gitm.offline.stages import BLOCKED, FAILED, StageResult, blocked, skipped, write

#: Stage order. The index is the file prefix, so the run directory reads in order.
ORDER = ("telemetry", "gap", "traffic", "replica", "search", "verify")

#: Stages whose piece is not in the repo yet: (owner, issue, what is missing).
PENDING: dict[str, tuple[str, str, str]] = {
    "telemetry": ("Gaurang", "ENG-73", (
        "the collector-store reader (gitm/online/source.py on #291) is not on main; it "
        "moves here in the next ENG-73 PR. Which signals each stage needs is ENG-239 "
        "(Pamela)")),
    "replica": ("Mohammed", "ENG-240", (
        "the replica-equivalence check (our node against the customer's, on the same "
        "traffic) is in review (#315), not on main")),
    "verify": ("Nathan", "ENG-241", (
        "customer-side gain verification with one restart is in review (#316, which "
        "carries ENG-100's switch/rollback from #297), not on main; it lands the search "
        "stage's winners and compares a baseline window with a verify window")),
}


@dataclass
class PipelineConfig:
    config: OfflineConfig
    #: Stop before the search stage: everything up to it runs and is written,
    #: no engine is built. For checking a trace and the wiring off the GPU.
    no_search: bool = False
    scratch: str | None = None


def search_config(cfg: OfflineConfig, scratch: str | None) -> search.SearchConfig:
    s, t = cfg.search, cfg.target
    extra = {k: v for k, v in (("validation", s.validation), ("reps", s.reps)) if v is not None}
    return search.SearchConfig(
        engine=t.engine, workload=search.WORKLOADS[t.engine],
        budget=s.budget, skip_levers=tuple(s.skip_levers),
        use_history=s.use_history, requests=s.requests, scratch=scratch, extra=extra,
        target_env=search.target_env(t.model, t.revision, t.gpus, t.launch_args, t.engine),
        target_version=t.version)


def slo_decision(cfg: OfflineConfig) -> dict[str, Any]:
    """The one SLO this run is judged against, and where it came from."""
    slo, (owner, issue, _) = cfg.slo, PENDING["replica"]
    return {"status": "set" if slo else "pending",
            "ttft_s": slo.ttft_s if slo else None, "tpot_s": slo.tpot_s if slo else None,
            "source": "config" if slo else "baseline P99s, measured by the replica stage",
            "owner": None if slo else owner, "issue": None if slo else issue}


def _pending(stage: str, inputs: dict[str, Any] | None = None) -> StageResult:
    owner, issue, note = PENDING[stage]
    return blocked(stage, owner=owner, issue=issue, note=note, inputs=inputs)


def _guard(stage: str, fn: Any) -> StageResult:
    try:
        return fn()
    except Exception as exc:  # recorded, never swallowed: the file carries it
        return StageResult(stage, FAILED, note=f"{type(exc).__name__}: {exc}")


def run(cfg: PipelineConfig, *, optimize: Any = None,
        installed: Any = None, fetch_telemetry: Any = None) -> dict[str, Any]:
    """Run every stage in order and return the pipeline record (also ``pipeline.json``)."""
    oc = cfg.config
    run_id = uuid.uuid4().hex[:12]
    run_dir = runs_dir(cfg.scratch) / f"offline-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(resolved(oc), indent=2) + "\n")
    slo = slo_decision(oc)
    started = time.time()
    results: dict[str, StageResult] = {}
    files: dict[str, str] = {}

    def record(r: StageResult) -> StageResult:
        results[r.stage] = r
        files[r.stage] = str(write(r, run_dir, ORDER.index(r.stage) + 1))
        return r

    record(_pending("telemetry", oc.telemetry.model_dump() if oc.telemetry else None))
    record(_guard("gap", lambda: gap.run(oc, run_id, run_dir, fetch=fetch_telemetry)))
    t = record(_guard("traffic", lambda: traffic.run(oc.traffic_spec, run_dir)))
    record(_pending("replica", {"trace": t.outputs.get("trace"),
                                "target": oc.target.model_dump()} if t.ok else None))

    if not t.ok:
        s = record(skipped("search", needs="a trace from the traffic stage",
                           why=f"traffic is {t.status}"))
    elif cfg.no_search:
        s = record(skipped("search", needs="--no-search unset", why="not requested"))
    else:
        scfg = search_config(oc, cfg.scratch)
        s = record(_guard("search", lambda: search.run(t.outputs["traffic_spec"], scfg,
                                                       optimize=optimize,
                                                       installed=installed)))
    verify_inputs = {"slo": slo, "restart_allowed": oc.apply.restart_allowed}
    if s.ok:
        verify_inputs.update(winners=s.outputs.get("winners"),
                             loop_run_dir=s.outputs.get("loop_run_dir"))
    v = _pending("verify", verify_inputs)
    if not oc.apply.restart_allowed:
        v.note += ("; apply.restart_allowed is false, so the winner is handed to the "
                   "customer's operator instead of restarted in (ENG-258)")
    record(v)

    doc = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "started": started,
        "duration_s": round(time.time() - started, 1),
        "config": str(config_path),
        "engine": oc.target.engine,
        "slo": slo,
        "stages": [
            {"stage": name, "status": results[name].status, "owner": results[name].owner,
             "issue": results[name].issue, "file": files[name]}
            for name in ORDER
        ],
        "blocked_handoffs": [
            {"stage": r.stage, "owner": r.owner, "issue": r.issue, "note": r.note}
            for r in (results[n] for n in ORDER) if r.status == BLOCKED
        ],
    }
    (run_dir / "pipeline.json").write_text(json.dumps(doc, indent=2) + "\n")
    return doc

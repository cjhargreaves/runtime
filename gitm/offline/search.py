"""The search stage: the existing offline loop, run on the traffic stage's trace.

Nothing in the loop changes. ``gitm run`` has measured candidates on a
production trace's request shapes since ENG-55, through ``GITM_VLLM_TRAFFIC``;
this stage points that at the copy the traffic stage wrote, runs the loop
through :func:`gitm.api.optimize`, and reads what it decided back out of the
files it already writes:

* ``verification.json`` for every measured candidate, the kept ones being the
  winner the verify stage lands on the customer node;
* the summary's ``final_check``, the kept changes measured together against the
  starting configuration, which is the one number a gain claim may quote.

The deployment the config describes reaches the loop the same way, through
the environment its engine's workload already reads (:func:`target_env`):
``vllm-decode`` for vLLM and ``sglang-decode`` for SGLang. The model, the GPU
count as tensor parallelism, and the revision and launch settings as the
engine's baseline, which every candidate inherits. The installed engine must be
the build the config names; a search on another build measures another engine,
so it is refused before anything is built.

The environment is set for the call and put back after it, so a caller running
stages in-process does not inherit the traffic of the last run.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gitm.offline.stages import FAILED, OK, StageResult

STAGE = "search"

#: The workload that searches each engine, and the variables it reads the trace and the
#: request count from. A workload not listed would measure its own batch and the run
#: would look like it searched on the customer's traffic.
WORKLOADS = {"vllm": "vllm-decode", "sglang": "sglang-decode"}
TRAFFIC_ENV = {"vllm-decode": ("GITM_VLLM_TRAFFIC", "GITM_VLLM_PROMPTS"),
               "sglang-decode": ("GITM_SGLANG_TRAFFIC", "GITM_SGLANG_PROMPTS")}
#: The Python package whose version is the engine build.
PACKAGES = {"vllm": "vllm", "sglang": "sglang"}
TRAFFIC_WORKLOAD = WORKLOADS["vllm"]


@dataclass
class SearchConfig:
    engine: str = "vllm"
    workload: str = TRAFFIC_WORKLOAD
    #: Environment describing the deployment (:func:`target_env`), set for the call.
    target_env: dict[str, str] = field(default_factory=dict)
    #: The engine build the config names; ``None`` skips the check.
    target_version: str | None = None
    budget: str = "24h"
    skip_levers: tuple[str, ...] = ()
    use_history: bool = False
    #: Requests from the trace per measurement (the workload's PROMPTS variable). ``None``
    #: leaves the environment, and so the workload's own default, alone.
    requests: int | None = None
    scratch: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@contextmanager
def _env(values: Mapping[str, str]) -> Iterator[None]:
    before = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def target_env(model: str, revision: str, gpus: int,
               launch_args: Mapping[str, Any], engine: str = "vllm") -> dict[str, str]:
    """The environment the engine's workload reads for one deployment.

    The revision and launch settings become the engine's baseline, so the baseline is
    the customer's configuration and each candidate changes one thing on top of it:
    base ``LLM()`` arguments for vLLM, server arguments by SGLang's own names for
    SGLang (``sglang-decode`` turns the ones a lever owns into that lever's baseline).
    """
    if engine == "sglang":
        env = {"GITM_SGLANG_MODEL": model, "GITM_SGLANG_REVISION": revision,
               "GITM_SGLANG_LAUNCH_JSON": json.dumps(dict(launch_args), sort_keys=True),
               # Set at 1 too: left out, a TP already in the shell would be used.
               "GITM_SGLANG_TP": str(gpus)}
        return env
    if engine != "vllm":
        raise ValueError(f"no search workload for a {engine!r} target")
    env = {"GITM_VLLM_MODEL": model,
           "GITM_VLLM_EXTRA_JSON": json.dumps({"revision": revision, **launch_args},
                                              sort_keys=True),
           "GITM_VLLM_TP": str(gpus)}
    return env


def installed_version(engine: str) -> str | None:
    """The installed build of ``engine``, or None when it is not installed."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(PACKAGES[engine])
    except PackageNotFoundError:
        return None


def check_version(want: str, have: str | None, engine: str = "vllm") -> None:
    name = {"vllm": "vLLM", "sglang": "SGLang"}.get(engine, engine)
    if have is None:
        raise RuntimeError(f"the config names {name} {want}, and {name} is not installed here")
    # "0.31.0+cu129" is the 0.31.0 build; a local suffix does not change the engine.
    if have.split("+")[0] != want.split("+")[0]:
        raise RuntimeError(f"the config names {name} {want} and {have} is installed; "
                           "a search on another build measures another engine")


def winners(loop_run_dir: Path) -> list[dict[str, Any]]:
    """The candidates the loop kept, from its own ``verification.json``."""
    path = loop_run_dir / "verification.json"
    if not path.is_file():
        return []
    doc = json.loads(path.read_text())
    return [
        {k: r.get(k) for k in ("intervention_name", "knob", "value", "delta", "via",
                               "threshold", "candidate_config")}
        for r in doc.get("results", []) if r.get("kept")
    ]


def run(traffic_spec: str, cfg: SearchConfig, *, optimize: Any = None,
        installed: Any = None) -> StageResult:
    """Run the loop on ``traffic_spec``. ``optimize`` and ``installed`` (a no-argument
    callable giving the installed engine build) are injectable for tests."""
    if cfg.workload not in TRAFFIC_ENV:
        raise ValueError(f"workload {cfg.workload!r} reads no trace, so it would not search "
                         f"on this one; use one of {sorted(TRAFFIC_ENV)}")
    traffic_var, prompts_var = TRAFFIC_ENV[cfg.workload]
    if cfg.target_version is not None:
        have = installed() if installed is not None else installed_version(cfg.engine)
        check_version(cfg.target_version, have, cfg.engine)
    if optimize is None:
        from gitm.api import optimize
    env = {**cfg.target_env, traffic_var: traffic_spec}
    if cfg.requests is not None:
        env[prompts_var] = str(cfg.requests)
    inputs = {
        "traffic_spec": traffic_spec,
        "workload": cfg.workload,
        "target_env": dict(cfg.target_env),
        "budget": cfg.budget,
        "skip_levers": list(cfg.skip_levers),
        "use_history": cfg.use_history,
        # What the workload will take from the trace, as it will read it.
        "requests": cfg.requests if cfg.requests is not None
        else os.environ.get(prompts_var, "workload default"),
    }
    with _env(env):
        result = optimize(workload=cfg.workload, budget=cfg.budget, rerank="off",
                          skip_levers=cfg.skip_levers, use_history=cfg.use_history,
                          scratch=cfg.scratch, **cfg.extra)
    summary = result.get("summary", {})
    loop_dir = Path(result["run_dir"])
    kept = winners(loop_dir)
    outputs = {
        "loop_run_id": summary.get("run_id"),
        "loop_run_dir": str(loop_dir),
        "report": summary.get("report_path"),
        "verification": str(loop_dir / "verification.json"),
        "n_measured": summary.get("n_measured"),
        "n_kept": summary.get("n_kept"),
        "n_rolled_back": summary.get("n_rolled_back"),
        "n_rejected": summary.get("n_rejected"),
        "n_untried": summary.get("n_untried"),
        "engine_lost": summary.get("engine_lost"),
        "final_check": summary.get("final_check"),
        "winners": kept,
    }
    failed = why_failed(summary)
    if failed:
        return StageResult(STAGE, FAILED, inputs=inputs, outputs=outputs, note=failed)
    note = None if kept else "no candidate beat the noise floor; there is nothing to land"
    return StageResult(STAGE, OK, inputs=inputs, outputs=outputs, note=note)


def why_failed(summary: dict[str, Any]) -> str | None:
    """Why the loop's run is not a search result, or None. The same three cases
    ``gitm run`` exits non-zero on, so a search that measured nothing is not a finding
    that nothing helped."""
    if summary.get("status") == "no_data":
        return ("the tracer captured no GPU kernels, so nothing was measured: "
                f"{summary.get('diagnostic') or 'see the loop report'}")
    if summary.get("engine_lost"):
        return f"the loop lost its engine: {summary['engine_lost']}"
    if summary.get("live") and summary.get("n_measured") == 0:
        return ("no candidate was measured: every one failed to build, was rejected, "
                "or the budget ran out first; see the loop's report")
    return None

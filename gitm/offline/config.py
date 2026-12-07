"""The file ``gitm offline run --config`` reads: one deployment, one search.

    target      what the customer runs now, the baseline every candidate is measured against
    telemetry   where the collector store is, and which host and window to read
    gap         the planner ceiling manifests the gap stage may match
    traffic     a trace to search on instead of one built from telemetry (lab, tests)
    slo         the latency pair a winner has to meet; omitted -> the baseline's own P99s
    objective   what "better" means; goodput is the only one
    search      how hard to look: budget, levers to skip, measurement sizes
    apply       whether the winner may be landed with a restart, or handed to an operator

Only ``target`` and one of ``telemetry`` or ``traffic`` are required. Every other
section has a default, and :func:`resolved` writes the file back out with them
filled in, so a run records exactly what it ran with.

An unknown key is an error, not a warning: a misspelt ``slo`` would otherwise
run against the baseline's P99s and look like a run against the customer's.

What is deliberately not here: lever definitions and engine flags (the engine
adapter and the knob table own those), and ceiling, ranking or verification
thresholds (the loop owns those; a deployment file should not be able to move
the bar a verdict is judged against).
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _path(text: str, info: ValidationInfo) -> str:
    """A path from the file, made absolute. ``~`` is expanded, and a relative path is read
    from the config file's directory, so a config finds the same files from anywhere."""
    path = Path(text).expanduser()
    base = (info.context or {}).get("base")
    if base is not None and not path.is_absolute():
        path = Path(base) / path
    return str(path.resolve())


#: Launch settings a target field already sets, and the field. Given in ``launch_args``
#: as well, the engine would take whichever it applied last (vllm-decode applies the
#: extra JSON after the TP), and the record would name one deployment while the search
#: measured another.
OWNED_BY_TARGET = {
    "vllm": {"model": "model", "revision": "revision", "tensor_parallel_size": "gpus"},
    "sglang": {"model": "model", "model_path": "model", "revision": "revision",
               "tp": "gpus", "tp_size": "gpus", "tensor_parallel_size": "gpus"},
}


class Target(_Section):
    """The customer's deployment as it runs today."""

    engine: Literal["vllm", "sglang"]
    #: The engine build, e.g. "0.5.23". A search on another build measures another engine.
    version: str
    model: str
    #: The checkpoint, as a commit hash. Required: a branch such as "main" moves, and the
    #: record could not say which checkpoint was measured.
    revision: str
    gpus: int = Field(1, ge=1)
    #: The GPU model, as the planner catalogue names it ("NVIDIA H200"). A ceiling only
    #: applies to the chip it was derived for, so this is required with telemetry, which
    #: the gap stage reads.
    chip: str | None = None
    #: Launch settings that differ from the engine's defaults, by the engine's own names.
    launch_args: dict[str, Any] = Field(default_factory=dict)

    @field_validator("launch_args")
    @classmethod
    def _leave_the_target_alone(cls, args: dict[str, Any],
                                info: ValidationInfo) -> dict[str, Any]:
        owned = OWNED_BY_TARGET.get(info.data.get("engine"), {})
        clash = [f"{name} (set target.{owned[key]})" for name in args
                 if (key := str(name).lstrip("-").replace("-", "_")) in owned]
        if clash:
            raise ValueError(f"sets what the target already says: {', '.join(clash)}")
        return args


_DURATION = re.compile(r"^PT(?:(\d+(?:\.\d+)?)H)?(?:(\d+(?:\.\d+)?)M)?(?:(\d+(?:\.\d+)?)S)?$")


def _instant(text: str) -> datetime:
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        # The collector stores UTC. A bare time would be read in whatever zone the job
        # runs in and select an hour of someone else's traffic.
        raise ValueError(f"{text!r} has no time zone; end it with Z or an offset")
    return t.astimezone(timezone.utc)


def parse_window(window: str) -> tuple[datetime, datetime]:
    """An ISO 8601 interval, ``start/end`` or ``start/PT<n>H<n>M<n>S``, as UTC instants."""
    start_s, sep, rest = window.partition("/")
    if not sep:
        raise ValueError(f"window must be start/end or start/duration, got {window!r}")
    start = _instant(start_s)
    m = _DURATION.match(rest)
    if m and any(m.groups()):
        h, mi, se = (float(g or 0) for g in m.groups())
        end = start + timedelta(hours=h, minutes=mi, seconds=se)
    else:
        end = _instant(rest)
    if end <= start:
        raise ValueError(f"window {window!r} ends before it starts")
    return start, end


class Telemetry(_Section):
    """The collector store (ENG-239), the customer's host, and the window that describes
    the workload. The windows read are the collector's on ``node`` that lie wholly inside
    ``window``."""

    collector: str
    #: The host the endpoint runs on, as the collector names it, e.g. "gitmachine-2".
    node: str
    #: ISO 8601 interval with a time zone, e.g. "2026-11-21T10:00Z/PT1H".
    window: str

    @model_validator(mode="after")
    def _check_window(self) -> Telemetry:
        parse_window(self.window)
        return self


class Gap(_Section):
    #: Planner ceiling manifests (``deploy/collector/calibration/``). Each applies only to
    #: the same config, chip and GPU count. Relative to this file; ``~`` is expanded.
    ceilings: list[str] = Field(default_factory=list)
    #: The manifest's ``config.traffic``, copied as is: the traffic its ceiling was computed
    #: for. Only the text is compared, so the window must have served that traffic.
    ceiling_traffic: str | None = None

    @field_validator("ceilings")
    @classmethod
    def _expand(cls, ceilings: list[str], info: ValidationInfo) -> list[str]:
        return [_path(p, info) for p in ceilings]


class Traffic(_Section):
    #: ``<source>:<path>``, as the traffic stage reads it: mooncake:<jsonl>, burstgpt:<csv>.
    #: The path is relative to this file, ``~`` is expanded, and it is recorded absolute,
    #: so the run says which file it read.
    trace: str

    @field_validator("trace")
    @classmethod
    def _expand(cls, trace: str, info: ValidationInfo) -> str:
        from gitm.traffic.offline import READERS

        kind, sep, path = trace.partition(":")
        if not (sep and kind and path):
            raise ValueError(f"trace must be <source>:<path>, got {trace!r}")
        if kind not in READERS:
            raise ValueError(f"no trace source {kind!r}; use one of {sorted(READERS)}")
        return f"{kind}:{_path(path, info)}"


class SLO(_Section):
    """P99 limits, in seconds. Both or neither."""

    ttft_s: float = Field(gt=0)
    tpot_s: float = Field(gt=0)


class Search(_Section):
    #: How long the search may run: 24h, 90m, 3600s, 1d.
    budget: str = "24h"
    #: Levers to leave out, by name or knob, shell globs allowed.
    skip_levers: list[str] = Field(default_factory=list)
    #: Requests from the trace per measurement; omitted -> the workload's default.
    requests: int | None = Field(None, ge=1)
    validation: int | None = Field(None, ge=1)
    reps: int | None = Field(None, ge=1)
    #: Rank from previous runs on this GPU. Off by default, so a run never stops to ask.
    use_history: bool = False

    @field_validator("budget")
    @classmethod
    def _budget_parses(cls, budget: str) -> str:
        from gitm.scheduler.loop import _parse_budget_s

        _parse_budget_s(budget)  # the loop's own reading, so the two cannot disagree
        return budget


class Apply(_Section):
    #: False: the winner is handed to the customer's operator instead of restarted in (ENG-258).
    restart_allowed: bool = True


class OfflineConfig(_Section):
    target: Target
    telemetry: Telemetry | None = None
    traffic: Traffic | None = None
    gap: Gap = Field(default_factory=Gap)
    slo: SLO | None = None
    objective: Literal["goodput"] = "goodput"
    search: Search = Field(default_factory=Search)
    apply: Apply = Field(default_factory=Apply)

    @model_validator(mode="after")
    def _has_a_workload(self) -> OfflineConfig:
        if self.telemetry is None and self.traffic is None:
            raise ValueError("give telemetry (the collector window to rebuild traffic from) "
                             "or traffic (a trace to search on); there is nothing to search on")
        if self.telemetry is not None and not self.target.chip:
            raise ValueError("target.chip is required with telemetry: a ceiling is matched "
                             'on the chip, e.g. "NVIDIA H200"')
        return self

    @property
    def traffic_spec(self) -> str:
        """What the traffic stage reads. A given trace wins over telemetry."""
        if self.traffic is not None:
            return self.traffic.trace
        assert self.telemetry is not None
        return f"telemetry:{self.telemetry.collector}"


class ConfigError(ValueError):
    """The file is missing, is not YAML, or does not describe a run."""


def _where(loc: tuple[Any, ...]) -> str:
    return ".".join(str(p) for p in loc) or "(top level)"


def parse(doc: Any, *, origin: str = "config", base: str | Path | None = None) -> OfflineConfig:
    """``base`` is the directory relative paths are read from: the config file's, when
    loaded from one; otherwise the working directory."""
    if not isinstance(doc, dict):
        raise ConfigError(f"{origin}: expected a mapping at the top level, "
                          f"got {type(doc).__name__}")
    try:
        return OfflineConfig.model_validate(doc, context={"base": base})
    except ValidationError as exc:
        lines = [f"  {_where(e['loc'])}: {e['msg']}" for e in exc.errors()]
        raise ConfigError(f"{origin} is not a valid offline config:\n" + "\n".join(lines)) \
            from None


def load(path: str | Path) -> OfflineConfig:
    p = Path(path).expanduser()
    try:
        text = p.read_text()
    except OSError as exc:
        raise ConfigError(f"cannot read {p}: {exc.strerror or exc}") from None
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{p} is not YAML: {exc}") from None
    return parse(doc, origin=str(p), base=p.resolve().parent)


def resolved(cfg: OfflineConfig) -> dict[str, Any]:
    """The config with every default filled in, as the run records it."""
    return cfg.model_dump(mode="json")

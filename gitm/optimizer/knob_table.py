"""The knob table (ENG-231): the MVP search's candidates, one per concept and value.

``knob_table.yaml`` holds one row per concept with each engine's flag, a grid, a stage
and the model-filter tags. ``candidates(engine)`` expands it into one ``Candidate`` per
value that engine has, in table order, and ``Candidate.spec()`` gives the
``InterventionSpec`` that ``preconditions.applicable`` gates.

A candidate's ``knob`` and ``value`` are in concept space (vLLM's arg names and
spellings), so the filter's parent and no-op checks read a launch described the same way.
``engine_value`` is what goes on that engine's command line; ``to_concept`` maps a
launch's engine spellings back.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from gitm.kernels.spec import Applicability, InterventionSpec

__all__ = ["ENGINES", "STAGES", "Candidate", "candidates", "defaults", "load_table",
           "to_concept"]

ENGINES = ("sglang", "vllm")
STAGES = ("topology", "kernels", "scheduler", "speculation")
_ROW_KEYS = {"concept", "stage", "lossless", "restart", "sglang", "vllm", "values", "requires",
             "parent", "default"}
_VALUE_KEYS = {"value", "sglang", "vllm", "requires", "with"}


@dataclass(frozen=True)
class Candidate:
    concept: str
    value: Any
    engine: str
    #: The engine's flag and its spelling of the value.
    flag: str
    engine_value: Any
    stage: str
    lossless: bool | str
    restart: str
    requires: dict[str, Any] | None
    parent: dict[str, Any] | None
    #: Other concepts launched with this value, which it can't run without.
    with_args: dict[str, Any] | None = None
    #: ``with_args`` are part of the move, not settings the value needs: a layout change
    #: (DP up with TP down) that keeps the GPU count. They go in the name and are gated
    #: together with the value.
    joint: bool = False

    @property
    def name(self) -> str:
        moved = "".join(f"+{k}={v}" for k, v in (self.with_args or {}).items()) if self.joint else ""
        return f"{self.concept}={self.value}{moved}"

    def spec(self) -> InterventionSpec:
        """The lever the model filter gates. Expected deltas are 0: the table has no prior.

        With ``with_args``, every knob the candidate launches goes in ``knobs``, so the
        no-op check compares all of them: n-gram with 5 draft tokens is a change from a
        launch running n-gram with 3."""
        knobs = {self.concept: self.value, **self.with_args} if self.with_args else {}
        return InterventionSpec(
            name=self.name, summary=f"knob table: {self.flag} {self.engine_value}",
            knob=self.concept, value=self.value, knobs=knobs, expected_delta_mean=0.0,
            expected_delta_lo=0.0, expected_delta_hi=0.0, source="knob_table.yaml (ENG-231)",
            applicability=Applicability(workloads=[f"{self.engine}-decode"],
                                        requires=self.requires, parent=self.parent))


def _path() -> Path:
    return Path(__file__).parent / "knob_table.yaml"


@cache
def load_table(path: str | None = None) -> tuple[dict[str, Any], ...]:
    """The table's rows, checked for shape. A malformed row raises."""
    doc = yaml.safe_load(Path(path or _path()).read_text())
    rows = tuple(doc["knobs"])
    seen: set[str] = set()
    for row in rows:
        c = row.get("concept")
        if not c or c in seen:
            raise ValueError(f"row {c!r}: missing or repeated concept")
        seen.add(c)
        if set(row) - _ROW_KEYS:
            raise ValueError(f"row {c}: unknown keys {sorted(set(row) - _ROW_KEYS)}")
        if row.get("stage") not in STAGES:
            raise ValueError(f"row {c}: stage {row.get('stage')!r} not in {STAGES}")
        if row.get("lossless") not in (True, "numerics"):
            raise ValueError(f"row {c}: lossless must be true or numerics")
        if row.get("restart", "restart") not in ("restart", "rebuild"):
            raise ValueError(f"row {c}: restart must be restart or rebuild")
        if not all(e in row for e in ENGINES):
            raise ValueError(f"row {c}: needs a flag (or null) for each of {ENGINES}")
        if not row.get("values"):
            raise ValueError(f"row {c}: no values")
        if not isinstance(row.get("default", {}), dict) or set(row.get("default", {})) - set(ENGINES):
            raise ValueError(f"row {c}: default must map engines to values")
        for v in row["values"]:
            if isinstance(v, dict) and (set(v) - _VALUE_KEYS or "value" not in v):
                raise ValueError(f"row {c}: bad value entry {v!r}")
    return rows


def candidates(engine: str, path: str | None = None) -> list[Candidate]:
    """Every value ``engine`` has, in table order."""
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}")
    out = []
    for row in load_table(path):
        flag = row[engine]
        if flag is None:
            continue
        for v in row["values"]:
            entry = v if isinstance(v, dict) else {"value": v}
            spelled = entry.get(engine, entry["value"])
            if engine in entry and spelled is None:
                continue  # this engine lacks the value
            requires = {**(row.get("requires") or {}), **(entry.get("requires") or {})}
            out.append(Candidate(
                concept=row["concept"], value=entry["value"], engine=engine, flag=flag,
                engine_value=spelled, stage=row["stage"], lossless=row["lossless"],
                restart=row.get("restart", "restart"), requires=requires or None,
                parent=dict(row["parent"]) if row.get("parent") else None,
                with_args=dict(entry["with"]) if entry.get("with") else None))
    return out


def to_concept(engine: str, args: dict[str, Any], path: str | None = None) -> dict[str, Any]:
    """A launch's args (by concept name, in ``engine``'s spellings) in concept spellings.

    A value the table doesn't spell differently passes through unchanged. A spelling two
    concept values share (SGLang's ``triton`` attention serves MHA and MLA) maps to
    ``None``: can't tell which.
    """
    back: dict[tuple[str, str], set[Any]] = {}
    for c in candidates(engine, path):
        if c.engine_value != c.value:
            back.setdefault((c.concept, str(c.engine_value)), set()).add(c.value)
    out = {}
    for k, v in args.items():
        hit = back.get((k, str(v)))
        out[k] = v if hit is None else hit.pop() if len(hit) == 1 else None
    return out


def defaults(engine: str, path: str | None = None) -> dict[str, Any]:
    """Each concept's default on ``engine``, in concept spellings, where the table has one."""
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}")
    raw = {r["concept"]: r["default"][engine] for r in load_table(path)
           if engine in (r.get("default") or {})}
    return to_concept(engine, raw, path)

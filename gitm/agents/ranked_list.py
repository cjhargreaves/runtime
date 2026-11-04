"""The ranked list the fast loop picks from (ENG-97).

``select_interventions`` already ranks the library for a trace. This module turns that
ranking into the list the loop consumes: it reads each lever's ``lever_class``, ``restart_cost``
and expected delta off the candidate's own ``InterventionSpec`` (ENG-79, #232, added the first
two), drops what the loop must not try, and records why each lever stands where it does.

There is one source of truth: the spec the candidate was built from. ``load_library`` has
already validated those fields, so nothing here re-reads ``library.yaml``. A sweep point
(``expand_relative_candidates`` renames each grid point ``<lever>_x2`` and so on) is a copy of
its lever's spec, so it carries the lever's class and restart cost with it.

* ``lever_class``: 1 accuracy-neutral (in the MVP), 2 changes numerics, 3 post-MVP;
* ``restart_cost``: ``none`` (live engine API), ``restart`` (new engine, weights reused),
  ``rebuild`` (weights re-sharded);
* ``expected_delta_mean``, ``expected_delta_lo``, ``expected_delta_hi``.

Both class fields are optional on the spec so that specs built in code still validate. Strict
by default: a lever with no class, or no restart cost, is left out and listed with that reason,
because ENG-79's rule is that a class is never guessed. ``strict=False`` keeps such levers in,
marked unknown, so a library under edit can still be inspected.

Two things this does not do:

* It does not read live telemetry. The evidence on each entry is what ``select_interventions``
  already carries (the cause that motivated the lever, the ops it is aimed at and the seconds
  above their floor, whether the delta is a prior or measured). Counters from the collector
  (ENG-83) will reach it through that function's ``motivated`` and ``recoverable`` inputs.
* ``cost_weighted`` ordering (expected delta per second of trying) is an option, off by
  default. The tier seconds are planning units from ENG-79's wording (per second, per
  minute, per ten minutes), and whether the loop should rank by them is a policy decision
  for review, not something this code settles.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from gitm.agents.policy import RankedCandidate
from gitm.kernels.spec import InterventionSpec

__all__ = ["RankedEntry", "RankedList", "RESTART_SECONDS", "SCHEMA_VERSION", "rank_for_loop"]

SCHEMA_VERSION = 1
#: Planning units for how long a try takes, from ENG-79: live API, new engine, re-shard.
RESTART_SECONDS = {"none": 1.0, "restart": 60.0, "rebuild": 600.0}


def _problems(spec: InterventionSpec) -> tuple[str, ...]:
    """What is missing from the spec's class fields, empty when both are set."""
    out = []
    if spec.lever_class is None:
        out.append("class_missing")
    if spec.restart_cost is None:
        out.append("restart_cost_missing")
    return tuple(out)


def _range(spec: InterventionSpec) -> tuple[float, float] | None:
    """The library's expected-delta range, or None if either end is not a finite number (the
    spec accepts NaN and infinity, and a list holding one could not be written as JSON)."""
    lo, hi = spec.expected_delta_lo, spec.expected_delta_hi
    return (lo, hi) if math.isfinite(lo) and math.isfinite(hi) else None


@dataclass(frozen=True)
class RankedEntry:
    rank: int
    name: str
    predicted_delta: float
    delta_source: str
    lever_class: int | None
    restart_cost: str | None
    try_cost_s: float | None
    expected_delta_range: tuple[float, float] | None
    motivated_by: str | None
    targets: tuple[tuple[str, float], ...]
    demoted: bool
    #: One line per reason the lever stands here, built only from what the ranking carries.
    why: tuple[str, ...]


@dataclass
class RankedList:
    entries: list[RankedEntry]
    #: ``(name, reason)`` for each lever left out, in the ranking's order.
    excluded: list[tuple[str, str]]
    strict: bool
    cost_weighted: bool
    mvp_classes: tuple[int, ...]
    assumptions: tuple[str, ...] = field(default=(
        "evidence is what select_interventions carried; no live counters are read here",
        "restart_cost tier seconds are planning units, not measurements",
    ))

    @property
    def top(self) -> list[str]:
        return [e.name for e in self.entries]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema_version"] = SCHEMA_VERSION
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)


def _why(c: RankedCandidate, rng: tuple[float, float] | None,
         causes: Sequence[Any] = ()) -> tuple[str, ...]:
    lines = [f"predicted delta {c.predicted_delta:+.3f} from {c.delta_source}"]
    if c.motivated_by:
        lines.append(f"this run showed {c.motivated_by}, which argues for it")
        note = next((x.note for x in causes if x.signal == c.motivated_by), None)
        if note:
            lines.append(f"counters: {note}")
    if c.targets:
        ops = ", ".join(f"{op} ({s:.3f}s above floor)" for op, s in c.targets[:3])
        lines.append(f"aimed at ops losing time in this run: {ops}")
    if c.demoted:
        lines.append("demoted: its own record both won and lost")
    if rng is not None:
        lines.append(f"library range {rng[0]:+.2f} to {rng[1]:+.2f}")
    return tuple(lines)


def rank_for_loop(
    ranked: Sequence[RankedCandidate],
    *,
    top_n: int | None = None,
    mvp_classes: Iterable[int] = (1,),
    strict: bool = True,
    cost_weighted: bool = False,
    causes: Sequence[Any] = (),
) -> RankedList:
    """The list the loop consumes, from ``select_interventions``'s output.

    ``ranked`` keeps its order unless ``cost_weighted``. A lever is left out, with the reason,
    when the ranking rejected it, when it has nothing left to change (``baseline_noop``), when
    its predicted delta is NaN or infinite, when its class is outside ``mvp_classes``, or, under ``strict``, when its class or restart cost
    is missing. Class and restart cost come from each candidate's own spec, so a sweep point
    (``<lever>_x2``) has its lever's. ``top_n=0`` gives an empty list, and a negative ``top_n``
    is refused.
    ``causes`` (objects with ``signal`` and ``note``, such as the scheduler causes) adds each
    motivated lever's cause note, which carries the counters, to its ``why``.
    """
    if top_n is not None and top_n < 0:
        raise ValueError(f"top_n must be >= 0, got {top_n}")
    classes = tuple(mvp_classes)
    kept: list[RankedCandidate] = []
    excluded: list[tuple[str, str]] = []
    for c in ranked:
        spec = c.spec
        problems = _problems(spec)
        if c.rejected_reason is not None:
            excluded.append((spec.name, f"rejected:{c.rejected_reason}"))
        elif c.baseline_noop is not None:
            excluded.append((spec.name, f"baseline_noop:{c.baseline_noop}"))
        elif not math.isfinite(c.predicted_delta):
            excluded.append((spec.name, "non_finite_delta"))
        elif strict and problems:
            excluded.append((spec.name, ",".join(problems)))
        elif spec.lever_class is not None and spec.lever_class not in classes:
            excluded.append((spec.name, f"class_{spec.lever_class}_outside_mvp"))
        else:
            kept.append(c)

    def cost(c: RankedCandidate) -> float | None:
        rc = c.spec.restart_cost
        return RESTART_SECONDS[rc] if rc else None

    if cost_weighted:
        unknown = max(RESTART_SECONDS.values())  # an unknown cost is priced as the worst tier
        def order(c: RankedCandidate) -> tuple[bool, bool, float]:
            """Best first: expected to help, then demoted ones, then known losers (a negative
            predicted delta), which no cost makes worth trying ahead of the rest.
            Within a tier, more delta per second of trying goes first; among losers, the
            smallest loss does."""
            d = c.predicted_delta  # finite: non-finite ones were left out above
            if d < 0:
                return (True, c.demoted, -d)
            return (False, c.demoted, -(d / (cost(c) or unknown)))

        kept.sort(key=order)

    entries = []
    for rank, c in enumerate(kept[:top_n] if top_n is not None else kept, start=1):
        rng = _range(c.spec)
        entries.append(RankedEntry(
            rank=rank, name=c.spec.name, predicted_delta=c.predicted_delta,
            delta_source=c.delta_source, lever_class=c.spec.lever_class,
            restart_cost=c.spec.restart_cost, try_cost_s=cost(c),
            expected_delta_range=rng, motivated_by=c.motivated_by, targets=c.targets,
            demoted=c.demoted, why=_why(c, rng, causes)))
    return RankedList(entries, excluded, strict, cost_weighted, classes)

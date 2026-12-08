"""What every offline stage hands back, and where it is written.

ENG-73 asks for the six MVP stages behind one command with explicit inputs and
outputs, and for any handoff that cannot run yet to be named with its owner.
So a stage never just returns or raises: it returns a :class:`StageResult`
saying which of four things happened, and the pipeline writes it to
``<run dir>/<NN>-<stage>.json`` before the next stage starts. A run that stops
half way still leaves every stage it reached on disk.

    ok        it ran and produced its outputs
    blocked   the piece it needs is not built yet; ``owner`` and ``issue`` say whose
    skipped   it could not start because a stage it reads from did not produce
    failed    it ran and raised; ``note`` carries the error
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

OK = "ok"
BLOCKED = "blocked"
SKIPPED = "skipped"
FAILED = "failed"
STATUSES = (OK, BLOCKED, SKIPPED, FAILED)


@dataclass
class StageResult:
    stage: str
    status: str
    #: What the stage read, as written into the run: paths, specs, settings.
    inputs: dict[str, Any] = field(default_factory=dict)
    #: What it produced for the stages after it.
    outputs: dict[str, Any] = field(default_factory=dict)
    note: str | None = None
    #: Set on ``blocked``: who is building the missing piece, under which issue.
    owner: str | None = None
    issue: str | None = None

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        if self.status == BLOCKED and not (self.owner and self.issue):
            # The point of ENG-73's "named with an owner": a blocked stage that
            # names nobody is a gap nobody is closing.
            raise ValueError(f"blocked stage {self.stage!r} must name an owner and an issue")

    @property
    def ok(self) -> bool:
        return self.status == OK

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def blocked(stage: str, *, owner: str, issue: str, note: str,
            inputs: dict[str, Any] | None = None) -> StageResult:
    return StageResult(stage, BLOCKED, inputs=dict(inputs or {}), note=note,
                       owner=owner, issue=issue)


def skipped(stage: str, *, needs: str, why: str) -> StageResult:
    return StageResult(stage, SKIPPED, note=f"needs {needs}: {why}")


def write(result: StageResult, run_dir: Path, index: int) -> Path:
    path = run_dir / f"{index:02d}-{result.stage}.json"
    path.write_text(json.dumps(result.to_json(), indent=2, default=str) + "\n")
    return path

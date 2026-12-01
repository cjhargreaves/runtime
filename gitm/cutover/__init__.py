"""Deployable canary → candidate cutover: drain/swap proxy + ENG-81 health gate.

Clients talk to the proxy. Promote flips the upstream to a ready canary;
in-flight requests finish on the old engine. Rollback flips back the same way.
ENG-81 ``healthy`` is checked before and after each swap and written into an
ENG-72-shaped run record.
"""

from __future__ import annotations

from gitm.cutover.record import append_cutover_event, new_run_record
from gitm.cutover.switch import CutoverError, promote, rollback, run_demo

__all__ = [
    "CutoverError",
    "append_cutover_event",
    "new_run_record",
    "promote",
    "rollback",
    "run_demo",
]

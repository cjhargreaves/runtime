"""Deployable canary → candidate cutover: drain/swap proxy + ENG-81 health gate.

Clients talk to the proxy. Promote flips the upstream to a ready canary;
in-flight requests finish on the old engine. Rollback flips back the same way.
ENG-81 ``healthy`` is checked before each swap and written into an
ENG-72-shaped run record. :func:`gitm.cutover.verify.verify_gain` adds the
one-shot customer-side gain check on top of promote/rollback.
"""

from __future__ import annotations

from gitm.cutover.record import append_cutover_event, new_run_record, set_gain_verify
from gitm.cutover.switch import CutoverError, promote, rollback, run_demo
from gitm.cutover.verify import GainWindow, VerifyResult, verify_gain

__all__ = [
    "CutoverError",
    "GainWindow",
    "VerifyResult",
    "append_cutover_event",
    "new_run_record",
    "promote",
    "rollback",
    "run_demo",
    "set_gain_verify",
    "verify_gain",
]

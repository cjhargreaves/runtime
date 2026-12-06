"""The offline loop as the six restart-first MVP stages (ENG-73).

``pipeline`` runs them in order behind one run ID; each stage is its own module
with explicit inputs and outputs (``stages.StageResult``). The search itself is
the existing loop in :mod:`gitm.scheduler.loop`, unchanged.
"""

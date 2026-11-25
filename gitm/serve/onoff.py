"""Decide one live lever on one engine by flipping it on and off (ENG-183).

Each pair is an "off" window on the baseline and an "on" window with the lever
moved, in the order off on | on off | off on, so a pair costs one flip. The
rules and their numbers are Andrew's, from ENG-177:

* A pair only counts when both windows saw similar traffic
  (:func:`gitm.traffic.shift.pair_distance`). More than ``max_dropped`` pairs
  that don't is inconclusive: the traffic moved.
* An "on" window far worse than its "off" window reverts at once, with no
  statistics (:func:`guard`). This runs on every pair, similar traffic or not, empty or not.
* At 10, 15 and 20 counted pairs the runner looks at the mean change in the
  window score, as a fraction of the mean "off" score. Past
  ``max(min_gain, z * standard error)`` it keeps the lever, unless output
  tokens per second fell by more than ``max(tok_s_floor, z * its SE)``; past the same bar
  the other way it reverts, and after the last check it is inconclusive.

Inconclusive reverts. If anything raises mid-run the engine is put back on the
baseline before the error goes up.

:class:`Rules` holds the rules alone and is fed one pair at a time.
:func:`decide` runs them on an engine that is serving, through two callables:

* ``apply(levers)`` moves the engine to ``levers`` (baseline plus the lever, or
  the baseline alone). :func:`live_apply` wraps
  :func:`gitm.serve.live_levers.request_levers` and always passes the baseline
  as ``fallback``, so a timeout lands back on the baseline, not on the launch
  values.
* ``run_window(flipped)`` serves one window and returns the traffic that arrived
  in it and its numbers. ``flipped`` says the lever moved just before it, so the
  window has to drop its settle period first.

Traffic has to be flowing before ``decide`` starts: an idle engine never
answers ``apply``, so every flip would time out.

Not here yet: the score is whatever ``run_window`` returns (goodput), not
``goodput_verdict`` (#251, not merged), and ENG-177's tipping check, 6 h cap
and no-retry-on-the-same-traffic rule belong to the loop that calls this.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gitm.serve.live_levers import LIVE_LEVERS, _write_json, request_levers
from gitm.traffic.shift import SIMILAR, TrafficProfile, pair_distance

KEPT = "kept"
REVERTED = "reverted"
INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Window:
    profile: TrafficProfile
    #: What the verdict is on, higher is better (goodput).
    score: float
    #: For the revert guard. A check is skipped when either window has no number.
    tok_s: float | None = None
    ttft_p99_s: float | None = None
    tpot_p99_s: float | None = None
    failed: int = 0


@dataclass(frozen=True)
class OnOffConfig:
    """The numbers in ENG-177's table."""

    checks: tuple[int, ...] = (10, 15, 20)
    z: float = 2.5
    min_gain: float = 0.02
    max_dropped: int = 5
    #: 20 counted pairs, 5 dropped, and the flip back. The opening request, which only
    #: confirms the baseline, is not a flip.
    flip_budget: int = 26
    cutoff: float = 0.25
    revert_tok_s_ratio: float = 0.70
    revert_ttft_p99_ratio: float = 2.5
    revert_tpot_p99_ratio: float = 5.0
    revert_extra_failures: int = 2
    #: A keep also needs mean output tok/s within max(this, z x its SE) of the off windows.
    tok_s_floor: float = 0.0025
    #: A P99 only trips the guard when it is also past its SLO (0 = no SLO set).
    ttft_slo_s: float = 0.0
    tpot_slo_s: float = 0.0

    def __post_init__(self) -> None:
        if not self.checks or list(self.checks) != sorted(set(self.checks)) or self.checks[0] < 2:
            raise ValueError("checks must be increasing pair counts, the first at least 2")
        if self.flip_budget < 3:
            raise ValueError("flip_budget must allow one pair and the flip back")


def guard(off: Window, on: Window, config: OnOffConfig) -> str | None:
    """Why this "on" window reverts the lever at once, or None."""
    c = config
    if None not in (off.tok_s, on.tok_s) and on.tok_s < c.revert_tok_s_ratio * off.tok_s:
        return f"throughput below {c.revert_tok_s_ratio:g}x off"
    if None not in (off.ttft_p99_s, on.ttft_p99_s) and on.ttft_p99_s > max(
            c.ttft_slo_s, c.revert_ttft_p99_ratio * off.ttft_p99_s):
        return f"TTFT P99 above {c.revert_ttft_p99_ratio:g}x off"
    if None not in (off.tpot_p99_s, on.tpot_p99_s) and on.tpot_p99_s > max(
            c.tpot_slo_s, c.revert_tpot_p99_ratio * off.tpot_p99_s):
        return f"TPOT P99 above {c.revert_tpot_p99_ratio:g}x off"
    if on.failed - off.failed >= c.revert_extra_failures:
        return f"{on.failed - off.failed} more failed requests than off"
    return None


class Rules:
    """ENG-177's rules, fed one pair at a time."""

    def __init__(self, config: OnOffConfig | None = None) -> None:
        self.config = config or OnOffConfig()
        self.pairs: list[dict[str, Any]] = []
        self.dropped = 0
        self._score: list[tuple[float, float]] = []  # (off, on) of each counted pair
        self._tok_s: list[tuple[float, float]] = []

    @property
    def counted(self) -> int:
        return len(self._score)

    def effect(self) -> tuple[float, float]:
        """Mean change over the counted pairs, as a fraction of the mean off score, and its SE."""
        return _change(self._score)

    def add(self, off: Window, on: Window) -> tuple[str, str] | None:
        """Take one pair. Returns ``(verdict, reason)`` once the rules reach one."""
        c = self.config
        pair: dict[str, Any] = {"off": off.score, "on": on.score, "counted": False}
        self.pairs.append(pair)
        try:
            pd = pair_distance(off.profile, on.profile, cutoff=c.cutoff)
            pair.update(pd.ledger_fields())
        except ValueError as e:  # a window with no requests
            pd = None
            pair["void"] = str(e)
        # On every on window, whatever the traffic did. An empty one is a collapse too.
        tripped = guard(off, on, c)
        if tripped:
            pair["guard"] = tripped
            return REVERTED, f"revert guard: {tripped}"
        if pd is None or pd.verdict != SIMILAR:
            return self._drop()
        pair["counted"] = True
        self._score.append((off.score, on.score))
        if off.tok_s is not None and on.tok_s is not None:
            self._tok_s.append((off.tok_s, on.tok_s))
        if self.counted not in c.checks:
            return None
        mean, se = self.effect()
        bar = max(c.min_gain, c.z * se)
        if mean >= bar and self._throughput_held():
            return KEPT, f"gain past max({c.min_gain:g}, {c.z:g} x SE) at {self.counted} pairs"
        if mean <= -bar:
            return REVERTED, f"loss past max({c.min_gain:g}, {c.z:g} x SE) at {self.counted} pairs"
        if self.counted == c.checks[-1]:
            return INCONCLUSIVE, f"no clear change after {self.counted} pairs"
        return None

    def _throughput_held(self) -> bool:
        """Output tok/s did not fall past the floor. Not checked when no window reports it."""
        if not self._tok_s:
            return True
        if len(self._tok_s) < self.counted:  # too few readings to say it held
            return False
        mean, se = _change(self._tok_s)
        return mean >= -max(self.config.tok_s_floor, self.config.z * se)

    def _drop(self) -> tuple[str, str] | None:
        self.dropped += 1
        if self.dropped > self.config.max_dropped:
            return INCONCLUSIVE, f"traffic moved: {self.dropped} pairs dropped"
        return None


def _change(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    """Mean of (on - off) / mean(off) over ``pairs``, and its standard error."""
    base = statistics.fmean(off for off, _ in pairs) if pairs else 0.0
    if base <= 0:
        return math.nan, math.nan
    r = [(on - off) / base for off, on in pairs]
    se = statistics.stdev(r) / math.sqrt(len(r)) if len(r) > 1 else math.inf
    return statistics.fmean(r), se


def live_apply(path: str | Path, baseline: Mapping[str, int], *, dp_size: int = 1,
               timeout_s: float = 10.0) -> Callable[[Mapping[str, int]], None]:
    """An ``apply`` that goes through the live path and falls back to ``baseline``."""
    def apply(levers: Mapping[str, int]) -> None:
        request_levers(path, levers, dp_size=dp_size, timeout_s=timeout_s, fallback=baseline)
    return apply


def decide(lever: str, value: int, baseline: Mapping[str, int], *,
           apply: Callable[[Mapping[str, int]], None], run_window: Callable[[bool], Window],
           config: OnOffConfig | None = None) -> dict[str, Any]:
    """Flip ``lever`` between the baseline and ``value`` until the rules reach a verdict.

    Leaves the engine on the baseline plus the lever when kept, on the baseline
    otherwise. ``levers_now`` in the result is None when the last request timed
    out and the state is not known. Returns the result :func:`ledger_block` turns into a ledger row.
    """
    if lever not in LIVE_LEVERS:
        raise ValueError(f"{lever} cannot move live; live levers are {LIVE_LEVERS}")
    if baseline.get(lever) == value:
        raise ValueError(f"{lever} is already {value} on the baseline")
    rules = Rules(config)
    budget = rules.config.flip_budget
    off_levers = dict(baseline)
    on_levers = {**baseline, lever: value}
    flips = timeouts = 0
    opening = True
    now: dict[str, int] | None = None  # what the engine is on, when known
    stop: tuple[str, str] | None = None

    def window(levers: dict[str, int]) -> Window | None:
        """One window on ``levers``, moving the engine there first if it isn't."""
        nonlocal flips, timeouts, now, opening
        flipped = now != levers
        if flipped:
            if flips + 1 >= budget:  # the last flip is for the way back
                return None
            flips += 0 if opening else 1
            opening = False
            try:
                apply(levers)
            except TimeoutError:
                # Usually the file was reset to the baseline, but a timeout waiting for
                # another writer's lock writes nothing. Don't assume; restore at the end.
                timeouts += 1
                now = None
                return None
            now = levers
        return run_window(flipped)

    order = (off_levers, on_levers)
    try:
        while stop is None and flips + 1 < budget:
            first, second = order
            a = window(first)
            b = window(second) if a else None
            order = (second, first)
            if a is None or b is None:
                continue  # a timed-out pair is void
            stop = rules.add(a, b) if first is off_levers else rules.add(b, a)
    except BaseException:
        # Never leave an unproven lever on. Best effort: the original error matters more.
        try:
            apply(off_levers)
        except Exception:
            pass
        raise

    verdict, reason = stop or (INCONCLUSIVE, "ran out of flips")
    final = on_levers if verdict == KEPT else off_levers
    final_error = None
    if now != final:
        flips += 1
        try:
            apply(final)
        except TimeoutError as e:
            # Usually the fallback put the engine on the baseline, but a timeout waiting
            # for another writer's lock writes nothing. Say unknown.
            final, final_error = None, str(e)
        except ValueError as e:  # refused: the engine did not move, so ask for the baseline
            final, final_error = off_levers, str(e)
            try:
                apply(off_levers)
            except Exception:
                pass
        except Exception:  # anything else: same best effort as mid-run, then the error
            try:
                apply(off_levers)
            except Exception:
                pass
            raise
    if verdict == KEPT and final_error:
        # "kept" in the ledger has to mean the lever is on.
        verdict = INCONCLUSIVE
        reason = f"{reason}, but the lever could not be left on: {final_error}"
    return outcome(lever, value, baseline, rules, verdict, reason, levers_now=final,
                  flips=flips, timeouts=timeouts, final_apply_error=final_error)


def outcome(lever: str, value: int, baseline: Mapping[str, int], rules: Rules, verdict: str,
            reason: str, **more: Any) -> dict[str, Any]:
    mean, se = rules.effect()
    return {
        "lever": lever, "knob_values": {lever: value}, "baseline_config": dict(baseline),
        "effect": mean, "noise_floor": se, "pairs_counted": rules.counted,
        "pairs_dropped": rules.dropped, "pairs": rules.pairs, "verdict": verdict,
        "reason": reason, **more,
    }


def ledger_block(result: Mapping[str, Any], *, gpu_sku: str, traffic: Mapping[str, Any],
                 metric: str = "goodput") -> dict[str, Any]:
    """The ``ledger`` block for ``verdict.json``, in the shape Isaiah asked for (ENG-179)."""
    keys = ("lever", "knob_values", "baseline_config", "effect", "noise_floor", "flips",
            "verdict")
    block = {k: result[k] for k in keys}
    for k in ("effect", "noise_floor"):  # none counted, or one pair: JSON has no NaN
        if not math.isfinite(block[k]):
            block[k] = None
    return {
        **block, "gpu_sku": gpu_sku, "traffic": dict(traffic),
        "metric": {"name": metric, "direction": "higher_is_better"},
        "pairs": result["pairs"],
    }


def write_verdict(path: str | Path, result: Mapping[str, Any], **ledger: Any) -> None:
    path = Path(path)
    data = json.loads(path.read_text()) if path.exists() else {}
    data["ledger"] = ledger_block(result, **ledger)
    _write_json(path, data)

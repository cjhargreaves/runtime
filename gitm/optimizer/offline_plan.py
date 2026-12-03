"""Offline plan (ENG-232): the restart search's candidates, in order.

The search (ENG-237/243) runs the A/Bs: every candidate once, a kept config becomes the
baseline, a failed one rolls back. This module gives it the candidates and their order,
ranked once from the baseline's telemetry; the search doesn't call back in. By default
nothing is capped: every candidate that passes the filter is in the order, and the order
decides what a search that stops early gets to. For each knob-table candidate (ENG-231):

1. **Filter** (ENG-225): ``preconditions.applicable`` on the candidate's lever, plus two
   layout checks it doesn't have: DP replicas need TP x DP GPUs, and DCP must divide TP.
   A reject keeps its reason.
2. **Steps:** a numeric knob takes the next ``MAX_STEPS`` grid values from its launch
   value, up or down (the knob table's "2-3 values moving from the launch value").
   **Layout moves:** a launch with TP > 1 also gets DP up with TP down by the same factor
   (TP 8 -> TP 4 x DP 2, TP 2 x DP 4, TP 1 x DP 8), one joint candidate each, so the GPU
   count stays put. Neither knob can make that move alone on a full node.
3. **Suggest:** signatures (ENG-226) only suggest an order; they never keep a candidate
   out. A candidate's score is the sum, over fired signatures that motivate this knob in
   this direction, of strength x the share of misses on the signature's SLO side, times
   the goodput gate, less ``STEP_COST`` for each grid step past the first.
4. **Order** within a stage: candidates a fired cause suggests first, then those only a
   flag suggests (overloaded: it shows every queue-side cause, so it never outranks one),
   each by score; then the rest, nearest change first (fewest grid steps), then table
   order.
5. **Stages** in order: topology, kernel backends, scheduler launch values, speculation,
   then the other kernel knobs (see 6). Keeps
   chain in the search, and topology changes what the later stages see, so stage order
   holds. ``per_stage`` and ``max_abs`` cap the list for a caller with a budget; by
   default there is none. Each A/B is two launches.
6. **Kernels** have no telemetry signal. Backend selectors (``KERNEL_FIRST``: attention
   and MoE backends) keep the kernels stage's place, in table order: the backend sets most
   of an op's time, and every kernel win on the labeled screens was a backend (Humming x4
   on K2.6, FlashInfer on DeepSeek V4). The other kernel knobs (fusions, linear backends,
   CUDA-graph modes, ...) have neither a signal nor a win on the screens, so they go last,
   after speculation. Pass the backend the engine
   resolved ``auto`` to (vLLM logs "Using X attention backend") so the no-op check drops
   it; with ``None`` the first kernel candidate may repeat the engine's own pick, and says
   so.

``launch_args`` describes the launch by the knob table's concept names; engine spellings
are read back with ``knob_table.to_concept``. A concept left out is "can't tell": its
parent and no-op checks pass, and a numeric knob with no launch value can't take a step.
Say ``None`` for an unset knob: it reads as the engine's default where the table has one.

Post-MVP: re-ranking after each keep, skipping ledger losers (ENG-179), ordering kernels
by measured kernel-family time (the collector doesn't store traces), cost per node-hour
inside a stage (ENG-227), screening the candidates past a budget.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from gitm.agents.signatures import CAUSE, FIRED, SignatureReport
from gitm.optimizer.knob_table import STAGES, Candidate, defaults, to_concept
from gitm.optimizer.preconditions import GateContext, applicable

__all__ = ["KERNEL_FIRST", "MAX_STEPS", "SIDE", "STEP_COST", "Plan", "PlannedAB",
           "format_plan", "plan_pass"]

MAX_STEPS = 3
#: Kernel knobs that pick the backend for a whole op family. They go first in the kernels
#: stage; the rest (fusions, linear backends, CUDA-graph modes, ...) follow.
KERNEL_FIRST = ("attention_backend", "moe_backend")
STEP_COST = 0.1
#: The SLO side each signature acts on; ``None``: both.
SIDE: dict[str, str | None] = {"overloaded": "ttft", "small_batch_decode": "tpot",
                               "kv_capacity": None, "moe_imbalance": "tpot",
                               "host_bound": "tpot"}


@dataclass
class PlannedAB:
    stage: str
    candidate: Candidate
    score: float
    reasons: list[str]
    #: A kernel candidate: no telemetry signal, ordered by kind and table order.
    explore: bool = False
    #: Grid steps from the launch value (1 for a categorical value).
    steps: int = 1
    #: A fired cause (not only a flag) is among the signatures that suggest it.
    by_cause: bool = False

    @property
    def suggested(self) -> bool:
        """A signature argues for it (net of the gate and step cost)."""
        return self.score > 0

    @property
    def tier(self) -> int:
        """0: a cause suggests it. 1: only a flag does. 2: nothing does."""
        return 0 if self.suggested and self.by_cause else 1 if self.suggested else 2


@dataclass
class Plan:
    engine: str
    #: The candidates in order, one A/B each.
    abs: list[PlannedAB]
    #: Candidates the model filter rejected, with its reason.
    rejected: list[tuple[Candidate, str]] = field(default_factory=list)
    #: Candidates that passed the filter but aren't in the order, with why (no launch value
    #: to step from, too many grid steps, or past a cap the caller set).
    unplanned: list[tuple[Candidate, str]] = field(default_factory=list)

    @property
    def launches(self) -> int:
        return 2 * len(self.abs)

    def node_hours(self, launch_to_ready_s: float, arm_s: float) -> float:
        """Worst case (every candidate A/B'd), from this model's measured times."""
        return self.launches * (launch_to_ready_s + arm_s) / 3600


def _numeric(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _number(v: Any) -> Any:
    """A numeric string from a command line ("8192") as a number; anything else as is."""
    if isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return v
    return v


#: Layout knobs: the launch's GPU count is their product (unset PP and prefill CP are 1).
_LAYOUT = ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
           "prefill_context_parallel_size")


def _tp_unfit(tp: float, ctx: GateContext, dcp: Any, attn_dp: Any) -> str | None:
    """Why a TP size can't hold this model with this DCP and attention DP, or None."""
    kv = ctx.num_kv_heads
    if ctx.is_mla is False and kv:
        if (tp > kv and tp % kv) or (tp < kv and kv % tp):
            return f"TP {tp:g} doesn't split {kv} KV heads evenly"
    if _numeric(dcp):
        if dcp > tp or tp % dcp:
            return f"DCP {dcp:g} doesn't divide TP {tp:g}"
        if ctx.is_mla is False and kv and dcp > max(1, tp // kv):
            return f"DCP {dcp:g} over TP {tp:g} / {kv} KV heads"
    if _numeric(attn_dp) and (attn_dp > tp or tp % attn_dp):
        return f"attention DP {attn_dp:g} doesn't divide TP {tp:g}"
    return None


def _now(knob: str, launch: Mapping[str, Any], ctx: GateContext) -> Any:
    """The launch's value: the engine's report on the gate context, else the launch args."""
    have = getattr(ctx, knob, None)
    return have if have else launch.get(knob)


def _unrunnable(c: Candidate, launch: Mapping[str, Any], ctx: GateContext) -> str | None:
    """Why this layout can't launch, or None (it can, or can't tell).

    The layout is the engine's report on the gate context, else the launch args, with this
    candidate's knobs changed (both of a joint layout move). TP x PP x DP x prefill CP must
    fit the run's GPUs, and TP must split the KV heads and be divisible by DCP and attention
    DP; on a non-MLA model DCP can't exceed TP / KV heads.
    """
    moved = {c.concept: c.value, **((c.with_args or {}) if c.joint else {})}
    if any(k in _LAYOUT for k in moved):
        lay = {k: _now(k, launch, ctx) for k in _LAYOUT}
        for k in ("pipeline_parallel_size", "prefill_context_parallel_size"):
            lay[k] = lay[k] or 1
        lay.update({k: v for k, v in moved.items() if k in _LAYOUT})
        if all(_numeric(v) for v in lay.values()):
            need = 1
            for v in lay.values():
                need *= v
            if need > ctx.num_gpus:
                return (f"the layout needs {need:g} GPUs at {c.name}; "
                        f"the run has {ctx.num_gpus}")
    shape = {k: _now(k, launch, ctx)
             for k in ("tensor_parallel_size", "decode_context_parallel_size", "attn_dp_size")}
    if not any(k in shape for k in moved):
        return None
    shape.update({k: v for k, v in moved.items() if k in shape})
    tp = shape["tensor_parallel_size"]
    if not _numeric(tp):
        return None
    return _tp_unfit(tp, ctx, shape["decode_context_parallel_size"], shape["attn_dp_size"])


def _direction(c: Candidate, grid: list[float],
               launch: Mapping[str, Any]) -> tuple[str, int] | None:
    """``(up|down, grid steps)`` for a numeric knob within ``MAX_STEPS`` of launch,
    ``(value, 1)`` for a categorical one, or None (too far, or no launch value)."""
    if not _numeric(c.value):
        return str(c.value), 1
    now = launch.get(c.concept)
    if not _numeric(now):
        return None
    above = sorted(g for g in set(grid) if g > now)
    below = sorted((g for g in set(grid) if g < now), reverse=True)
    for way, side in (("up", above), ("down", below)):
        if c.value in side[:MAX_STEPS]:
            return way, side.index(c.value) + 1
    return None


def _layout_moves(cands: list[Candidate], launch: Mapping[str, Any],
                  ctx: GateContext) -> list[Candidate]:
    """``cands`` with DP-up / TP-down joint moves added after the last DP value.

    From a launch at TP t x DP d, each factor k that divides t gives TP t/k x DP d*k, built
    from the DP row (so it's a ``data_parallel_size`` step, which overloaded motivates). The
    filter still gates both knobs: weights at the smaller TP, KV heads, DCP.
    """
    tp, dp = (_now(k, launch, ctx) for k in ("tensor_parallel_size", "data_parallel_size"))
    dp = dp or 1
    rows = [i for i, c in enumerate(cands) if c.concept == "data_parallel_size"]
    if not rows or not _numeric(tp) or not _numeric(dp) or tp <= 1:
        return cands
    template = cands[rows[0]]
    # DP sizes are plain numbers on both engines, so the flag's value is the new size too
    # (the template's engine_value is its own DP value).
    moves = [replace(template, value=int(dp * k), engine_value=int(dp * k),
                     with_args={"tensor_parallel_size": int(tp // k)}, joint=True)
             for k in (2, 4, 8, 16) if k <= tp and tp % k == 0]
    return cands[:rows[-1] + 1] + moves + cands[rows[-1] + 1:]


def _score(c: Candidate, way: str, steps: int,
           report: SignatureReport) -> tuple[float, list[str], bool]:
    """Score, reasons, and whether a fired cause (not only a flag) is among them."""
    total, why, by_cause = 0.0, [], False
    for s in report.signatures:
        if s.status != FIRED or f"{c.concept}:{way}" not in s.motivates:
            continue
        if s.name not in SIDE:
            raise KeyError(f"no SLO side for signature {s.name!r}; add it to SIDE")
        side = SIDE[s.name]
        share = 1.0 if side is None or report.side_share is None else report.side_share[side]
        total += s.strength * share
        by_cause = by_cause or s.kind == CAUSE
        why.append(f"{s.name} {s.strength:.2f}" + (f" x {side} share {share:.2f}"
                                                   if side and report.side_share else "")
                   + ("" if s.kind == CAUSE else " (flag: after any cause)"))
    if why and report.gate is not None:
        total *= report.gate
        why.append(f"x gate {report.gate:.2f}")
    if why and steps > 1:
        total -= STEP_COST * (steps - 1)
        why.append(f"- {STEP_COST * (steps - 1):.1f} for {steps} grid steps")
    return total, why, by_cause


def plan_pass(
    candidates: Iterable[Candidate],
    ctx: GateContext,
    report: SignatureReport,
    launch_args: Mapping[str, Any],
    *,
    per_stage: int | None = None,
    max_abs: int | None = None,
) -> Plan:
    """The candidates in order. ``ctx.launch_args`` is set from ``launch_args``.

    ``per_stage`` and ``max_abs`` cap the list for a caller with a budget; ``None`` (the
    default) keeps every candidate.
    """
    cands = list(candidates)
    engines = {c.engine for c in cands}
    if len(engines) != 1:
        raise ValueError(f"candidates from {len(engines)} engines; a plan is one engine")
    engine = cands[0].engine
    unset = defaults(engine)
    # The caller's None is "unset": the engine default. A spelling to_concept can't place
    # comes back None too, but that one stays can't tell.
    passed = dict(launch_args)
    spelled = to_concept(engine, {k: v for k, v in passed.items() if v is not None})
    launch_args = {k: unset.get(k) if v is None else _number(spelled[k])
                   for k, v in passed.items()}
    ctx = replace(ctx, launch_args=launch_args)
    cands = _layout_moves(cands, launch_args, ctx)
    grids: dict[str, list[float]] = {}
    for c in cands:
        if _numeric(c.value):
            grids.setdefault(c.concept, []).append(c.value)

    plan = Plan(engines.pop(), [])
    scored: dict[str, list[PlannedAB]] = {s: [] for s in STAGES}
    for c in cands:
        _, why = applicable(c.spec(), ctx)
        why = why or _unrunnable(c, launch_args, ctx) or ""
        if why:
            plan.rejected.append((c, why))
            continue
        if c.stage == "kernels":  # the filter's no-op check already dropped the launch value
            first = c.concept in KERNEL_FIRST
            why = ["kernel: no telemetry signal; " + ("a backend selector, so in the kernels "
                                                       "stage" if first else
                                                       "not a backend, so last") + ", table order"]
            if first and launch_args.get(c.concept) is None:
                why.append(f"the launch's {c.concept} is auto and unread, so this may be "
                           "the engine's own pick")
            scored["kernels"].append(PlannedAB("kernels", c, 0.0, why, explore=True))
            continue
        step = _direction(c, grids.get(c.concept, []), launch_args)
        if step is None:
            plan.unplanned.append((c, f"no launch value, or over {MAX_STEPS} grid steps from it"))
            continue
        score, reasons, by_cause = _score(c, *step, report)
        if not reasons:
            reasons = [f"no signature suggests it: {step[1]} grid step(s), table order"]
        scored[c.stage].append(PlannedAB(c.stage, c, score, reasons, steps=step[1],
                                         by_cause=by_cause))

    later: list[PlannedAB] = []
    for stage in STAGES:
        # Stable sort, so table order breaks the last ties.
        ranked = sorted(scored[stage], key=lambda ab: (ab.tier,
                                                       -ab.score if ab.suggested else ab.steps))
        if stage == "kernels":
            # Backend selectors here; the other kernel knobs wait for the end.
            later = [ab for ab in ranked if ab.candidate.concept not in KERNEL_FIRST]
            ranked = [ab for ab in ranked if ab.candidate.concept in KERNEL_FIRST]
        for ab in ranked:
            if per_stage is not None and sum(a.stage == stage for a in plan.abs) >= per_stage:
                plan.unplanned.append((ab.candidate, f"past {per_stage} A/Bs in {stage}"))
            elif max_abs is not None and len(plan.abs) >= max_abs:
                plan.unplanned.append((ab.candidate, f"past {max_abs} A/Bs"))
            else:
                plan.abs.append(ab)
    for ab in later:
        if per_stage is not None and sum(a.stage == "kernels" for a in plan.abs) >= per_stage:
            plan.unplanned.append((ab.candidate, f"past {per_stage} A/Bs in kernels"))
        elif max_abs is not None and len(plan.abs) >= max_abs:
            plan.unplanned.append((ab.candidate, f"past {max_abs} A/Bs"))
        else:
            plan.abs.append(ab)
    return plan


def format_plan(plan: Plan) -> str:
    """The dry-run printout: the search order by part, the launch count, and the rejects."""
    lines = [f"{plan.engine}: {len(plan.abs)} candidates in order, {plan.launches} launches "
             "if every one is A/B'd"]
    # plan_pass puts the kernel knobs that aren't backends after every stage.
    last = "kernels, not backends"
    parts: dict[str, list[tuple[int, PlannedAB]]] = {p: [] for p in (*STAGES, last)}
    for n, ab in enumerate(plan.abs, 1):
        late = ab.stage == "kernels" and ab.candidate.concept not in KERNEL_FIRST
        parts[last if late else ab.stage].append((n, ab))
    for part, abs_ in parts.items():
        lines.append(f"  {part}:" + ("" if abs_ else " (none)"))
        for n, ab in abs_:
            c = ab.candidate
            with_ = "".join(f" (with {k}={v})" for k, v in (c.with_args or {}).items())
            lines.append(f"    {n:>3}. {c.name:<40} {c.flag} {c.engine_value}{with_}  "
                         f"score {ab.score:.2f}  " + "; ".join(ab.reasons))
    lines.append(f"  rejected by the filter: {len(plan.rejected)}")
    lines += [f"    {c.name}: {why}" for c, why in plan.rejected]
    return "\n".join(lines)

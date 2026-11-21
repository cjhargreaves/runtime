"""Binary applicability gate: does this lever apply to this deployment?"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from gitm.kernels.spec import InterventionSpec
from gitm.optimizer.model_facts import attention_kinds


@dataclass(frozen=True)
class GateContext:
    workload: str
    dtype: str | None = None
    hardware: str | None = None
    kv_cache_len: int | None = None
    num_gpus: int = 1
    has_collective: bool = False
    has_interconnect: bool = False
    #: Model facts (ENG-168, ENG-225; see ``gitm.optimizer.model_facts``).
    #: ``None`` is "can't tell" and never rejects.
    is_moe: bool | None = None
    is_mla: bool | None = None
    mixed_layers: bool | None = None
    num_kv_heads: int | None = None
    mtp_layers: int | None = None
    weight_format: str | None = None
    #: The launch's tensor-parallel size, as the engine reports it.
    tensor_parallel_size: int | None = None

    @property
    def attention_kinds(self) -> frozenset[str] | None:
        return attention_kinds(self.is_mla, self.mixed_layers)


_OPS: dict[str, Callable[[Any, Any], bool]] = {
    "min": lambda have, want: have >= want,
    "in": lambda have, want: have in want,
    "has": lambda have, want: want in have,
}


def _unmet(name: str, cond: Any, ctx: GateContext) -> str | None:
    """Why ``ctx`` fails one ``requires`` condition, or None (met, or can't tell)."""
    if not hasattr(ctx, name):
        raise ValueError(f"requires names an unknown fact: {name!r}")
    # Check the condition before the fact, so a typo raises even where the fact wasn't read.
    if isinstance(cond, dict) and (len(cond) != 1 or next(iter(cond)) not in _OPS):
        raise ValueError(f"unknown condition {cond!r} on {name!r}")
    have = getattr(ctx, name)
    if have is None:
        return None
    if isinstance(cond, dict):
        ((op, want),) = cond.items()
        return None if _OPS[op](have, want) else f"needs {name} {op} {want}; it is {_show(have)}"
    return None if have == cond else f"needs {name} = {cond}; it is {_show(have)}"


def _show(v: Any) -> Any:
    return sorted(v) if isinstance(v, set | frozenset) else v


def applicable(spec: InterventionSpec, ctx: GateContext) -> tuple[bool, str]:
    """Return (True, "") if spec applies to ctx, else (False, reason)

    All conditions are and-ed, the first failure short circuits with its reason
    Unset spec conditions are treated as "no constraint"
    """
    app = spec.applicability
    if ctx.workload not in app.workloads:
        return False, f"workload {ctx.workload!r} not in {app.workloads}"

    if app.requires_dtype:
        if ctx.dtype is None:
            return False, f"Requires dtype in {app.requires_dtype} but run dtype is unknown"
        if ctx.dtype not in app.requires_dtype:
            return False, f"dtype {ctx.dtype!r} not in {app.requires_dtype}"

    if app.requires_hardware:
        hw = (ctx.hardware or "").lower()
        if not hw:
            return False, f"Requires hardware in {app.requires_hardware} but SKU is unknown"
        if not any (req.lower() in hw for req in app.requires_hardware):
            return False, f"Hardware {ctx.hardware!r} matches none of {app.requires_hardware}"

    if app.min_kv_cache_len is not None:
        if ctx.kv_cache_len is None:
            return False, f"Requires kv_cache_len >= {app.min_kv_cache_len} but is unknown"
        if ctx.kv_cache_len < app.min_kv_cache_len:
            return False, f"kv_cache_len {ctx.kv_cache_len} < min {app.min_kv_cache_len}"

    if app.max_kv_cache_len is not None and ctx.kv_cache_len is not None:
        if ctx.kv_cache_len > app.max_kv_cache_len:
            return False, f"kv_cache_len {ctx.kv_cache_len} > max {app.max_kv_cache_len}"

    # Forward-compatible: honor extended fields (min_gpus, requires_collective,
    # requires_interconnect) if a later Applicability revision adds them, without
    # hard-depending on them here.

    min_gpus = getattr(app, "min_gpus", None)
    if min_gpus is not None and ctx.num_gpus < min_gpus:
        return False, f"num_gpus {ctx.num_gpus} < min {min_gpus}"
    if getattr(app, "requires_collective", False) and not ctx.has_collective:
        return False, "requires a collective (multi-GPU) but run is single-GPU/no-collective"
    if getattr(app, "requires_interconnect", False) and not ctx.has_interconnect:
        return False, "requires interconnect (NVLink/IB) but none reported"

    # Model filter (ENG-168, ENG-225): each condition is checked only against a
    # fact that was read, so an unread fact never rules a lever out.
    for name, cond in (app.requires or {}).items():
        reason = _unmet(name, cond, ctx)
        if reason:
            return False, reason

    return True, ""

"""Signatures for the MVP lever ranking (ENG-226): what the telemetry snapshot says is wrong.

Input is one telemetry snapshot (ENG-248): engine metrics and request latencies, already
reduced to percentiles and rates, with engine-neutral field names. Output is three
signatures plus the two numbers the scoring needs (ENG-232):

* **overloaded**: under 97% of offered load served (a 3% noise margin), or TTFT p50 past
  half its target. A flag, not a cause: a growing queue is what every queue-side cause
  looks like, so it sorts after any cause that fires, and the plan puts its levers after
  theirs. It still motivates more replicas, and a bigger token budget (the Nov 17
  prototype's DeepSeek V4-Flash budget win came from this), since nothing else does.
  Whether a layout with more replicas fits is the model filter's call (ENG-225), so this
  needs no dense/MoE split.
* **kv_capacity**: KV p90 per rank above 0.8, or any preemptions. Motivates KV room.
* **small_batch_decode**: running p90 per rank under 64. Spare compute per step, which
  draft-free speculation can use.
* **moe_imbalance** (DCGM): on a MoE model with expert parallelism, decode replaying CUDA
  graphs, SM active differs across GPUs by over 0.05 of busy time (max - min of each GPU's
  window mean, over the busy share): some GPUs hold busier experts. Like host_bound it
  needs requests running in at least 90% of ticks. Motivates EPLB. Eager mode alone
  spreads SM active 6-150x
  (ENG-99), so it can't tell unless the launch captures graphs and the running p90 per rank
  is within the largest captured batch (a batch past it runs eager). Prefill steps past the
  largest captured size also run eager; the snapshot can't count them, so a
  prefill-heavy window can still read spread from eager steps.
* **host_bound** (DCGM): requests run in at least 90% of the engine's ticks, and the GPU's
  graphics engine is active under half of that busy time, so steps wait on the host. The
  GPU means count idle ticks too, so the mean is divided by the busy share; with work in
  fewer ticks, idle time can't be told from host waits, so it can't tell. Motivates a
  bigger CUDA-graph capture size (batches past it run eager) and the mp executor over Ray
  (Ray moved only host CPU in ENG-99).
* **side shares**: which SLO binds, as each side's share of the misses. Until ENG-206 gives
  the binding ceiling, this is the whole severity.
* **goodput gate**: under 5% of offered requests lost (unserved, or missing the SLO),
  there's nothing to win, so positive scores shrink toward 0.

"Per rank" is the snapshot's sum across DP ranks divided by the DP size, so a mean over
ranks: one full rank next to an empty one reads as half full.

``miss_tpot`` in the snapshot is the share of decode steps over the TPOT target (the store
keeps no per-request TPOT), so the gate and side shares treat a step share as a request
share. It overstates TPOT misses for long outputs and under speculation.

Each signature has a strength in [0, 1] (the ramps from the Nov 17 prototype), not a
fitted value. A missing field gives ``cant_tell`` naming the field, never ``quiet``: only
``quiet`` may rule a lever out (ENG-169).

The DCGM thresholds are set by hand, not fit: no labeled screen recorded GPU counters.
Fit them on the first DCGM runs of the training models. Without DCGM rows (the collector
run without ``--gpu-source dcgm``) both are can't tell.

Post-MVP (left out on purpose): prefill stalls decode (drove no win or loss on the labeled
screens), prefill budget's per-step check (ENG-230), spec harm.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = ["CANT_TELL", "CAUSE", "FIRED", "FLAG", "QUIET", "RAMPS", "THRESHOLDS", "Signature",
           "SignatureReport", "read_signatures"]

FIRED, QUIET, CANT_TELL = "fired", "quiet", "cant_tell"
#: A signature's kind. A cause names why requests miss. A flag says the server is falling
#: behind, which every queue-side cause also shows, so it never outranks a fired cause.
CAUSE, FLAG = "cause", "flag"

#: Where each signature starts to fire. Starting values, set by hand on the training
#: screens; fit them on the training models only (never K2.6).
THRESHOLDS: dict[str, float] = {
    "served_frac": 0.97,     # overloaded below this share of offered load served
    "ttft_p50_of_slo": 0.5,  # overloaded above this share of the TTFT target at p50
    "kv_p90": 0.8,           # KV full above this, per rank
    "preempt_per_s": 0.0,    # KV short above this many preemptions per second
    "running_p90": 64,       # small batch below this many running per rank
    "gate_miss": 0.05,       # below this share of requests lost, nothing to win
    "sm_spread": 0.05,       # MoE imbalance above this SM-active spread, over busy time (uncalibrated)
    "gr_active": 0.5,        # host bound below this GR-engine-active share of busy time
    "busy_frac": 0.9,        # the DCGM signatures need requests running in this share of ticks
}
#: How far past its threshold a reading goes from strength 0 to 1. TTFT's ramp runs from
#: its threshold to the full target, so it has no entry.
RAMPS: dict[str, float] = {
    "served_frac": 0.05,
    "kv_p90": 0.15,
    "preempt_per_s": 0.05,
    "running_p90": 48,
    "sm_spread": 0.15,
    "gr_active": 0.3,
}


@dataclass
class Signature:
    name: str
    status: str  # fired | quiet | cant_tell
    #: How strongly it fires, 0..1. 0 unless fired.
    strength: float
    #: ``knob:direction`` (``up``/``down``, or the value for a categorical knob). Knobs are
    #: the knob table's concept names (ENG-231).
    motivates: tuple[str, ...]
    #: Snapshot fields that were missing. Not empty when cant_tell.
    missing: list[str] = field(default_factory=list)
    note: str = ""
    kind: str = CAUSE  # cause | flag


@dataclass
class SignatureReport:
    signatures: list[Signature]
    #: Share of misses on each side, ``{"ttft": x, "tpot": 1 - x}``. ``None``: can't tell.
    side_share: dict[str, float] | None
    #: Multiplier for positive scores, 0..1. ``None``: can't tell (apply no gate).
    gate: float | None

    def get(self, name: str) -> Signature:
        for s in self.signatures:
            if s.name == name:
                return s
        raise KeyError(name)

    @property
    def fired(self) -> list[Signature]:
        return [s for s in self.signatures if s.status == FIRED]

    @property
    def falling_behind(self) -> bool:
        """A fired flag: the server isn't keeping up, whatever the cause."""
        return any(s.kind == FLAG for s in self.fired)


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def _num(snap: Mapping[str, Any], key: str) -> float | None:
    """A finite number, or None. Bools and strings aren't readings."""
    v = snap.get(key)
    if isinstance(v, bool) or isinstance(v, str):
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _past(value: float | None, threshold: float, ramp: float) -> float | None:
    """Strength of ``value`` above ``threshold``: 0 at it, 1 at ``threshold + ramp``."""
    return None if value is None else _clip((value - threshold) / ramp)


def _signature(name: str, motivates: tuple[str, ...], terms: dict[str, float | None],
               kind: str = CAUSE) -> Signature:
    """Fired if any term is above 0; quiet only if every term was read and is 0."""
    known = [v for v in terms.values() if v is not None]
    missing = [k for k, v in terms.items() if v is None]
    strength = max(known, default=0.0)
    if strength > 0:
        on = [k for k, v in terms.items() if v]
        return Signature(name, FIRED, strength, motivates, missing, "from " + ", ".join(on),
                         kind)
    if missing:
        return Signature(name, CANT_TELL, 0.0, motivates, missing, kind=kind)
    return Signature(name, QUIET, 0.0, motivates, kind=kind)


def read_signatures(
    snap: Mapping[str, Any],
    *,
    ttft_slo_s: float | None,
    data_parallel_size: int = 1,
    thresholds: Mapping[str, float] | None = None,
    ramps: Mapping[str, float] | None = None,
    moe_ep: bool | None = None,
    cuda_graph_max_batch: int | None = None,
) -> SignatureReport:
    """The MVP signatures from one telemetry snapshot.

    Fields read: ``served_frac``, ``ttft_p50`` (s), ``miss_ttft``, ``miss_tpot``, ``kv_p90``,
    ``preempt_per_s``, ``running_p90``. Engine gauges are summed across DP ranks, so they're
    divided by ``data_parallel_size``. ``ttft_slo_s`` must be the TTFT target the snapshot's
    miss shares were computed against; ``None`` leaves the TTFT branch can't tell.

    DCGM fields read: ``gpu_sm_active_spread``, ``gpu_gr_active_mean``, and the snapshot's
    ``busy_frac``. ``moe_ep``: the model is MoE and runs expert parallelism (False: MoE
    imbalance doesn't apply; None: can't tell). ``cuda_graph_max_batch``: the largest batch
    the launch captures a CUDA graph for (None: eager or unknown, and MoE imbalance can't
    tell, since eager mode alone spreads SM active).
    """
    th = {**THRESHOLDS, **(thresholds or {})}
    rp = {**RAMPS, **(ramps or {})}
    # A bad override would read quiet where a signal fires, or divide by zero.
    for k, v in th.items():
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
            raise ValueError(f"threshold {k!r} must be a finite number, got {v!r}")
    if th["gate_miss"] <= 0:
        raise ValueError(f"gate_miss must be positive, got {th['gate_miss']!r}")
    for k, v in rp.items():
        if isinstance(v, bool) or not isinstance(v, int | float) or not (math.isfinite(v)
                                                                        and v > 0):
            raise ValueError(f"ramp {k!r} must be a positive number, got {v!r}")
    if ttft_slo_s is not None and not (math.isfinite(ttft_slo_s) and ttft_slo_s > 0):
        raise ValueError(f"ttft_slo_s must be a positive number, got {ttft_slo_s!r}")
    if data_parallel_size < 1:
        raise ValueError(f"data_parallel_size must be at least 1, got {data_parallel_size!r}")
    start = th["ttft_p50_of_slo"]
    if not 0 <= start < 1:
        raise ValueError(f"ttft_p50_of_slo must be in [0, 1), got {start!r}")
    g = lambda k: _num(snap, k)  # noqa: E731
    per_rank = lambda k: None if g(k) is None else g(k) / data_parallel_size  # noqa: E731

    served, ttft_p50 = g("served_frac"), g("ttft_p50")
    miss_ttft, miss_tpot = g("miss_ttft"), g("miss_tpot")

    over_ttft = None
    if ttft_p50 is not None and ttft_slo_s is not None:
        over_ttft = _clip((ttft_p50 / ttft_slo_s - start) / (1 - start))
    overloaded = _signature(
        "overloaded", ("data_parallel_size:up", "max_num_batched_tokens:up"),
        {"served_frac": None if served is None
         else _past(-served, -th["served_frac"], rp["served_frac"]),
         "ttft_p50": over_ttft}, kind=FLAG)
    kv_capacity = _signature(
        "kv_capacity",
        ("gpu_memory_utilization:up", "decode_context_parallel_size:up", "max_num_seqs:down"),
        {"kv_p90": _past(per_rank("kv_p90"), th["kv_p90"], rp["kv_p90"]),
         "preempt_per_s": _past(g("preempt_per_s"), th["preempt_per_s"], rp["preempt_per_s"])})
    running = per_rank("running_p90")
    small_batch = _signature(
        "small_batch_decode", ("speculative_method:ngram", "speculative_method:suffix"),
        {"running_p90": None if running is None
         else _past(-running, -th["running_p90"], rp["running_p90"])})

    side_share = gate = None
    if miss_ttft is not None and miss_tpot is not None:
        total = miss_ttft + miss_tpot
        # No misses: no side binds; split evenly so neither side's levers get a push.
        ttft = miss_ttft / total if total > 0 else 0.5
        side_share = {"ttft": ttft, "tpot": 1 - ttft}
        # Share of offered requests lost: unserved, or served and missing either target
        # (the two sides taken as independent). No served_frac: the misses are only a
        # floor on what's lost, so the gate is known only when they open it fully.
        missed = 1 - (1 - miss_ttft) * (1 - miss_tpot)
        if served is None:
            gate = 1.0 if missed >= th["gate_miss"] else None
        else:
            gate = _clip((1 - _clip(served) * (1 - missed)) / th["gate_miss"])

    # DCGM means count idle ticks too, so both DCGM readings are divided by the busy share.
    busy = g("busy_frac")
    part_idle = busy is not None and busy < th["busy_frac"]

    moe_motivates = ("enable_eplb:True",)
    if moe_ep is False:
        moe = Signature("moe_imbalance", QUIET, 0.0, moe_motivates,
                        note="not a MoE model with expert parallelism")
    else:
        spread = g("gpu_sm_active_spread")
        cap = cuda_graph_max_batch
        blocking = ([] if spread is not None else ["gpu_sm_active_spread"]) + (
            ["moe_ep"] if moe_ep is None else []) + (
            ["cuda_graph_max_batch"] if cap is None else []) + (
            ["running_p90"] if running is None else []) + (
            ["busy_frac"] if busy is None else [])
        if blocking:
            moe = Signature("moe_imbalance", CANT_TELL, 0.0, moe_motivates, blocking)
        elif busy == 0:
            moe = Signature("moe_imbalance", QUIET, 0.0, moe_motivates,
                            note="no request ran: idle GPUs show no imbalance")
        elif running > cap:
            moe = Signature("moe_imbalance", CANT_TELL, 0.0, moe_motivates,
                            ["cuda_graph_max_batch"],
                            f"running p90 {running:g} per rank is past the largest captured "
                            f"batch {cap}: those steps run eager")
        elif part_idle:
            moe = Signature("moe_imbalance", CANT_TELL, 0.0, moe_motivates, ["busy_frac"],
                            f"requests ran in {busy:.0%} of ticks: idle time hides how far "
                            "apart the GPUs are")
        else:
            moe = _signature("moe_imbalance", moe_motivates,
                             {"gpu_sm_active_spread": _past(min(spread / busy, 1.0),
                                                            th["sm_spread"], rp["sm_spread"])})
    gr = g("gpu_gr_active_mean")
    host_motivates = ("max_cudagraph_capture_size:up", "distributed_executor_backend:mp")
    if gr is None or busy is None:
        host = Signature("host_bound", CANT_TELL, 0.0, host_motivates,
                         ([] if gr is not None else ["gpu_gr_active_mean"])
                         + ([] if busy is not None else ["busy_frac"]))
    elif busy == 0:
        host = Signature("host_bound", QUIET, 0.0, host_motivates,
                         note="no request ran: an idle GPU is not host bound")
    elif part_idle:
        host = Signature("host_bound", CANT_TELL, 0.0, host_motivates, ["busy_frac"],
                         f"requests ran in {busy:.0%} of ticks: idle time can't be told "
                         "from host waits")
    else:
        host = _signature("host_bound", host_motivates,
                          {"gpu_gr_active_mean": _past(-min(gr / busy, 1.0), -th["gr_active"],
                                                       rp["gr_active"])})

    sigs = [overloaded, kv_capacity, small_batch, moe, host]
    order = {FIRED: 0, CANT_TELL: 1, QUIET: 2}
    # Fired causes first, then fired flags, each by strength.
    sigs.sort(key=lambda s: (order[s.status], s.kind == FLAG, -s.strength))
    return SignatureReport(sigs, side_share, gate)

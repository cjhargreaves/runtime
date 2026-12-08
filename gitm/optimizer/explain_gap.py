"""Trace window → deviation row: which layer/op is off its ceiling, and which lever class explains it (ENG-103).

    gitm explain-gap window/ --model moonshotai/Kimi-K2.6 --gpu h200 --tp 8 \\
        --batch 64 --kv-len 4096
    gitm explain-gap trace.jsonl --model ... --gpu ... --tp ... --batch ... --kv-len ... --json

The fast loop knows *that* a gap exists: counters (ENG-99) say the endpoint is
off its ceiling. This answers *why*, from one windowed kernel trace (the live
tracer's window, ENG-195 / ENG-91): which region (op, and layer where the trace
carries one) holds the time above its predicted floor, how far above it, and
which lever class in ``kernels/library.yaml`` is aimed at it. ENG-102's
autoresearcher reads this row; a row whose op no applicable lever names is the
case it exists for.

Choices worth stating, because each has a cheaper wrong version:

* **Per-launch residuals, not a scaled per-step floor.** The gap is
  :func:`gitm.optimizer.monitor.residuals` summed per region: each launch is
  paired with the prediction for that launch, so no step count is needed. The
  deviation table (:mod:`gitm.optimizer.deviation_table`) needs ``steps``, which
  a live window cannot supply, and it is the residuals that the loop's ranking
  gates on (``recoverable_by_op``). Per op this row's recoverable time *is*
  ``recoverable_by_op``; a test pins it.
* **The floor is stated, never defaulted.** ``--gpu``, ``--batch``, ``--kv-len``
  and ``--tp`` are required, and an unknown SKU is refused: the planner's
  fallback is an A100, 2.4x off an H200 on every memory-bound node. ``--model``
  is the checkpoint the engine served. ``kimi-k2.6`` is the NVFP4 entry;
  ``moonshotai/Kimi-K2.6`` is the int4 one the H200 cluster launches.
* **Identity comes from the tracer's decoder.** Raw collector shards carry no
  op or layer on a kernel record; those are recovered from the marker, runtime
  and graph-node records beside them
  (:func:`gitm.tracer._cupti_decode.decode_records_with_report`). Reading only
  the kernel lines would report "no layer" on a window that had one.
* **A bad window fails, it is not explained.** A kernel record with start == end
  == 0 is what CUPTI hands back once the job-335 degradation sets in. Dropping
  those records quietly and explaining the rest would rank whichever kernels
  happened to survive. Above ``max_bad_share`` the window is rejected and says why.
* **The lever class counts only levers that apply here.** A lever names the op
  through ``applies_to_kernels`` and must pass the same gate the loop uses
  (:func:`gitm.optimizer.preconditions.applicable`), with the op's own dtype
  from the graph: DeepGEMM names ``moe_routed`` and needs fp8 experts, so it
  explains nothing on an NVFP4 or int4 checkpoint. Among applicable levers:
  those that recover the op's kernel time, then those that only name it, then
  none. The class is the lowest at the strongest basis. Every lever is listed
  with its class and, when it does not apply, why.

What the row cannot say, and says so instead of guessing:

* The floor is **one decode step at the stated batch and context, per launch**.
  A launch doing prefill work in the same window is judged against it and reads
  over. Kernel names rarely say which phase they ran in; the share that does is
  reported.
* ``residuals`` pairs one launch with one node. An op that lowers to several
  kernels per node has each judged against the whole node and reads under its
  floor. That is ``below_floor``: a pairing or model defect, not headroom.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from gitm.agents.targeting import levers_naming
from gitm.kernels.spec import InterventionSpec
from gitm.optimizer.bound_classes import normalize_bound
from gitm.optimizer.deviation import _OP_RULES, observed_op
from gitm.optimizer.invariants import INVARIANTS
from gitm.optimizer.monitor import UNCLASSIFIED, KernelResidual, Residuals, _class_key, residuals
from gitm.optimizer.preconditions import GateContext, applicable
from gitm.planner.graph import Graph
from gitm.tracer.injection import CORRELATION_KINDS, _shard_pid, shard_paths
from gitm.tracer.kernel_taxonomy import classify_phase
from gitm.tracer.schema import KernelEvent, Trace

__all__ = [
    "SCHEMA",
    "Unpriced",
    "BadWindow",
    "ExplainedRow",
    "GapReport",
    "WindowQuality",
    "explain",
    "explain_trace",
    "layer_ranges",
    "load_window",
    "main",
    "render",
]

SCHEMA = "gitm.deviation_row/3"

#: Above this share of kernel records with unusable timestamps the window is
#: rejected. Job 335 went from 0 % to 100 % in one window, so the threshold only
#: has to separate "a few torn records" from "the collector stopped stamping".
DEFAULT_MAX_BAD_SHARE = 0.01

#: Basis of the lever class, strongest first.
BASIS_RECOVERS = "aimed_and_recovers_kernel_time"
BASIS_AIMED = "aimed_only"
#: Levers name the op, and none of them applies to this deployment.
BASIS_INAPPLICABLE = "named_but_not_applicable"
BASIS_NONE = "no_lever_names_op"

#: Verdicts, as :mod:`gitm.optimizer.deviation_table` names them.
OVER_BAND = "over_floor"
WITHIN_BAND = "within_band"
BELOW_FLOOR = "below_floor"
UNJUDGEABLE = "unjudgeable"

_KERNEL_FIELDS = frozenset(KernelEvent.model_fields)
#: Keys only a decoded :class:`KernelEvent` has; a collector line has ``grid``
#: and no identity. A header-less file of decoded events must not be sent
#: through the decoder again: it resets identity before recomputing it.
_DECODED_ONLY = frozenset({"grid_x", "range_op", "range_layer", "identity", "launch_range"})
_SEGMENT_MAGIC = b"GITMSHM1"


def _default_band() -> float:
    """The kernel-time invariant's tolerance: the one band the loop already uses."""
    return next((i.band_width for i in INVARIANTS if i.id == "kernel_time"), 0.4)


class BadWindow(ValueError):
    """The window cannot be explained: empty, or its timestamps are not usable."""


# --------------------------------------------------------------------------- #
# reading a window                                                             #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class WindowQuality:
    """What was in the file, and what of it was usable."""

    files: tuple[str, ...]
    sha256: str
    #: ``canonical`` (a ``gitm capture`` trace.jsonl, already decoded) or
    #: ``raw_shards`` (collector output, decoded here), for the worker explained.
    format: str
    #: Kernel records of the worker explained, usable or not. The bad-timestamp
    #: check is made on these, not on the window: another rank's good records
    #: must not carry a broken one past it.
    kernel_records: int
    #: Of those, start/end missing, not integers, negative, or end <= start.
    bad_timestamps: int
    zero_timestamps: int
    #: Lines in the whole window that did not parse; they carry no worker.
    malformed_lines: int
    #: Records the collector itself reported losing for this worker: a count,
    #: ``-1`` when it lost some and could not say how many, ``None`` when the
    #: window carries no report.
    collector_dropped_records: int | None
    #: (pid, device) seen, with kernel counts; the one explained is ``scope``.
    scopes: dict[str, int]
    scope: str | None
    kernels_in_scope: int
    device_s: float
    window_s: float
    #: Kernels by how their op was named: range_id | containment | graph_node |
    #: none (name classification only).
    identity: dict[str, int]
    #: The decoder's own account of identity it could not recover.
    identity_problems: tuple[str, ...]
    #: Share of in-scope device time whose kernel carries a range op / a layer.
    op_labelled_share: float
    layer_labelled_share: float

    @property
    def bad_share(self) -> float:
        return self.bad_timestamps / self.kernel_records if self.kernel_records else 0.0


def _scope_key(pid: int | None, device: int | None) -> str:
    return f"pid={pid if pid is not None else '-'},device={device if device is not None else '-'}"


def _window_files(path: Path) -> list[Path]:
    """A file, or every trace file in a directory (the live tracer writes one per worker).

    A ``gitm capture`` folder holds ``trace.jsonl`` and the shards it was merged
    from, ``trace.jsonl.<pid>`` (:func:`gitm.tracer.injection.shard_paths`). Those
    shards are the same kernels again, plus everything outside the window, so
    only the merged file is read.
    """
    if path.is_dir():
        files = sorted(p for p in path.iterdir()
                       if p.is_file() and not p.name.endswith((".arm", ".json", ".log")))
        merged_from = {s for f in files if _shard_pid(f) is None
                       for s in shard_paths(f) if _shard_pid(s) is not None}
        files = [f for f in files if f not in merged_from]
        if not files:
            raise BadWindow(f"no trace files in {path}")
        return files
    if not path.is_file():
        raise BadWindow(f"cannot read trace: {path}")
    return [path]


def _lines(path: Path) -> Iterator[bytes]:
    """A file's records as shard lines. A live-tracer shared-memory segment
    (``--trace-shm on``) is binary; the tracer's own decoder renders it to the
    text the shard file would have held, so both read the same from here on."""
    with path.open("rb") as fh:
        is_segment = fh.read(8) == _SEGMENT_MAGIC
    if not is_segment:
        with path.open("rb") as fh:
            yield from fh
        return
    try:
        from gitm.tracer import shm  # type: ignore[attr-defined]
    except ImportError as e:
        raise BadWindow(
            f"{path} is a shared-memory segment and this checkout has no segment "
            "decoder (gitm.tracer.shm, on the live-loop branch). Run this from that "
            "branch, or render the segment there first.") from e
    try:
        text = shm.render(path)
    except Exception as e:  # noqa: BLE001 - an open or torn window: say so, do not guess
        raise BadWindow(f"{path}: segment could not be read ({type(e).__name__}: {e})") from e
    for line in text.splitlines():
        yield line.encode("utf-8")


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _stamps(d: dict[str, Any]) -> tuple[int, int] | None:
    start, end = d.get("start_ns"), d.get("end_ns")
    if (not isinstance(start, int) or not isinstance(end, int)
            or isinstance(start, bool) or isinstance(end, bool)
            or start < 0 or end <= start):
        # A start of 0 is a real timestamp: the importer re-bases a trace so
        # its first event starts at 0, and write_trace_jsonl keeps it. What
        # marks an unusable record is a negative start or no duration.
        return None
    return start, end


def load_window(
    path: str | Path, *, pid: int | None = None, device: int | None = None,
    max_bad_share: float = DEFAULT_MAX_BAD_SHARE,
) -> tuple[Trace, WindowQuality]:
    """Read one trace window into a :class:`Trace` for a single (pid, device).

    Takes either format the runtime writes, as a file or a directory:

    * the canonical trace JSONL (a ``_header`` line, then decoded events, from
      ``gitm capture``): kernels already carry ``range_op``/``range_layer``;
    * the collector's raw shards (no header, pid in the file name, or a
      shared-memory segment): the chosen worker's kernel, marker, runtime and
      graph-node records go through
      :func:`gitm.tracer._cupti_decode.decode_records_with_report`, which is
      where op and layer identity is recovered.

    The residuals compare against a per-rank graph, so one worker is explained.
    Without ``pid``/``device`` the scope with the most kernel time is taken: under
    tensor parallelism every rank runs the same kernels (ENG-195), so any rank
    stands for the step. The choice is recorded in :attr:`WindowQuality.scope`.
    Only that worker is held in memory.

    Shards are found, assigned a pid and correlated by the tracer's own rules
    (:mod:`gitm.tracer.injection`), but not read through
    :func:`~gitm.tracer.injection.read_shards_with_loss`. That reads every shard
    whole and decodes all workers together, which a multi-GB window does not
    fit, and it counts a shard whose pid is not alive on *this* machine as lost,
    which is every shard of a window copied off the node.

    Raises :class:`BadWindow` when nothing usable is left, or when more than
    ``max_bad_share`` of the explained worker's kernel records have unusable
    timestamps.
    """
    files = _window_files(Path(path))
    file_pid = [_shard_pid(f) for f in files]
    header: dict[str, Any] = {}

    def records(only: set[int] | None = None) -> Iterator[tuple[int, dict[str, Any] | None]]:
        """``(file index, record)`` for every line; ``None`` for one that did not parse."""
        for i, f in enumerate(files):
            if only is not None and i not in only:
                continue
            for raw in _lines(f):
                if not raw.strip():
                    continue
                try:
                    d = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    yield i, None  # a line cut off when a worker died mid-write
                    continue
                yield i, d if isinstance(d, dict) else None

    def scope_of(d: dict[str, Any], i: int) -> tuple[int | None, int | None]:
        pid_v = d.get("pid") if _int(d.get("pid")) else file_pid[i]
        return pid_v, (d.get("device_id") if _int(d.get("device_id")) else 0)

    # Pass 1: per worker, kernel counts and busy time; per file, its format and
    # what the collector said it lost. Nothing is kept per kernel.
    digest = hashlib.sha256()
    for f in files:
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    canonical = [False] * len(files)
    drops: list[int | None] = [None] * len(files)
    busy_by: dict[tuple[int | None, int | None], int] = {}
    count_by: dict[tuple[int | None, int | None], int] = {}
    files_by: dict[tuple[int | None, int | None], set[int]] = {}
    # Every kernel record per worker, usable or not: the bad-timestamp check is
    # made on the worker explained, so a healthy rank cannot dilute a broken one.
    records_by: dict[tuple[int | None, int | None], int] = {}
    bad_by: dict[tuple[int | None, int | None], int] = {}
    zero_by: dict[tuple[int | None, int | None], int] = {}
    malformed = 0
    for i, d in records():
        if d is None:
            malformed += 1
            continue
        if "_header" in d:
            canonical[i] = True
            for k, v in (d["_header"] or {}).items():
                header.setdefault(k, v)
            continue
        kind = d.get("kind")
        if kind == "meta" and _int(d.get("dropped_records")):
            n = d["dropped_records"]
            # A negative count is the collector saying a buffer or a write failed.
            drops[i] = -1 if n < 0 or drops[i] == -1 else (drops[i] or 0) + n
            continue
        if kind != "kernel":
            continue
        if not canonical[i] and not _DECODED_ONLY.isdisjoint(d):
            canonical[i] = True
        key = scope_of(d, i)
        records_by[key] = records_by.get(key, 0) + 1
        if d.get("start_ns") == 0 and d.get("end_ns") == 0:
            zero_by[key] = zero_by.get(key, 0) + 1
        se = _stamps(d)
        if se is None:
            bad_by[key] = bad_by.get(key, 0) + 1
            continue
        busy_by[key] = busy_by.get(key, 0) + se[1] - se[0]
        count_by[key] = count_by.get(key, 0) + 1
        files_by.setdefault(key, set()).add(i)

    wanted = [k for k in records_by
              if (pid is None or k[0] == pid) and (device is None or k[1] == device)]
    if not wanted:
        seen = ", ".join(_scope_key(*k) for k in sorted(records_by, key=str)) or "none"
        raise BadWindow(f"no usable kernel records for the selected worker (seen: {seen})")
    scope = max(wanted, key=lambda k: (busy_by.get(k, 0), str(k)))
    n_records, bad, zero = records_by[scope], bad_by.get(scope, 0), zero_by.get(scope, 0)
    if bad / n_records > max_bad_share:
        raise BadWindow(
            f"{_scope_key(*scope)}: {bad:,} of {n_records:,} kernel records "
            f"({bad / n_records:.1%}) have unusable timestamps ({zero:,} with "
            "start = end = 0). That is the collector failing, not the engine; "
            "explaining what is left would rank whichever kernels survived. "
            "See ENG-195, open problem 1.")
    src = files_by.get(scope, set())
    raw_idx = {i for i in src if not canonical[i]}
    canon_idx = src - raw_idx

    # Pass 2: the chosen worker only.
    kernels: list[KernelEvent] = []
    problems: list[str] = []
    if canon_idx:
        # Already decoded and written by ``write_trace_jsonl``. Every field was
        # checked above or is optional, so construct without re-validating.
        for i, d in records(canon_idx):
            if (d is None or d.get("kind") != "kernel" or _stamps(d) is None
                    or scope_of(d, i) != scope or not isinstance(d.get("name"), str)):
                continue
            rec = {k: v for k, v in d.items() if k in _KERNEL_FIELDS}
            rec["pid"], rec["device_id"] = scope
            rec.setdefault("stream_id", 0)
            if not isinstance(rec.get("range_op"), str):
                rec["range_op"] = None
            if not _int(rec.get("range_layer")):
                rec["range_layer"] = None
            kernels.append(KernelEvent.model_construct(**rec))
    if raw_idx:
        from gitm.tracer._cupti_decode import decode_records_with_report

        batch: list[dict[str, Any]] = []
        for i, d in records(raw_idx):
            if d is None:
                continue
            kind = d.get("kind")
            if kind in CORRELATION_KINDS:
                # Never windowed or filtered: a range that opened before the
                # window still encloses launches inside it.
                batch.append({**d, "pid": scope[0]} if scope_of(d, i)[0] == scope[0] else d)
            elif kind == "kernel" and _stamps(d) is not None and scope_of(d, i)[0] == scope[0]:
                if not isinstance(d.get("name"), str) or not d["name"]:
                    malformed += 1
                    continue
                rec = {**d, "pid": scope[0]}
                rec["device_id"] = scope_of(d, i)[1]
                if not _int(rec.get("stream_id")):
                    rec["stream_id"] = 0
                # Launch dimensions are not used here; a rendered record without
                # them should not cost a warning per kernel.
                rec.setdefault("grid", [1, 1, 1])
                rec.setdefault("block", [1, 1, 1])
                batch.append(rec)
        try:
            events, report = decode_records_with_report(
                [r for r in batch if r.get("pid") == scope[0]])
        except (KeyError, TypeError, ValueError) as e:
            raise BadWindow(f"the tracer's decoder refused this window "
                            f"({type(e).__name__}: {e})") from e
        kernels += [e for e in events
                    if isinstance(e, KernelEvent) and e.device_id == scope[1]]
        problems = list(report.problems())
    if not kernels:
        raise BadWindow(f"no usable kernel records for {_scope_key(*scope)}")

    device_ns = sum(e.end_ns - e.start_ns for e in kernels)
    span_ns = max(e.end_ns for e in kernels) - min(e.start_ns for e in kernels)
    layer_ns = sum(e.end_ns - e.start_ns for e in kernels if e.range_layer is not None)
    op_ns = sum(e.end_ns - e.start_ns for e in kernels if e.range_op)

    if raw_idx:
        seen_drops = [n for n in (drops[i] for i in raw_idx) if n is not None]
        dropped: int | None = (None if not seen_drops else -1 if -1 in seen_drops
                               else sum(seen_drops))
    else:
        hd = header.get("dropped_records")
        dropped = hd if isinstance(hd, int) and not isinstance(hd, bool) else None

    trace = Trace(
        workload_id=str(header.get("workload_id") or "live-window"),
        fingerprint=str(header.get("fingerprint") or digest.hexdigest()[:16]),
        run_id=str(header.get("run_id") or Path(path).name),
        device_count=int(header.get("device_count") or len(count_by) or 1),
        vendor=str(header.get("vendor") or "nvidia"),
        captured_at_ns=int(header.get("captured_at_ns") or min(e.start_ns for e in kernels)),
        duration_ns=int(header.get("duration_ns") or span_ns),
        events=list(kernels),
    )
    quality = WindowQuality(
        files=tuple(str(f) for f in files),
        sha256=digest.hexdigest(),
        format="mixed" if raw_idx and canon_idx else "raw_shards" if raw_idx else "canonical",
        kernel_records=n_records,
        bad_timestamps=bad,
        zero_timestamps=zero,
        malformed_lines=malformed,
        collector_dropped_records=dropped,
        scopes={_scope_key(*k): n for k, n in sorted(count_by.items(), key=str)},
        scope=_scope_key(*scope),
        kernels_in_scope=len(kernels),
        device_s=device_ns / 1e9,
        window_s=span_ns / 1e9,
        # A file written without the decoder's `identity` field can still carry
        # an op or layer; say so rather than report those kernels as unnamed.
        identity=dict(Counter(
            e.identity or ("unrecorded" if (e.range_op or e.range_layer is not None)
                           else "none") for e in kernels)),
        identity_problems=tuple(problems),
        op_labelled_share=(op_ns / device_ns) if device_ns else 0.0,
        layer_labelled_share=(layer_ns / device_ns) if device_ns else 0.0,
    )
    return trace, quality


# --------------------------------------------------------------------------- #
# the row                                                                      #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Unpriced:
    """Device time with an identity the graph has no node for.

    ``kind`` says why, because the three cases need different fixes:

    * ``name_mismatch`` -- the graph names the same work differently. K2.6's
      graph emits ``tp_all_reduce_attn`` and ``tp_all_reduce_mlp``; the kernel
      classifier emits ``tp_all_reduce``. ``siblings`` names them and
      ``sibling_floor_ms`` prices them, so the number is visible, but it is NOT
      folded into the ranking: that would be a per-step comparison smuggled in
      beside per-launch ones.
    * ``range_label`` -- an NVTX module range (``language_model``) that reached
      the op field because nothing else named the kernel. It is a container, not
      an op, and no floor exists for it.
    * ``absent`` -- a real op this graph genuinely does not model.
    """

    op: str
    seconds: float
    share_of_device: float
    kind: str
    siblings: tuple[str, ...] = ()
    sibling_floor_ms: float | None = None


@dataclass(frozen=True)
class LeverRef:
    name: str
    lever_class: int | None
    restart_cost: str | None
    recovers_kernel_time: bool
    #: Passed :func:`gitm.optimizer.preconditions.applicable` for this op's dtype
    #: and this deployment. An inapplicable lever is listed and never counted.
    applicable: bool = True
    why_not: str = ""


@dataclass(frozen=True)
class ExplainedRow:
    """One region against its floor, and the lever class aimed at it."""

    region: str
    op: str
    layer: int | None
    phase: str
    bound: str | None
    roofline_bound: str | None
    kernels: int
    observed_ms: float
    #: Sum of the per-launch predictions the point residuals were paired with.
    floor_ms: float | None
    #: Time above the floor: clipped per launch where a launch has its own
    #: prediction, and clipped once over the region where launches share an
    #: op's window floor (ENG-249). Never negative. Equals
    #: ``monitor.recoverable_by_op`` for an op row.
    recoverable_ms: float
    #: observed / floor over the point-paired launches: "how far from its ceiling".
    ratio_to_floor: float | None
    share_of_device: float
    #: ``over_floor`` past the kernel-time band, ``within_band``, ``below_floor``
    #: (a defect, not headroom) or ``unjudgeable``.
    verdict: str
    #: For an op-level row, the layers whose own rows are over the band. Empty
    #: for a layer row, or when the trace names no layers.
    layers_over: tuple[int, ...]
    #: False when no launch could be judged against a point prediction, or none
    #: was over while others were only judged against an interval.
    judgeable: bool
    #: Launches judged against an interval of layer predictions (layer unknown
    #: on an op whose layers differ). They add nothing to ``recoverable_ms``.
    unjudged_kernels: int
    #: The op's stored dtype(s) in the graph, which the lever gate was run with.
    dtypes: tuple[str, ...]
    lever_class: int | None
    lever_class_basis: str
    levers: tuple[LeverRef, ...]
    #: Whole-step levers (batch shape, scheduling, graph capture) apply to every
    #: region and are not counted as explaining this one.
    whole_step_levers: int
    note: str


@dataclass(frozen=True)
class KernelShare:
    """One kernel name inside the headline op: where the op's time went.

    A graph node is one prediction; the runtime may run it as several kernels
    (moe_routed on K2.6: five). The floor is what the node's bytes and FLOPs
    cost, so the kernels that move the bytes carry it, and the rest (sorting,
    alignment, activation) are time the roofline has no term for (ENG-250).
    This split is what tells headroom in the big kernels from latency in the
    small ones.
    """

    name: str
    launches: int
    observed_ms: float
    mean_us: float
    #: Share of the op's observed time.
    share_of_op: float
    #: Launches per graph node per step, when the step count is established.
    per_node_per_step: float | None = None


#: Kernel names listed under the headline op; the rest are summed into one line.
ROW_KERNELS_TOP = 8


@dataclass
class GapReport:
    schema: str
    trace: WindowQuality
    basis: dict[str, Any]
    coverage: dict[str, Any]
    #: The headline: the op with the most recoverable time among those past the
    #: band, summed over the layers that are, with ``layers_over`` naming where.
    #: None when nothing is past the band.
    row: ExplainedRow | None
    #: Per op, summed over layers, most recoverable first.
    ops: list[ExplainedRow]
    #: Per (op, layer) where the trace names layers, else the same as ``ops``.
    rows: list[ExplainedRow]
    band: float
    #: Share of device time in kernels whose own name says decode / prefill;
    #: ``unknown`` is the rest. The floor is a decode-step floor.
    phase_share: dict[str, float]
    #: Ops the classifier named that the graph has no node for, with seconds:
    #: time that could not be judged at all. Usually a vocabulary mismatch.
    unpriced_ops: list[Unpriced]
    #: Decode steps the window covers, counted from ``steps_anchor``, an op that
    #: runs one kernel per graph node. ``None`` when no step count makes the
    #: ops' launch counts whole multiples of it. Cross-check: steps x batch
    #: should be about the tokens the engine says it generated in the window.
    steps_in_window: float | None
    #: The op the step count was taken from.
    steps_anchor: str | None
    #: Per op, kernels the runtime launches per graph node per step, where the
    #: step count explains it. A value above 1 means ``residuals`` counts that
    #: op's floor that many times over (ENG-249).
    kernels_per_node: dict[str, int]
    #: Ops past the band (in total or in some layers) that no applicable lever names.
    uncovered_ops: list[str]
    warnings: list[str] = field(default_factory=list)
    #: The headline op's kernels by name, most time first (:class:`KernelShare`).
    #: Over the whole op, not only ``row.layers_over``. Empty with no row.
    row_kernels: list[KernelShare] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["trace"]["bad_share"] = self.trace.bad_share
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, allow_nan=False)


def _lever_class(op: str, library: Sequence[InterventionSpec], gates: Sequence[GateContext]
                 ) -> tuple[int | None, str, tuple[LeverRef, ...]]:
    refs: list[LeverRef] = []
    for s in levers_naming(op, library):
        ok, why = False, "no deployment facts to gate against"
        for g in gates:
            ok, why = applicable(s, g)
            if ok:
                break
        refs.append(LeverRef(s.name, s.lever_class, s.restart_cost,
                             bool(s.recovers_kernel_time), ok, "" if ok else why))
    usable = [r for r in refs if r.applicable]
    for basis, pool in ((BASIS_RECOVERS, [r for r in usable if r.recovers_kernel_time]),
                        (BASIS_AIMED, usable)):
        classes = [r.lever_class for r in pool if r.lever_class is not None]
        if classes:
            return min(classes), basis, tuple(refs)
    return None, (BASIS_INAPPLICABLE if refs else BASIS_NONE), tuple(refs)


def _phases(trace: Trace) -> tuple[dict[str, str], dict[str, float]]:
    """Per op, the phase its kernels name themselves (``unknown`` when none do,
    ``mixed`` when they split), and the window's share of device time per phase."""
    seen: dict[str, dict[str, int]] = {}
    total: dict[str, int] = {"decode": 0, "prefill": 0, "unknown": 0}
    for k in trace.kernels():
        ph = classify_phase(k.name)
        ns = k.end_ns - k.start_ns
        total[ph or "unknown"] += ns
        op = observed_op(k.name, k.range_op)
        if op is None or ph is None:
            continue
        bucket = seen.setdefault(op, {})
        bucket[ph] = bucket.get(ph, 0) + ns
    out: dict[str, str] = {}
    for op, by in seen.items():
        top, ns = max(by.items(), key=lambda kv: kv[1])
        out[op] = top if ns >= 0.8 * sum(by.values()) else "mixed"
    all_ns = sum(total.values()) or 1
    return out, {k: v / all_ns for k, v in total.items()}


def _note(*, verdict: str, layer: int | None, unjudged: int, basis: str, layers_known: bool
          ) -> str:
    bits = []
    if verdict == UNJUDGEABLE:
        bits.append("layer unknown on an op whose layers are predicted differently, so "
                    "it was judged against an interval: may be over, by an unknown amount")
    elif unjudged:
        bits.append(f"{unjudged:,} launch(es) had no layer and were judged against an "
                    "interval; they add nothing here, so the time above the floor is a "
                    "lower bound")
    if verdict == BELOW_FLOOR:
        bits.append("under its floor by more than the band: the pairing or the model is "
                    "off for this op (it may lower to several kernels per node, each judged "
                    "against the whole node). Not headroom")
    if verdict != UNJUDGEABLE and layer is None and not layers_known:
        bits.append("no layer: this window's kernels carry no per-layer identity")
    if basis == BASIS_AIMED:
        bits.append("levers here name the op but act through capacity or layout, "
                    "not this op's kernel time")
    elif basis == BASIS_INAPPLICABLE:
        bits.append("levers name this op but none applies to this deployment (see each "
                    "lever's reason); whole-step levers still apply (a candidate for "
                    "ENG-102 to propose a lever class)")
    elif basis == BASIS_NONE:
        bits.append("no lever in library.yaml names this op; whole-step levers still apply "
                    "(a candidate for ENG-102 to propose a lever class)")
    return "; ".join(bits)


@dataclass(frozen=True)
class StepCount:
    steps: float | None
    anchor: str | None
    kernels_per_node: dict[str, int]
    #: Ops whose launches per graph node per step are not a whole number under
    #: the count used, with the ratio. Only filled when the count comes from
    #: :data:`STEP_ANCHOR`: the op's graph has a different node count from what
    #: the runtime launches (K2.6: 3 router kernels per layer, 2 router nodes).
    unfit: dict[str, float] = field(default_factory=dict)


#: How far launches / (nodes x steps) may sit from a whole number and still
#: count as that many kernels per node.
STEP_TOLERANCE = 0.1
#: Share of launches the step count has to explain as whole multiples.
STEP_MIN_EXPLAINED = 0.9
#: The op counted when no step count makes enough launches whole. One graph
#: node and one kernel per forward pass, and the op ``monitor.residuals`` counts
#: steps from (ENG-249), so the floors and this count come from the same place.
#: On job 678 it gives 4,072 steps, 260,608 tokens at batch 64, under the run's
#: 262,144 cap.
STEP_ANCHOR = "embed_tokens"


def step_count(launches: dict[str, int], nodes: dict[str, int]) -> StepCount:
    """Decode steps in a window, and how many kernels each op runs per node.

    Each op launches ``k x nodes x steps`` kernels, with ``k`` a whole number:
    1 for most ops, more where the runtime splits a node (on K2.6, moe_routed
    runs 5 per node). Launches / nodes is therefore ``k x steps``, and an
    average over ops is too high by the average ``k``.

    Every op's launches / nodes is tried as the step count. The one kept is the
    largest under which ops holding at least ``STEP_MIN_EXPLAINED`` of the
    launches come out as whole multiples; the largest, because half the true
    count also makes every op whole. It assumes some op runs one kernel per
    node; if none does, every ``k`` shares a factor this cannot see.

    When no count makes ``STEP_MIN_EXPLAINED`` of the launches whole (an op
    whose graph node count differs from the runtime's, as K2.6's router), the
    count is :data:`STEP_ANCHOR`'s launches, if the graph has it as one node.
    The ops that still do not come out whole are returned in ``unfit``.
    """
    per = {op: n / nodes[op] for op, n in launches.items() if n and nodes.get(op)}
    total = sum(launches[op] for op in per)
    if not per or not total:
        return StepCount(None, None, {})

    def whole(s: float) -> dict[str, int]:
        out = {}
        for op, r in per.items():
            k = round(r / s)
            if k >= 1 and abs(r / s - k) <= STEP_TOLERANCE:
                out[op] = k
        return out

    best: tuple[float, str, dict[str, int]] | None = None
    for anchor, s in per.items():
        ks = whole(s)
        if sum(launches[op] for op in ks) < STEP_MIN_EXPLAINED * total:
            continue
        if best is None or s > best[0]:
            best = (s, anchor, ks)
    if best is None:
        if nodes.get(STEP_ANCHOR) != 1 or STEP_ANCHOR not in per:
            return StepCount(None, None, {})
        steps = per[STEP_ANCHOR]
        ks = whole(steps)
        unfit = {op: round(r / steps, 2) for op, r in sorted(per.items()) if op not in ks}
        return StepCount(steps, STEP_ANCHOR, dict(sorted(ks.items())), unfit)
    _, anchor, ks = best
    # Refit on every op it explains, not the anchor alone.
    steps = sum(launches[op] for op in ks) / sum(k * nodes[op] for op, k in ks.items())
    return StepCount(steps, anchor, dict(sorted(ks.items())))


def _default_gate(basis: dict[str, Any]) -> GateContext:
    tp = int(basis.get("tp") or 1)
    kv = basis.get("kv_cache_len")
    return GateContext(
        workload="vllm-decode", hardware=basis.get("hardware"),
        kv_cache_len=int(kv) if kv is not None else None,
        num_gpus=tp, has_collective=tp > 1, has_interconnect=tp > 1)


def explain(
    trace: Trace, graph: Graph, library: Iterable[InterventionSpec], *,
    quality: WindowQuality, basis: dict[str, Any] | None = None, top: int = 5,
    res: Residuals | None = None, band: float | None = None,
    gate: GateContext | None = None,
) -> GapReport:
    """Build the report for an already-loaded window and graph.

    ``gate`` is the deployment the levers are checked against; without one, a
    gate is built from ``basis`` (hardware, context length, TP). Its ``dtype``
    is the serving dtype; left unset, it is the graph model's ``act_dtype``.
    """
    library = list(library)
    basis = dict(basis or {})
    res = res if res is not None else residuals(trace, graph)
    device_s = quality.device_s or 1e-12
    phases, phase_share = _phases(trace)
    layers_known = quality.layer_labelled_share > 0
    band = _default_band() if band is None else band
    gate = gate if gate is not None else _default_gate(basis)
    # The model filter (ENG-225) gates on model facts, and a fact left unset
    # never rejects. A window carries no checkpoint config, but the graph it is
    # priced against does say what the gate needs: whether there are routed
    # experts, and their stored format, which is what ``ModelFacts.weight_format``
    # means for a quantized MoE checkpoint. Without them DeepGEMM (fp8 experts
    # only) read as applicable to K2.6's INT4 experts.
    routed = sorted({str(d) for n in graph.nodes if n.op == "moe_routed"
                     for d in [getattr(n.prediction, "dtype", None)] if d})
    facts: dict[str, Any] = {}
    if gate.is_moe is None and graph.nodes:
        facts["is_moe"] = any(n.op == "moe_routed" for n in graph.nodes)
    if gate.weight_format is None and len(routed) == 1:
        facts["weight_format"] = routed[0]
    # The attention kinds the FlashInfer lever gates on (``attention_kinds``)
    # come from is_mla and mixed_layers; with both unset it passes on K2.6,
    # whose every layer is latent attention. A latent KV rank in the graph's
    # model is MLA, as ``ModelFacts`` reads it from the config. The layers are
    # one kind when every attention node is priced by the same formula, which
    # is the model the floor itself judges the window against. Anything less
    # certain stays unset: can't tell never rejects.
    if gate.is_mla is None and (getattr(graph.model, "kv_lora_rank", 0) or 0) > 0:
        facts["is_mla"] = True
    attn = [n for n in graph.nodes if n.op == "attn_score_value"]
    if gate.mixed_layers is None and attn and len({_class_key(n) for n in attn}) == 1:
        facts["mixed_layers"] = False
    if facts:
        gate = replace(gate, **facts)

    # The dtype levers gate on (``requires_dtype``) is the serving dtype: the
    # activations, vLLM's ``model_config.dtype`` (``planner.context._engine_dtype``).
    # An op's stored dtype is its weights' format and says nothing about that:
    # Qwen3.5-397B-A17B-FP8 prices attention at fp8 and runs it on bf16
    # activations, and gating on fp8 rejected every attention lever that needs
    # fp16 or bf16. A window carries no engine config, so unless the caller gave
    # one it comes from the graph's model, whose ``act_dtype`` is the same thing.
    # Stored formats stay in ``weight_format``, above.
    if gate.dtype is None and getattr(graph.model, "act_dtype", None):
        gate = replace(gate, dtype=str(graph.model.act_dtype))

    # Each op's stored dtype, shown beside its verdict.
    op_dtypes: dict[str, list[str]] = {}
    for node in graph.nodes:
        dt = getattr(node.prediction, "dtype", None)
        if dt and dt not in op_dtypes.setdefault(node.op, []):
            op_dtypes[node.op].append(dt)

    # Time above the floor is summed two ways, as ``monitor.recoverable_by_op``
    # does. A launch paired with its own prediction is clipped per launch. A
    # launch carrying a share of its op's window floor (``window_floor``, set by
    # ``residuals`` once ENG-249's per-step allocation applies) is not a
    # prediction of that kernel, so those differences are summed signed and
    # clipped once per region. Clipping them per launch counted every kernel
    # that ran long and none that ran short: on job 678 it put moe_routed at
    # 44,375 ms above its floor when observed minus floor is 19,865 ms.
    def blank() -> dict[str, Any]:
        return {"n": 0, "obs": 0.0, "pred": 0.0, "obs_pt": 0.0, "point_gap": 0.0,
                "window_diff": 0.0, "points": 0, "intervals": 0, "bounds": {}}

    def gap(g: dict[str, Any]) -> float:
        return g["point_gap"] + max(0.0, g["window_diff"])

    def add(g: dict[str, Any], kr: KernelResidual) -> None:
        t_obs = kr.t_obs_s or 0.0
        g["n"] += 1
        g["obs"] += t_obs
        if kr.bound:
            g["bounds"][kr.bound] = g["bounds"].get(kr.bound, 0.0) + t_obs
        if kr.interval_based or kr.t_obs_s is None or kr.t_pred_s is None:
            g["intervals"] += 1
            return
        g["points"] += 1
        g["pred"] += kr.t_pred_s
        g["obs_pt"] += t_obs
        if getattr(kr, "window_floor", False):
            g["window_diff"] += t_obs - kr.t_pred_s
        else:
            g["point_gap"] += max(0.0, t_obs - kr.t_pred_s)

    per_layer: dict[tuple[str, int | None], dict[str, Any]] = {}
    per_op: dict[str, dict[str, Any]] = {}
    for kr in res.per_kernel:
        add(per_layer.setdefault((kr.op, kr.layer), blank()), kr)
        add(per_op.setdefault(kr.op, blank()), kr)

    def verdict(g: dict[str, Any]) -> str:
        # As ``monitor.recoverable_by_op``: nothing over while some launches were
        # only judged against an interval is "cannot say", not "at its floor".
        if not g["points"] or (gap(g) <= 0 and g["intervals"]):
            return UNJUDGEABLE
        if g["pred"] <= 0:
            return OVER_BAND if g["obs_pt"] > 0 else WITHIN_BAND
        ratio = g["obs_pt"] / g["pred"]
        if ratio > 1.0 + band:
            return OVER_BAND
        return BELOW_FLOOR if ratio < 1.0 - band else WITHIN_BAND

    lever_cache: dict[str, tuple[int | None, str, tuple[LeverRef, ...]]] = {}
    whole = sum(1 for s in library if s.whole_step and applicable(s, gate)[0])

    def build(op: str, layer: int | None, g: dict[str, Any],
              layers_over: tuple[int, ...] = ()) -> ExplainedRow:
        dtypes = tuple(op_dtypes.get(op, ()))
        if op not in lever_cache:
            lever_cache[op] = _lever_class(op, library, [gate])
        cls, cls_basis, refs = lever_cache[op]
        v = verdict(g)
        raw_bound = max(g["bounds"].items(), key=lambda kv: kv[1])[0] if g["bounds"] else None
        return ExplainedRow(
            region=op if layer is None else f"{op}@L{layer}",
            op=op, layer=layer, phase=phases.get(op, "unknown"),
            bound=normalize_bound(raw_bound), roofline_bound=raw_bound,
            kernels=g["n"], observed_ms=g["obs"] * 1e3,
            floor_ms=g["pred"] * 1e3 if g["points"] else None,
            recoverable_ms=gap(g) * 1e3,
            ratio_to_floor=(g["obs_pt"] / g["pred"]) if g["points"] and g["pred"] > 0 else None,
            share_of_device=g["obs"] / device_s, verdict=v, layers_over=layers_over,
            judgeable=v != UNJUDGEABLE, unjudged_kernels=g["intervals"], dtypes=dtypes,
            lever_class=cls, lever_class_basis=cls_basis, levers=refs,
            whole_step_levers=whole,
            note=_note(verdict=v, layer=layer, unjudged=g["intervals"], basis=cls_basis,
                       layers_known=layers_known or bool(layers_over)),
        )

    def order(rs: list[ExplainedRow]) -> list[ExplainedRow]:
        # Past the band first, then by recoverable time; a region that cannot be
        # judged, or is under its floor, never outranks a measured one.
        rank = {OVER_BAND: 0, WITHIN_BAND: 1, BELOW_FLOOR: 2, UNJUDGEABLE: 3}
        return sorted(rs, key=lambda r: (rank[r.verdict], -r.recoverable_ms,
                                         -r.observed_ms, r.region))

    layer_rows = order([build(op, ly, g) for (op, ly), g in per_layer.items()])
    over_by_op: dict[str, list[int]] = {}
    for r in layer_rows:
        if r.layer is not None and r.verdict == OVER_BAND:
            over_by_op.setdefault(r.op, []).append(r.layer)
    op_rows = order([build(op, None, g, tuple(sorted(over_by_op.get(op, ()))))
                     for op, g in per_op.items()])
    # The headline names the region, not the op's average. Where some layers are
    # past the band, it is those layers summed: a hot block inside an otherwise
    # healthy op reads as 1.3x over the op and 2.5x over where it actually is.
    # Where the trace names no layers, it is the op, if the op is past the band.
    headline: list[ExplainedRow] = []
    for r in op_rows:
        if r.layers_over:
            g = blank()
            for ly in r.layers_over:
                part = per_layer[(r.op, ly)]
                for key in ("n", "obs", "pred", "obs_pt", "point_gap", "window_diff",
                            "points", "intervals"):
                    g[key] += part[key]
                for b_, t in part["bounds"].items():
                    g["bounds"][b_] = g["bounds"].get(b_, 0.0) + t
            hot = build(r.op, None, g, r.layers_over)
            headline.append(replace(hot, region=f"{r.op}@{layer_ranges(r.layers_over)}"))
        elif r.verdict == OVER_BAND and r.recoverable_ms > 0:
            headline.append(r)
    headline.sort(key=lambda r: (-r.recoverable_ms, r.region))

    # How many decode steps this window covers. Not launches / nodes averaged
    # over ops: the runtime lowers some nodes to several kernels, so that
    # average overstates the step count (1.5x on a real K2.6 window). Counted
    # from an op that runs one kernel per node, see ``step_count``.
    nodes_per_op: dict[str, int] = {}
    for gn in graph.nodes:
        nodes_per_op[gn.op] = nodes_per_op.get(gn.op, 0) + 1
    steps = step_count({op: g["n"] for op, g in per_op.items()}, nodes_per_op)
    steps_in_window = steps.steps

    # Time the classifier named but the graph cannot price. Kept apart from
    # unclassified kernels: these have an identity, just not the graph's.
    raw: dict[str, float] = {}
    for ke in trace.kernels():
        named = observed_op(ke.name, ke.range_op)
        if named is not None and named in res.dropped_ops:
            raw[named] = raw.get(named, 0.0) + (ke.end_ns - ke.start_ns) / 1e9

    graph_ops = set(nodes_per_op)
    range_labels = {k.range_op for k in trace.kernels() if k.range_op} - set(_OP_RULES)
    unpriced: list[Unpriced] = []
    for op, sec in sorted(raw.items(), key=lambda kv: -kv[1]):
        siblings = tuple(sorted(o for o in graph_ops if o.startswith(op + "_")))
        if siblings:
            per_step = sum(gn.prediction.t_pred_s for gn in graph.nodes
                           if gn.op in siblings)
            unpriced.append(Unpriced(
                op=op, seconds=sec, share_of_device=sec / device_s, kind="name_mismatch",
                siblings=siblings,
                sibling_floor_ms=(per_step * steps_in_window * 1e3)
                if steps_in_window else None))
        else:
            kind = ("range_label" if op in range_labels and op not in _OP_RULES else "absent")
            unpriced.append(Unpriced(op=op, seconds=sec, share_of_device=sec / device_s,
                                     kind=kind))

    warnings = []
    if quality.bad_timestamps:
        warnings.append(f"{quality.bad_timestamps:,} kernel record(s) with unusable timestamps "
                        f"were dropped ({quality.bad_share:.2%}, under the rejection threshold)")
    if quality.collector_dropped_records:
        n = quality.collector_dropped_records
        warnings.append("the collector reported losing "
                        + ("records it could not count" if n < 0 else f"{n:,} record(s)")
                        + " in this window; the row describes what was kept")
    if len(quality.scopes) > 1:
        warnings.append(f"{len(quality.scopes)} workers in the window; explained {quality.scope} "
                        "(under TP every rank runs the same kernels)")
    if not layers_known:
        why = ("its kernels were named by kernel name only (no marker or graph-node "
               "identity in the window)" if quality.op_labelled_share == 0
               else "its ranges name ops and no layer")
        warnings.append(f"rows name ops, not layers: {why}")
    warnings += [f"identity: {p}" for p in quality.identity_problems]
    if phase_share.get("prefill", 0.0) >= 0.01:
        warnings.append(f"{phase_share['prefill']:.1%} of device time is in kernels whose name "
                        "says prefill; the floor is a decode-step floor, so they read over")
    if steps.steps is None and per_op:
        warnings.append("no step count makes every op's launches a whole multiple of its "
                        "graph nodes, so steps_in_window is not established")
    if steps.unfit:
        warnings.append(f"steps counted from {steps.anchor}, one kernel per forward step: no "
                        "count makes enough ops' launches a whole multiple of their graph "
                        "nodes. These ops launch a fractional number of kernels per graph "
                        "node, so the graph's node count for them differs from what ran: "
                        + ", ".join(f"{op} x{k:g}" for op, k in steps.unfit.items()))
    split = {op: k for op, k in steps.kernels_per_node.items() if k > 1}
    if split:
        warnings.append("ops the runtime runs as several kernels per graph node, so each "
                        "node's floor is counted that many times over (ENG-249): "
                        + ", ".join(f"{op} x{k}" for op, k in split.items()))
    below = [r for r in op_rows if r.verdict == BELOW_FLOOR and r.share_of_device >= 0.01]
    if below:
        warnings.append("under their floor by more than the band (pairing or model defect, "
                        "not headroom): "
                        + ", ".join(f"{r.op} ({r.ratio_to_floor:.2f}x)" for r in below))
    for u in unpriced:
        if u.share_of_device < 0.01:
            continue
        head = f"{u.op}: {u.seconds * 1e3:.1f} ms ({u.share_of_device:.1%} of device time)"
        if u.kind == "name_mismatch":
            floor = (f", whose floor is {u.sibling_floor_ms:.1f} ms"
                     if u.sibling_floor_ms is not None else "")
            warnings.append(f"{head} is this graph's {' + '.join(u.siblings)}{floor}, under "
                            "another name. Not ranked: the names have to be reconciled in the "
                            "shared op vocabulary first")
        elif u.kind == "range_label":
            warnings.append(f"{head} is labelled with an NVTX module range, not an op, so no "
                            "floor exists for it. Its kernels are unnamed by every op rule")
        else:
            warnings.append(f"{head} is classified but this graph has no node of that name, so "
                            "it is not judged against any floor")
    unclassified_s = res.dropped_time_s - sum(u.seconds for u in unpriced)
    if unclassified_s / device_s >= 0.05:
        warnings.append(f"{unclassified_s / device_s:.1%} of device time is in kernels no rule "
                        f"names ({UNCLASSIFIED})")

    row_kernels: list[KernelShare] = []
    if headline:
        head_op = headline[0].op
        by_name: dict[str, list[float]] = {}
        for ke in trace.kernels():
            if observed_op(ke.name, ke.range_op) == head_op:
                acc = by_name.setdefault(ke.name, [0, 0.0])
                acc[0] += 1
                acc[1] += (ke.end_ns - ke.start_ns) / 1e9
        op_s = sum(s for _, s in by_name.values()) or 1e-12
        head_nodes = nodes_per_op.get(head_op, 0)
        ranked = sorted(by_name.items(), key=lambda kv: (-kv[1][1], kv[0]))

        def share(name: str, n: int, s: float) -> KernelShare:
            per = (n / (head_nodes * steps_in_window)
                   if steps_in_window and head_nodes else None)
            return KernelShare(name=name, launches=n, observed_ms=s * 1e3,
                               mean_us=s / n * 1e6 if n else 0.0, share_of_op=s / op_s,
                               per_node_per_step=round(per, 3) if per is not None else None)

        row_kernels = [share(name, int(n), s) for name, (n, s) in ranked[:ROW_KERNELS_TOP]]
        rest = ranked[ROW_KERNELS_TOP:]
        if rest:
            row_kernels.append(share(f"({len(rest)} other kernel names)",
                                     int(sum(n for _, (n, _s) in rest)),
                                     sum(s for _, (_n, s) in rest)))

    basis.setdefault("floor", "one decode step at the stated batch and context, per launch")
    return GapReport(
        schema=SCHEMA, trace=quality, basis=basis, coverage=res.coverage(),
        row=headline[0] if headline else None,
        ops=op_rows[:top] if top else op_rows,
        rows=layer_rows[:top] if top else layer_rows, band=band,
        phase_share={k: round(v, 6) for k, v in phase_share.items()},
        unpriced_ops=unpriced, steps_in_window=steps_in_window,
        steps_anchor=steps.anchor, kernels_per_node=steps.kernels_per_node,
        uncovered_ops=sorted({r.op for r in headline
                              if r.lever_class_basis in (BASIS_NONE, BASIS_INAPPLICABLE)}),
        warnings=warnings, row_kernels=row_kernels,
    )


def _graph_for(model: str, *, gpu: str, batch: int, kv_len: int, tp: int, ep: int = 1,
               spec_tokens: int = 0, kv_cache_dtype: str = "auto"
               ) -> tuple[Graph, dict[str, Any]]:
    from dataclasses import fields as dc_fields

    from gitm.planner.context import _PEAKS, peak_for_sku
    from gitm.planner.registry import _KV_CACHE_DTYPES, _hardware, _load, _predict
    from gitm.planner.roofline import BatchConfig, ShardingConfig

    # ``_hardware`` falls back to an A100 on a miss and leaves reporting it to
    # the caller. A deviation row priced against the wrong SKU is wrong on every
    # memory-bound node, so this caller refuses.
    if not gpu or peak_for_sku(gpu) is None:
        raise ValueError(f"--gpu {gpu!r} is not a SKU in the hardware catalogue "
                         f"({', '.join(sorted(_PEAKS))}); not pricing against a fallback")
    for name, v in (("batch", batch), ("kv-len", kv_len), ("tp", tp), ("ep", ep)):
        if v < 1:
            raise ValueError(f"--{name} must be at least 1, got {v}")
    spec, family, note = _load(model)
    if family == "dense" or spec is None:
        raise ValueError(f"{model} resolves to the dense family; no per-op graph to pair against")
    if kv_cache_dtype != "auto":
        # As ``gitm plan --kv-cache-dtype``: the catalogue records what vLLM
        # resolves 'auto' to from the checkpoint; an engine launched with an
        # explicit dtype stores its cache in that one, on both halves of an MLA
        # entry. Halving the cache bytes halves the attention floor.
        if kv_cache_dtype not in _KV_CACHE_DTYPES:
            raise ValueError(f"--kv-cache-dtype {kv_cache_dtype!r}: expected auto or one of "
                             f"{', '.join(sorted(_KV_CACHE_DTYPES))}")
        names = {f.name for f in dc_fields(spec)}
        kv = {n: _KV_CACHE_DTYPES[kv_cache_dtype]
              for n in ("kv_dtype", "kv_rope_dtype") if n in names}
        if not kv:
            raise ValueError(f"--kv-cache-dtype does not apply to the {family} family")
        spec = replace(spec, **kv)
    hw = _hardware(gpu)
    graph = _predict(spec, family, hw,
                     BatchConfig(batch=batch, kv_cache_len=kv_len, speculative_tokens=spec_tokens),
                     ShardingConfig(tp=tp, ep=ep))
    return graph, {
        "model": model, "model_resolved": getattr(spec, "name", None), "family": family,
        "hardware": getattr(hw, "name", gpu), "batch": batch, "kv_cache_len": kv_len,
        "kv_cache_dtype": kv_cache_dtype,
        "tp": tp, "ep": ep, "speculative_tokens": spec_tokens,
        "graph_nodes": len(graph.nodes), "graph_step_pred_s": graph.total_pred_s,
        "graph_note": note,
    }


def explain_trace(
    path: str | Path, *, model: str, gpu: str, batch: int, kv_len: int, tp: int,
    ep: int = 1, spec_tokens: int = 0, kv_cache_dtype: str = "auto",
    pid: int | None = None, device: int | None = None,
    top: int = 5, max_bad_share: float = DEFAULT_MAX_BAD_SHARE,
    library: Iterable[InterventionSpec] | None = None,
) -> GapReport:
    """Read a window, price the model's graph, and explain the gap.

    ``gpu``, ``batch``, ``kv_len`` and ``tp`` have no defaults: each one moves
    the floor, and a row built against a guess is wrong without looking wrong.
    """
    from gitm.kernels.library import load_library

    graph, basis = _graph_for(model, gpu=gpu, batch=batch, kv_len=kv_len, tp=tp, ep=ep,
                              spec_tokens=spec_tokens, kv_cache_dtype=kv_cache_dtype)
    trace, quality = load_window(path, pid=pid, device=device, max_bad_share=max_bad_share)
    lib = list(library) if library is not None else load_library(workload="vllm-decode")
    return explain(trace, graph, lib, quality=quality, basis=basis, top=top)


# --------------------------------------------------------------------------- #
# output                                                                       #
# --------------------------------------------------------------------------- #
def _fmt(v: float | None, spec: str = "9.3f") -> str:
    return format(v, spec) if v is not None else "-".rjust(int(spec.split(".")[0]))


def layer_ranges(layers: Sequence[int]) -> str:
    """``(10, 11, 12, 20)`` → ``L10-12, L20``."""
    spans: list[tuple[int, int]] = []
    for ly in sorted(layers):
        if spans and spans[-1][1] == ly - 1:
            spans[-1] = (spans[-1][0], ly)
        else:
            spans.append((ly, ly))
    return ", ".join(f"L{a}" if a == b else f"L{a}-{b}" for a, b in spans)


def _table(title: str, rows: Sequence[ExplainedRow]) -> list[str]:
    out = ["", title, f"  {'region':28s} {'obs_ms':>9s} {'floor_ms':>9s} {'ratio':>6s} "
                      f"{'over_ms':>9s} {'class':>5s}  verdict"]
    for x in rows:
        ratio = f"{x.ratio_to_floor:6.2f}" if x.ratio_to_floor is not None else "     -"
        cls = str(x.lever_class) if x.lever_class is not None else "-"
        out.append(f"  {x.region[:28]:28s} {x.observed_ms:9.3f} {_fmt(x.floor_ms)} {ratio} "
                   f"{x.recoverable_ms:9.3f} {cls:>5s}  {x.verdict}")
    return out


def render(rep: GapReport) -> str:
    q, b = rep.trace, rep.basis
    resolved = b.get("model_resolved")
    model = b.get("model") if resolved in (None, b.get("model")) else f"{b.get('model')} = {resolved}"
    ident = ", ".join(f"{k} {v:,}" for k, v in sorted(q.identity.items())) or "-"
    ph = rep.phase_share
    out = [
        f"window   {q.kernels_in_scope:,} kernels, {q.device_s * 1e3:.1f} ms device time over "
        f"{q.window_s:.2f} s ({q.scope}, {q.format})",
        f"identity {ident}; layer on {q.layer_labelled_share:.0%} of device time",
        f"graph    {model} [{b.get('family')}] on {b.get('hardware')}, tp={b.get('tp')} "
        f"ep={b.get('ep')} batch={b.get('batch')} kv={b.get('kv_cache_len')} "
        f"kv-cache-dtype={b.get('kv_cache_dtype', 'auto')}",
        f"floor    {b.get('floor')}; kernels named decode {ph.get('decode', 0):.0%}, "
        f"prefill {ph.get('prefill', 0):.0%}, unnamed {ph.get('unknown', 0):.0%}",
        f"matched  {rep.coverage.get('matched_time_fraction') or 0:.1%} of device time paired "
        f"to a floor; band ±{rep.band:.0%}",
        "",
    ]
    r = rep.row
    if r is None:
        out.append("no region is past its floor's band in this window")
    else:
        where = f" in {layer_ranges(r.layers_over)}" if r.layers_over else ""
        cls = f"class {r.lever_class}" if r.lever_class is not None else "no class"
        ratio = f"{r.ratio_to_floor:.2f}x" if r.ratio_to_floor is not None else "ratio ?"
        out += [
            f"ROW      {r.op}{where}  ({r.phase}, {r.bound or 'bound ?'}, "
            f"{'/'.join(r.dtypes) or 'dtype ?'})",
            f"         {r.observed_ms:.2f} ms observed vs {_fmt(r.floor_ms, '.2f')} ms floor "
            f"({ratio}), {r.recoverable_ms:.2f} ms above it = "
            f"{r.recoverable_ms / 1e3 / (q.device_s or 1e-12):.1%} of device time",
            f"         lever class: {cls} [{r.lever_class_basis}]",
        ]
        for lv in r.levers:
            mark = "*" if lv.recovers_kernel_time else " "
            tail = "" if lv.applicable else f"  NOT APPLICABLE: {lv.why_not}"
            out.append(f"           {mark} {lv.name} (class {lv.lever_class}, "
                       f"{lv.restart_cost}){tail}")
        if r.levers:
            out.append("           * = recovers this op's kernel time")
        if r.note:
            out.append(f"         note: {r.note}")
        if rep.row_kernels:
            out += ["", f"{r.op} by kernel (whole op; the floor is the node's bytes and FLOPs, "
                        "so the kernels that move them carry it)",
                    f"  {'kernel':48s} {'launches':>9s} {'obs_ms':>10s} {'mean_us':>8s} "
                    f"{'share':>6s} {'/node/step':>10s}"]
            for ks in rep.row_kernels:
                per = f"{ks.per_node_per_step:10.2f}" if ks.per_node_per_step is not None else (
                    f"{'-':>10s}")
                out.append(f"  {ks.name[:48]:48s} {ks.launches:9,d} {ks.observed_ms:10.3f} "
                           f"{ks.mean_us:8.2f} {ks.share_of_op:6.1%} {per}")
    out += _table("by op", rep.ops)
    if any(x.layer is not None for x in rep.rows):
        out += _table("by layer", rep.rows)
    priced = [u for u in rep.unpriced_ops if u.share_of_device >= 0.005]
    if priced:
        out += ["", "not judged against any floor"]
        for u in priced:
            why = {"name_mismatch": "this graph's " + " + ".join(u.siblings) + ", renamed",
                   "range_label": "an NVTX module range, not an op",
                   "absent": "no node of that name in this graph"}[u.kind]
            floor = (f"  (their floor: {u.sibling_floor_ms:.1f} ms)"
                     if u.sibling_floor_ms is not None else "")
            out.append(f"  {u.op[:28]:28s} {u.seconds * 1e3:9.3f} ms "
                       f"{u.share_of_device:6.1%}  {why}{floor}")
    if rep.steps_in_window:
        out += ["", f"window covers about {rep.steps_in_window:,.0f} decode steps "
                    f"(from {rep.steps_anchor}, one kernel per graph node); "
                    f"at batch {rep.basis.get('batch')} that is "
                    f"{rep.steps_in_window * float(rep.basis.get('batch') or 0):,.0f} tokens, "
                    "which should match what the engine reported generating"]
    if rep.uncovered_ops:
        out += ["", "past the band, and no applicable lever names it (whole-step levers only): "
                + ", ".join(rep.uncovered_ops)]
    if rep.warnings:
        out += [""] + [f"warning  {w}" for w in rep.warnings]
    return "\n".join(out)


def add_arguments(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("trace", type=Path,
                    help="A trace window: canonical trace.jsonl, a collector shard or "
                         "shared-memory segment, or a directory of them.")
    ap.add_argument("--model", required=True,
                    help="The checkpoint the engine served, as a catalogue name or HF id, "
                         "e.g. moonshotai/Kimi-K2.6 (int4) or kimi-k2.6 (NVFP4).")
    ap.add_argument("--gpu", required=True, help="SKU to price the floor against, e.g. h200.")
    ap.add_argument("--batch", type=int, required=True,
                    help="Sequences per decode step in the window (from scheduler stats).")
    ap.add_argument("--kv-len", type=int, required=True, help="Tokens cached per sequence.")
    ap.add_argument("--tp", type=int, required=True, help="Tensor-parallel size.")
    ap.add_argument("--ep", type=int, default=1, help="Expert-parallel size.")
    ap.add_argument("--spec-tokens", type=int, default=0, help="Speculative tokens per step.")
    ap.add_argument("--kv-cache-dtype", default="auto",
                    help="The engine's --kv-cache-dtype when it was given one (e.g. fp8). "
                         "Default auto: what the catalogue entry records for the checkpoint.")
    ap.add_argument("--pid", type=int, default=None, help="Explain this worker PID.")
    ap.add_argument("--device", type=int, default=None, help="Explain this device ID.")
    ap.add_argument("--top", type=int, default=5, help="Rows to list after the headline row.")
    ap.add_argument("--max-bad-share", type=float, default=DEFAULT_MAX_BAD_SHARE,
                    help="Reject the window above this share of unusable timestamps.")
    ap.add_argument("--json", dest="as_json", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="Also write the JSON row here.")
    return ap


def main(argv: list[str] | None = None) -> int:
    """Exit 0 with a row, 1 when nothing is over its floor, 2 on bad input, 3 on a bad window."""
    ap = add_arguments(argparse.ArgumentParser(
        prog="gitm explain-gap",
        description="Name the layer/op off its ceiling in a trace window, and the lever "
                    "class in library.yaml that explains it."))
    args = ap.parse_args(argv)
    try:
        rep = explain_trace(
            args.trace, model=args.model, gpu=args.gpu, batch=args.batch, kv_len=args.kv_len,
            tp=args.tp, ep=args.ep, spec_tokens=args.spec_tokens,
            kv_cache_dtype=args.kv_cache_dtype, pid=args.pid,
            device=args.device, top=args.top, max_bad_share=args.max_bad_share)
    except BadWindow as e:
        print(f"window rejected: {e}", file=sys.stderr)
        return 3
    except (FileNotFoundError, ValueError) as e:
        print(f"cannot explain: {e}", file=sys.stderr)
        return 2
    payload = rep.to_json()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload if args.as_json else render(rep))
    return 0 if rep.row is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Synthetic traffic that varies: quiet stretches, bursts, and mixed prompt lengths (ENG-178).

Steady load never exercises traffic matching or the revert guard, so the on/off window
runner (ENG-183) cannot be tested against it. This builds a :class:`~gitm.traffic.schema.Trace`
out of *phases*, each with its own arrival rate, clustering and length distributions, so the
shape of the traffic changes over the run in ways the traffic-distance metric (ENG-98,
:mod:`gitm.traffic.shift`) can score.

The result is an ordinary canonical trace: ``write_timed_trace`` turns it into the JSONL the
harness replays. Nothing here talks to an engine, and nothing has been replayed on K2.6 / H200;
what is checked (``tests/traffic/test_traffic_varying.py``) is that the metric calls the right stretches
different and the matching stretches the same.

Everything is seeded; the same ``seed`` and phases give the same trace, and
``TraceMeta.sha256`` pins it to the generating parameters.

To get a replay file and the command that replays it against a server::

    python -m gitm.traffic.varying --seed 0 --out varying.jsonl --model Qwen/Qwen3-8B

That writes the timed trace, checks it round-trips, and prints the ``vllm bench serve``
command. It launches nothing; run the printed command on a box that has vLLM and a server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
from dataclasses import asdict, dataclass, replace

import numpy as np

from gitm.traffic.schema import CanonicalRequest, Trace, TraceMeta

__all__ = ["Phase", "DEFAULT_PHASES", "varying_trace", "phase_windows", "slice_trace",
           "replayable", "sample_lengths", "MAX_INPUT", "MAX_OUTPUT"]


@dataclass(frozen=True)
class Phase:
    """One stretch of traffic.

    ``rate_rps`` is the mean arrival rate. ``burst_size`` > 1 makes arrivals come in clumps:
    clump starts are Poisson at ``rate_rps / burst_size`` and every clump holds
    ``burst_size`` requests spread over ``burst_spread_s`` seconds, so the mean rate is
    unchanged (also when the spread is as long as the phase or longer: clumps may start up
    to ``burst_spread_s`` before the phase and only the part inside it is kept) but the
    arrivals are far more clustered than Poisson. Lengths are lognormal,
    given by their median and the log-space sigma.
    """

    name: str
    duration_s: float
    rate_rps: float
    input_median: float
    input_sigma: float = 0.5
    output_median: float = 128.0
    output_sigma: float = 0.5
    burst_size: int = 1
    burst_spread_s: float = 0.5


#: Quiet, then a burst, then long mixed prompts, then back to quiet. The two quiet phases
#: match each other on purpose: a metric that fires on the second one is wrong.
DEFAULT_PHASES: tuple[Phase, ...] = (
    Phase("quiet", 120.0, rate_rps=4.0, input_median=600, output_median=128),
    Phase("burst", 120.0, rate_rps=12.0, input_median=600, output_median=128,
          burst_size=24, burst_spread_s=1.0),
    Phase("mixed_long", 120.0, rate_rps=4.0, input_median=2400, input_sigma=0.9,
          output_median=384, output_sigma=0.7),
    Phase("quiet_again", 120.0, rate_rps=4.0, input_median=600, output_median=128),
)

_MIN_TOKENS = 1
#: Caps on a sampled prompt and reply length, in tokens. Shared with ``arrival_pair``.
MAX_INPUT = 32_768
MAX_OUTPUT = 8_192


def sample_lengths(
    rng: np.random.Generator, n: int, median: float, sigma: float, cap: int,
) -> list[int]:
    """``n`` lognormal lengths around ``median``, rounded and clipped to ``[1, cap]`` tokens."""
    raw = rng.lognormal(math.log(median), sigma, n)
    return [int(min(max(round(x), _MIN_TOKENS), cap)) for x in raw]


def _arrivals(rng: np.random.Generator, p: Phase) -> list[float]:
    """Arrival offsets within the phase, sorted, all in ``[0, duration_s)``."""
    if p.burst_size <= 1:
        n = rng.poisson(p.rate_rps * p.duration_s)
        return sorted(float(t) for t in rng.uniform(0.0, p.duration_s, n))
    # Clumps start anywhere from burst_spread_s before the phase to its end, so a clump that
    # straddles either edge is clipped to the window instead of being dropped. Every point of
    # the window then sees the same density, and the expected count is rate_rps * duration_s.
    lead = p.burst_spread_s
    clumps = rng.poisson(p.rate_rps * (p.duration_s + lead) / p.burst_size)
    starts = rng.uniform(-lead, p.duration_s, clumps)
    out: list[float] = []
    for s in starts:
        offs = rng.uniform(0.0, p.burst_spread_s, p.burst_size)
        out.extend(float(s + o) for o in offs if 0.0 <= s + o < p.duration_s)
    return sorted(out)


def _validate(phases: tuple[Phase, ...]) -> None:
    if not phases:
        raise ValueError("need at least one phase")
    for p in phases:
        if p.duration_s <= 0 or p.rate_rps <= 0:
            raise ValueError(f"phase {p.name!r}: duration_s and rate_rps must be positive")
        if p.input_median <= 0 or p.output_median <= 0:
            raise ValueError(f"phase {p.name!r}: length medians must be positive")
        if p.burst_size < 1 or p.burst_spread_s <= 0:
            raise ValueError(f"phase {p.name!r}: burst_size >= 1 and burst_spread_s > 0")


def _build(seed: int, phases: tuple[Phase, ...]) -> tuple[Trace, list[tuple[str, float, float]]]:
    _validate(phases)
    rng = np.random.default_rng(seed)
    reqs: list[CanonicalRequest] = []
    t0 = 0.0
    counts = []
    for p in phases:
        arr = _arrivals(rng, p)
        ins = sample_lengths(rng, len(arr), p.input_median, p.input_sigma, MAX_INPUT)
        outs = sample_lengths(rng, len(arr), p.output_median, p.output_sigma, MAX_OUTPUT)
        reqs.extend(CanonicalRequest(arrival_s=t0 + a, input_tokens=i, output_tokens=o)
                    for a, i, o in zip(arr, ins, outs, strict=True))
        counts.append(len(arr))
        t0 += p.duration_s
    reqs.sort(key=lambda r: r.arrival_s)
    if not reqs:
        raise ValueError("the phases produced no requests")
    base = reqs[0].arrival_s  # arrival_s is seconds from the first row
    # Rounded to the timed-trace file's precision, so writing and re-reading changes nothing.
    reqs = [CanonicalRequest(arrival_s=round(r.arrival_s - base, 6), input_tokens=r.input_tokens,
                             output_tokens=r.output_tokens) for r in reqs]
    # The phase edges move with the arrivals. Left as generated, a quiet first phase whose first
    # request lands seconds in would put every later edge that many seconds late.
    windows: list[tuple[str, float, float]] = []
    start = -base
    for p in phases:
        windows.append((p.name, round(start, 6), round(start + p.duration_s, 6)))
        start += p.duration_s
    notes = [f"{name}: {a:.0f}-{b:.0f}s, {n} requests"
             for (name, a, b), n in zip(windows, counts, strict=True)]
    spec = json.dumps({"seed": seed, "phases": [asdict(p) for p in phases]}, sort_keys=True)
    meta = TraceMeta(
        source="synthetic-varying", path=f"synthetic:varying/seed={seed}",
        sha256=hashlib.sha256(spec.encode()).hexdigest(),
        rows_read=len(reqs), rows_emitted=len(reqs), span_s=reqs[-1].arrival_s,
        notes=["synthetic: generated, not captured; no prefix or session identity", *notes])
    return Trace(meta=meta, requests=reqs), windows


def varying_trace(
    *, seed: int = 0, phases: tuple[Phase, ...] = DEFAULT_PHASES,
) -> Trace:
    """A canonical trace whose rate, clustering and lengths change phase by phase.

    Arrivals are seconds from the first request, so phase edges are not at multiples of the
    phase length; :func:`phase_windows` gives the edges that match the returned timestamps.
    """
    return _build(seed, phases)[0]


def phase_windows(
    *, seed: int = 0, phases: tuple[Phase, ...] = DEFAULT_PHASES,
) -> list[tuple[str, float, float]]:
    """``(name, start_s, end_s)`` of each phase on the timeline of ``varying_trace(seed=...)``.

    The first start is negative when the first request arrived after the phase began (the
    trace is re-based to its first arrival). Slice with these, not with ``i * duration``.
    """
    return _build(seed, phases)[1]


def slice_trace(trace: Trace, start_s: float, end_s: float) -> Trace:
    """The requests that arrive in ``[start_s, end_s)``, re-based to start at 0.

    The window's span is its nominal length ``end_s - start_s`` (not first-to-last arrival), so
    the rate it reports is requests per second of window. Each kept request keeps its prefix
    blocks, session id and source latency, and the prefix and session counts in the metadata
    are recomputed for the kept requests, so a slice of a captured trace still replays with the
    prefix sharing it had.

    The nominal span is for scoring (``TrafficProfile`` needs the window length). A timed-trace
    file does not store it, and reads back with the span from first to last request, so pass a
    slice through :func:`replayable` before writing it if it will be compared with its replay.
    """
    if end_s <= start_s:
        raise ValueError("end_s must be after start_s")
    kept = [replace(r, arrival_s=r.arrival_s - start_s)
            for r in trace.requests if start_s <= r.arrival_s < end_s]
    sessions = {r.session_id for r in kept if r.session_id is not None}
    has_prefix = trace.meta.has_prefix_identity and any(r.prefix_blocks for r in kept)
    meta = trace.meta.model_copy(update={
        "rows_read": len(kept), "rows_emitted": len(kept), "drops": {},
        "span_s": end_s - start_s,
        "has_prefix_identity": has_prefix,
        "prefix_block_tokens": trace.meta.prefix_block_tokens if has_prefix else None,
        "has_session_identity": bool(sessions),
        "session_rows": sum(1 for r in kept if r.session_id is not None),
        "sessions": len(sessions),
        "notes": [*trace.meta.notes, f"window {start_s:.0f}-{end_s:.0f}s of {trace.meta.path}"]})
    return Trace(meta=meta, requests=kept)


def replayable(trace: Trace) -> Trace:
    """``trace`` as a timed-trace file will read it back: first request at 0, span from first
    request to last. Use it on a :func:`slice_trace` window before ``write_timed_trace``, so the
    rate the file reports matches the slice's own."""
    if not trace.requests:
        raise ValueError("an empty trace cannot be replayed")
    base = trace.requests[0].arrival_s
    reqs = [replace(r, arrival_s=round(r.arrival_s - base, 6)) for r in trace.requests]
    meta = trace.meta.model_copy(update={"span_s": reqs[-1].arrival_s, "notes": [
        *trace.meta.notes, f"re-based to its first request ({base:.3f}s into the window); "
        "span is first to last request"]})
    return Trace(meta=meta, requests=reqs)


def main(argv: list[str] | None = None) -> int:
    """Write the varying trace as a timed trace and print the command that replays it."""
    from gitm.traffic.replay import read_timed_trace, write_timed_trace
    from gitm.traffic.validate import REPLAY_THRESHOLDS, compare

    ap = argparse.ArgumentParser(prog="python -m gitm.traffic.varying")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="varying.jsonl")
    ap.add_argument("--model", default="MODEL")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    a = ap.parse_args(argv)

    trace = varying_trace(seed=a.seed)
    print(trace.meta.summary())
    for note in trace.meta.notes:
        print(f"  note: {note}")
    plan = write_timed_trace(trace, a.out)
    print(f"\nwrote {plan.path} ({plan.requests} requests)")
    report = compare(trace, read_timed_trace(a.out), thresholds=REPLAY_THRESHOLDS)
    print()
    print(report.render())
    cmd = plan.bench_serve_argv(model=a.model, base_url=a.base_url, tokenizer=a.tokenizer)
    print("\n" + shlex.join(cmd))
    print("\n(not run: this launches nothing; replay it on a box with vLLM and a server)")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

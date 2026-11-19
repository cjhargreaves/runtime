"""The goodput verdict: is a change better for the requests a server has to meet?

Raw throughput rejects real wins, because live scheduling levers trade TTFT against
inter-token latency without moving tokens per second. So a change is judged on goodput:
requests per second that met both latency limits.

:func:`goodput_verdict` is written for three callers: re-scoring past runs, the offline
loop's keep or revert, and the on/off window verdict. Nothing calls it or
:func:`records_from_bench` yet. Wiring them is follow-up work, and until then the loop
still keeps or reverts on raw throughput. Callers bring their own noise. ``min_gain``
and ``max_throughput_drop`` are whatever the caller measured, because a run's own A/A
floor and a live engine's baseline windows are different numbers.

This module doesn't size or close windows. Each :class:`Window` is whatever length the
caller cut, in seconds. ``MIN_TAIL_REQUESTS`` only says when the pooled tail can be
read: below it, a gain or a tail breach comes back inconclusive. Sizing a live window by
request count follows the on/off window rules (ENG-177) and belongs in the window runner
(ENG-183, open as #285).

``summarize_requests`` computes a second ``goodput_rps``: placeholder limits, a window
from first arrival to last finish, and a request with a first token but no finish can
pass. ``gitm ingest`` keeps or reverts on that number today (``harness_results``), so
the two can disagree on the same run. Moving ingest onto this module is follow-up work.

Three things here are deliberate:

* **There is no default SLO.** ``summarize_requests`` defaults to 1 s and 50 ms, which
  are untuned placeholders. A verdict against those would read as a real one.
* **The tail is pooled across windows.** A P99 from one 90 s window sits on about two
  requests, so it is noise. Below ``MIN_TAIL_REQUESTS`` a gain or a tail breach is
  inconclusive. A goodput or throughput loss still reverts.
* **The tail guard reads P99s, not attainment.** The SLO pair is the baseline's own
  P99s, and a request has to clear both limits, so about 98% of the baseline's own
  requests pass and a 99% attainment bar would fail the baseline against itself.
  Attainment is still reported.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

from gitm.tracer.vllm_stats import RequestRecord, summarize_requests

#: Measured samples per arm, pooled across its windows, before a P99 is read: 20 tail
#: samples. Counted per limit: a failed request has no TTFT and a one-token reply has no
#: TPOT, so neither counts toward that limit's tail.
MIN_TAIL_REQUESTS = 2000

#: The z value behind :func:`tail_interval`'s two-sided 95% interval.
_Z_95 = 1.96


@dataclass(frozen=True)
class SLO:
    """The latency pair a request has to meet, and where the numbers came from."""

    ttft_s: float
    tpot_s: float
    source: str = ""


#: Kimi K2.6's SLO pair on 8xH200: stock vLLM 0.31.0's own P99s at mid load. TTFT's 95%
#: interval is 1.83 to 2.02 s. TPOT's is 40 to 73 ms, skewed up because the first half of
#: the trace has a heavier TPOT tail (73 ms) than the second (37 ms).
K26_H200_SLO = SLO(
    ttft_s=1.878,
    tpot_s=0.0436,
    source="H200 job 334: stock vLLM 0.31.0, TP8, Mooncake conversation trace at 0.9 req/s, "
    "P99 of 3,000 requests after a 120 s lead",
)


class Window(NamedTuple):
    """Requests attributed to a stretch of time, and that stretch's length.

    Attribute a request to the window it arrived in, so a window's queueing is charged
    to the setting that caused it. Include failed requests: they count against the
    window, and leaving them out lets a change win by dropping work.
    """

    records: Sequence[RequestRecord]
    window_s: float


@dataclass(frozen=True)
class WindowScore:
    """Goodput and tail for one window, or for several pooled."""

    n_requests: int
    n_passed: int
    n_ttft_samples: int  # requests with a TTFT: the tail's sample size, not n_requests
    n_tpot_samples: int  # requests with a TPOT: finished, with two or more tokens
    window_s: float
    goodput_rps: float  # requests that passed / window_s
    attainment: float | None  # requests that passed / n_requests; None with no requests
    output_tok_s: float  # raw throughput, the guardrail
    ttft_p95_s: float | None
    ttft_p99_s: float | None
    tpot_p95_s: float | None
    tpot_p99_s: float | None
    ttft_p99_interval_s: tuple[float, float] | None
    tpot_p99_interval_s: tuple[float, float] | None


@dataclass(frozen=True)
class GoodputVerdict:
    """A keep, a revert, or not enough evidence, and the numbers that decided it."""

    state: Literal["keep", "revert", "inconclusive"]
    reason: str
    goodput_delta_rps: float
    goodput_gain: float | None  # None when the baseline's goodput is zero
    baseline: WindowScore
    candidate: WindowScore
    pairs: tuple[tuple[WindowScore, WindowScore], ...]  # (baseline, candidate) per window


def passes(record: RequestRecord, slo: SLO) -> bool:
    """True if this request met both limits and actually finished.

    ``meets_slo`` allows a missing TPOT for the one-token response that can't have one,
    but a request cut off mid-stream has a missing TPOT too, and that one failed. So does
    a request with no finish time, even after one token: it never completed.
    """
    if not record.meets_slo(slo.ttft_s, slo.tpot_s):
        return False
    if record.finished_wall_s is None:
        return False
    return record.n_output_tokens == 1 or record.tpot_s is not None


def tail_interval(values: Iterable[float], q: float = 0.99) -> tuple[float, float] | None:
    """A distribution-free 95% interval for the ``q`` quantile, from order statistics.

    Deterministic and stdlib-only: two scorings of one run agree. The P99 of a heavy tail
    is often wide, and the width is the point. Near the ends of a small sample, the
    interval reaches the extreme value.
    """
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return None
    centre = q * (n - 1)
    half_width = _Z_95 * math.sqrt(n * q * (1.0 - q))
    low = max(math.floor(centre - half_width), 0)
    high = min(math.ceil(centre + half_width), n - 1)
    return ordered[low], ordered[high]


def score_window(records: Iterable[RequestRecord], slo: SLO, window_s: float) -> WindowScore:
    """Score one window. ``window_s`` is the caller's: goodput is per second of serving."""
    if window_s <= 0:
        raise ValueError(f"window_s must be positive, got {window_s}")
    records = list(records)
    latency = summarize_requests(records, ttft_slo_s=slo.ttft_s, tpot_slo_s=slo.tpot_s)
    n_passed = sum(passes(r, slo) for r in records)
    ttfts = [t for t in (r.ttft_s for r in records) if t is not None]
    tpots = [t for t in (r.tpot_s for r in records) if t is not None]
    return WindowScore(
        n_requests=len(records),
        n_passed=n_passed,
        n_ttft_samples=len(ttfts),
        n_tpot_samples=len(tpots),
        window_s=window_s,
        goodput_rps=n_passed / window_s,
        attainment=n_passed / len(records) if records else None,
        output_tok_s=sum(r.n_output_tokens for r in records) / window_s,
        ttft_p95_s=latency.ttft_p95_s,
        ttft_p99_s=latency.ttft_p99_s,
        tpot_p95_s=latency.tpot_p95_s,
        tpot_p99_s=latency.tpot_p99_s,
        ttft_p99_interval_s=tail_interval(ttfts),
        tpot_p99_interval_s=tail_interval(tpots),
    )


def _pooled(windows: Sequence[Window], slo: SLO) -> WindowScore:
    records = [r for w in windows for r in w.records]
    return score_window(records, slo, sum(w.window_s for w in windows))


def _tail_breach(
    name: str,
    baseline_p99: float | None,
    candidate_p99: float | None,
    candidate_interval: tuple[float, float] | None,
    limit: float,
) -> str | None:
    """Why the candidate's P99 clearly broke the tail, or ``None`` if it didn't.

    A baseline inside the SLO holds the candidate to the SLO. A baseline already past it
    holds the candidate to the baseline, so a server over its limit can still improve:
    otherwise nothing could ever be kept at the load where it matters most. "Clearly" is
    the interval's low end, since the SLO's own P99 carries the same sampling noise.
    """
    if candidate_p99 is None or candidate_interval is None or baseline_p99 is None:
        return None
    bound = max(limit, baseline_p99)
    if candidate_interval[0] <= bound:
        return None
    return f"{name} P99 {candidate_p99:.3f} s is past {bound:.3f} s"


def goodput_verdict(
    baseline: Sequence[Window],
    candidate: Sequence[Window],
    *,
    slo: SLO,
    min_gain: float,
    max_throughput_drop: float,
    min_tail_requests: int = MIN_TAIL_REQUESTS,
) -> GoodputVerdict:
    """Compare a candidate to a baseline over paired windows, in the same order.

    ``min_gain`` is the relative goodput change that clears the caller's noise. The bar
    is never less than one passing request over the baseline's pooled windows, or an
    overloaded baseline at zero goodput would lose to a single request.
    ``max_throughput_drop`` is the relative fall in raw output tokens per second the
    caller's noise allows. Both are required, and neither has a safe default.

    A clear loss reverts on any sample size, because waiting for more requests costs
    users. A gain is kept only with a tail sized to read.
    """
    if not baseline or len(baseline) != len(candidate):
        raise ValueError(
            f"need the same number of paired windows, got {len(baseline)} and {len(candidate)}"
        )
    if min_gain < 0 or max_throughput_drop < 0:
        raise ValueError("min_gain and max_throughput_drop can't be negative")

    base = _pooled(baseline, slo)
    cand = _pooled(candidate, slo)
    delta = cand.goodput_rps - base.goodput_rps
    needed = max(min_gain * base.goodput_rps, 1.0 / base.window_s)
    pairs = tuple(
        (score_window(b.records, slo, b.window_s), score_window(c.records, slo, c.window_s))
        for b, c in zip(baseline, candidate, strict=True)
    )

    def verdict(state: Literal["keep", "revert", "inconclusive"], reason: str) -> GoodputVerdict:
        return GoodputVerdict(
            state=state,
            reason=reason,
            goodput_delta_rps=delta,
            goodput_gain=delta / base.goodput_rps if base.goodput_rps else None,
            baseline=base,
            candidate=cand,
            pairs=pairs,
        )

    if delta < -needed:
        return verdict("revert", f"goodput fell {-delta:.3f} req/s, past {needed:.3f}")
    if cand.output_tok_s < base.output_tok_s * (1.0 - max_throughput_drop):
        return verdict(
            "revert",
            f"output fell from {base.output_tok_s:.1f} to {cand.output_tok_s:.1f} tok/s",
        )

    # Each limit's tail is read on its own measured samples. A limit neither arm has any
    # samples for (no multi-token replies, say) has no tail to check.
    tails = [
        (
            "TTFT",
            min(base.n_ttft_samples, cand.n_ttft_samples),
            max(base.n_ttft_samples, cand.n_ttft_samples) > 0,
            _tail_breach(
                "TTFT", base.ttft_p99_s, cand.ttft_p99_s, cand.ttft_p99_interval_s, slo.ttft_s
            ),
        ),
        (
            "TPOT",
            min(base.n_tpot_samples, cand.n_tpot_samples),
            max(base.n_tpot_samples, cand.n_tpot_samples) > 0,
            _tail_breach(
                "TPOT", base.tpot_p99_s, cand.tpot_p99_s, cand.tpot_p99_interval_s, slo.tpot_s
            ),
        ),
    ]
    breaches = [b for _, n, _, b in tails if b and n >= min_tail_requests]
    if breaches:
        return verdict("revert", "; ".join(breaches))
    if delta <= needed:
        return verdict("inconclusive", f"goodput moved {delta:+.3f} req/s, within {needed:.3f}")
    short = [(name, n) for name, n, applies, _ in tails if applies and n < min_tail_requests]
    if short:
        counts = ", ".join(f"{n} {name}" for name, n in short)
        return verdict(
            "inconclusive",
            f"{counts} samples per arm, below the {min_tail_requests} a P99 needs",
        )
    return verdict("keep", f"goodput rose {delta:.3f} req/s, past {needed:.3f}")


def records_from_bench(doc: Mapping[str, Any]) -> list[RequestRecord]:
    """Per-request records from a ``vllm bench serve --save-detailed`` result.

    Failed requests stay in the list with no first token, so they count against
    the window. The bench reports them with a TTFT of 0.0, which would read as the
    fastest request of the run.

    Timestamps are the bench's own clock, comparable only within one run.
    """
    columns = [doc.get(k) for k in ("start_times", "ttfts", "latencies", "output_lens", "errors")]
    if any(c is None for c in columns):
        raise ValueError("this bench result has no per-request columns: run with --save-detailed")
    records = []
    for start, ttft, latency, n_output, error in zip(*columns, strict=True):
        if error:
            records.append(RequestRecord(arrival_wall_s=start))
            continue
        records.append(
            RequestRecord(
                arrival_wall_s=start,
                first_token_wall_s=start + ttft,
                finished_wall_s=start + latency,
                n_output_tokens=n_output,
            )
        )
    return records

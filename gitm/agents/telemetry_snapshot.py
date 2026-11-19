"""Telemetry snapshot: one set of numbers per window, from the collector's store (ENG-248).

The ranking's signatures (ENG-226) read this snapshot. It is built from the rows the
collector writes (``metrics`` and ``windows`` tables, ENG-83), with engine-neutral field
names, so the signatures don't change between vLLM and SGLang.

Fields:

* **load:** ``offered_rate`` (from the caller: the store can't see the load generator),
  ``served_rate``, ``served_frac``, ``running_p50/p90``, ``waiting_p50/p90``, and
  ``waiting_growth`` (mean waiting in the second half of the ticks minus the first).
* **KV:** ``kv_p90`` and ``preempt_per_s``.
* **latency:** ``ttft_p50/p99`` and ``miss_ttft`` from the TTFT buckets; ``tpot_mean`` from
  TPOT's sum and count; ``miss_tpot`` from the ITL buckets.
* **traffic shape:** ``in_p50/p90``, ``out_p50/p90``, ``in_out_ratio``, ``prefix_hit``.

Engine gauges are summed across DP ranks per tick (vLLM labels each rank's series), so
``running``, ``waiting`` and ``kv_p90`` are totals; the signatures divide by the DP size.

**What the store can't show.** The collector keeps TPOT as sum and count only, so there's
no TPOT p50/p99, and ``miss_tpot`` is the share of decode steps (ITL) over the TPOT
target. ITL is per step, so under speculation it overstates misses. Prefill stalls need
per-request ITL gaps, which the store doesn't keep. Percentiles and miss shares from
buckets are interpolated within a bucket, as Prometheus' ``histogram_quantile`` does. That's
exact at a bucket bound and coarse inside a wide or crowded bucket: on Qwen3-8B (job 723) the
TPOT miss share at 0.02 s, inside vLLM's (0.01, 0.025] ITL bucket, read 0.43 against 0.18
measured; at 0.025 s it matched to 0.006. Put SLO targets on bucket bounds where possible.

A field with no key or no rows is left out of ``fields`` and named in ``missing`` with why,
never set to 0.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

__all__ = ["KEYS", "Snapshot", "snapshot"]

#: Engine-neutral reading -> its core key per engine (the collector's alias tables).
#: ``None``: that engine's alias table has no key for it yet (ENG-233 for SGLang).
KEYS: dict[str, dict[str, str | None]] = {
    "running": {"vllm": "vllm.num_requests_running", "sglang": "sglang.num_running_reqs"},
    "waiting": {"vllm": "vllm.num_requests_waiting", "sglang": "sglang.num_queue_reqs"},
    "kv_usage": {"vllm": "vllm.kv_cache_usage_perc", "sglang": None},
    "preemptions": {"vllm": "vllm.num_preemptions", "sglang": None},
    "finished": {"vllm": "gen_ai.server.request.count", "sglang": "sglang.request_count"},
    "ttft": {"vllm": "gen_ai.server.time_to_first_token", "sglang": "sglang.time_to_first_token"},
    "tpot": {"vllm": "gen_ai.server.time_per_output_token", "sglang": None},
    "itl": {"vllm": "vllm.inter_token_latency", "sglang": "sglang.inter_token_latency"},
    "prompt_tokens": {"vllm": "vllm.request_prompt_tokens",
                      "sglang": "sglang.request_prompt_tokens"},
    "output_tokens": {"vllm": "vllm.request_generation_tokens",
                      "sglang": "sglang.request_generation_tokens"},
    "prefix_queries": {"vllm": "vllm.prefix_cache_queries", "sglang": None},
    "prefix_hits": {"vllm": "vllm.prefix_cache_hits", "sglang": None},
    "prefix_hit_rate": {"vllm": None, "sglang": "sglang.radix_cache_hit_rate"},
}
#: Gauges summed across DP ranks per tick. SGLang's hit rate is a rate, so it's averaged.
_GAUGES = ("running", "waiting", "kv_usage")


@dataclass
class Snapshot:
    engine: str
    seconds: float
    #: Field -> value. Only fields that could be computed.
    fields: dict[str, float]
    #: Field -> why it's missing, naming the key or input.
    missing: dict[str, str] = field(default_factory=dict)
    #: Rows dropped as unusable, each with why.
    problems: list[str] = field(default_factory=list)


@dataclass
class _Hist:
    #: Upper bound -> observations at or below it (the collector's per-window bucket deltas).
    buckets: dict[float, float] = field(default_factory=lambda: defaultdict(float))
    total: float = 0.0
    count: float = 0.0
    has_sum: bool = False

    def _cdf(self) -> list[tuple[float, float]] | None:
        pts = sorted(self.buckets.items())
        if not pts or pts[-1][0] != math.inf or pts[-1][1] <= 0:
            return None
        return pts

    def quantile(self, q: float) -> float | None:
        pts = self._cdf()
        if pts is None:
            return None
        rank, lo_le, lo_n = q * pts[-1][1], 0.0, 0.0
        for le, n in pts:
            if n >= rank:
                if le == math.inf:  # past the last finite bound: report that bound
                    return lo_le
                return lo_le + (le - lo_le) * ((rank - lo_n) / (n - lo_n) if n > lo_n else 0.0)
            lo_le, lo_n = le, n
        return lo_le

    def frac_above(self, x: float) -> float | None:
        pts = self._cdf()
        if pts is None:
            return None
        total, lo_le, lo_n = pts[-1][1], 0.0, 0.0
        for le, n in pts:
            if x < le:
                at = lo_n if le == math.inf else lo_n + (n - lo_n) * (x - lo_le) / (le - lo_le)
                return min(max(1.0 - at / total, 0.0), 1.0)
            lo_le, lo_n = le, n
        return 0.0


def _epoch(ts: Any) -> float | None:
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts)
        except ValueError:
            return None
    if isinstance(ts, datetime):
        if ts.tzinfo is None:  # a naive time is read as UTC, not the host's local zone
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.timestamp()
    if isinstance(ts, bool) or not isinstance(ts, int | float) or not math.isfinite(ts):
        return None
    return float(ts)


def _le(raw: Any) -> float | None:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _pct(values: list[float], q: float) -> float:
    s = sorted(values)
    i = q * (len(s) - 1)
    lo = math.floor(i)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (i - lo)


def snapshot(
    metrics: Iterable[Mapping[str, Any]],
    windows: Iterable[Mapping[str, Any]],
    *,
    ttft_slo_s: float | None = None,
    tpot_slo_s: float | None = None,
    offered_rate: float | None = None,
) -> Snapshot:
    """The snapshot over ``windows`` (rows of the ``windows`` table) from their ``metrics`` rows.

    All windows must be from one host and one engine. Metrics rows outside them are ignored.
    """
    wins = list(windows)
    if not wins:
        raise ValueError("no windows")
    hosts = {w.get("host_name") for w in wins}
    engines = {w.get("engine_name") for w in wins}
    if len(hosts) != 1 or len(engines) != 1:
        raise ValueError(f"windows from {len(hosts)} hosts and {len(engines)} engines; "
                         "a snapshot is one engine")
    engine = engines.pop()
    if engine not in ("vllm", "sglang"):
        raise ValueError(f"unknown engine {engine!r}")
    keep = {str(w["window_id"]) for w in wins}
    length: dict[str, float] = {}
    for w in wins:
        start, end = _epoch(w.get("window_start")), _epoch(w.get("window_end"))
        if start is None or end is None:
            raise ValueError(f"window {w.get('window_id')}: unreadable start or end")
        length[str(w["window_id"])] = end - start

    of = {KEYS[r][engine]: r for r in KEYS if KEYS[r][engine]}
    ticks: dict[str, dict[float, float]] = defaultdict(lambda: defaultdict(float))
    counters: dict[str, float] = defaultdict(float)
    hists: dict[str, _Hist] = defaultdict(_Hist)
    hit_rates: list[float] = []
    seen: set[str] = set()
    #: Windows with a closing batch (counter or histogram deltas). An open window, or one
    #: closed without deltas (rejected batch, failed final scrape), has gauges only.
    closed: set[str] = set()
    problems: list[str] = []
    for i, r in enumerate(metrics):
        reading = of.get(r.get("key"))
        if reading is None or str(r.get("window_id")) not in keep:
            continue
        ts, v = _epoch(r.get("sample_ts")), r.get("value")
        if ts is None or isinstance(v, bool) or not isinstance(v, int | float) \
                or not math.isfinite(v) or v < 0:
            problems.append(f"row {i} {r.get('key')}: unusable sample_ts or value")
            continue
        seen.add(reading)
        attrs = r.get("attributes") or {}
        if isinstance(attrs, str):  # jsonb read back as text
            attrs = json.loads(attrs)
        if reading not in _GAUGES and reading != "prefix_hit_rate":
            closed.add(str(r["window_id"]))
        if reading in _GAUGES:
            ticks[reading][ts] += float(v)  # one series per DP rank: sum them per tick
        elif reading == "prefix_hit_rate":
            hit_rates.append(float(v))
        elif reading in ("ttft", "tpot", "itl", "prompt_tokens", "output_tokens"):
            h = hists[reading]
            if "le" in attrs:
                le = _le(attrs["le"])
                if le is None:
                    problems.append(f"row {i} {r.get('key')}: bad bucket bound {attrs['le']!r}")
                    continue
                h.buckets[le] += float(v)
            else:
                h.total += float(v)
                h.count += float(r.get("sample_count") or 0)
                h.has_sum = True
        elif reading == "finished" and attrs.get("finished_reason") in ("abort", "error"):
            continue  # an aborted or failed request wasn't served
        else:
            counters[reading] += float(v)

    # Rates use only windows whose deltas arrived; the others would dilute them.
    seconds = sum(length[w] for w in closed)
    for w in sorted(keep - closed):
        problems.append(f"window {w}: no counter or histogram rows (open, or closed without "
                        "a closing batch); left out of the rates")

    out: dict[str, float] = {}
    missing: dict[str, str] = {}

    def why(reading: str) -> str:
        key = KEYS[reading][engine]
        if key is None:
            return f"no {engine} key for {reading} in the alias table yet (ENG-233)"
        return f"no {key} rows in these windows"

    def empty(reading: str) -> str:
        """Why a histogram gave nothing: no rows at all, or rows with no observations."""
        return why(reading) if reading not in hists else f"no {reading} observations in these windows"

    def put(name: str, value: float | None, reason: str) -> None:
        if value is None:
            missing[name] = reason
        else:
            out[name] = value

    for reading, prefix in (("running", "running"), ("waiting", "waiting")):
        series = [v for _, v in sorted(ticks[reading].items())]
        if series:
            out[f"{prefix}_p50"], out[f"{prefix}_p90"] = _pct(series, 0.5), _pct(series, 0.9)
        else:
            missing[f"{prefix}_p50"] = missing[f"{prefix}_p90"] = why(reading)
        if reading == "waiting":
            if len(series) >= 2:
                half = len(series) // 2
                out["waiting_growth"] = (sum(series[half:]) / (len(series) - half)
                                         - sum(series[:half]) / half)
            else:
                missing["waiting_growth"] = why(reading) if not series else "fewer than 2 ticks"
    kv = list(ticks["kv_usage"].values())
    put("kv_p90", _pct(kv, 0.9) if kv else None, why("kv_usage"))

    for reading, name in (("preemptions", "preempt_per_s"), ("finished", "served_rate")):
        if reading in seen and seconds > 0:
            out[name] = counters[reading] / seconds
        else:
            missing[name] = why(reading) if reading not in seen else "windows have no length"
    if "served_rate" in out and offered_rate:
        out["served_frac"] = out["served_rate"] / offered_rate
    elif "served_rate" in out:
        missing["served_frac"] = "no offered rate given"
    else:
        missing["served_frac"] = missing["served_rate"]
    if offered_rate:
        out["offered_rate"] = offered_rate
    else:
        missing["offered_rate"] = "no offered rate given (the store can't see the load generator)"

    ttft = hists.get("ttft")
    for name, q in (("ttft_p50", 0.5), ("ttft_p99", 0.99)):
        v = ttft.quantile(q) if ttft else None
        if v is None:
            missing[name] = empty("ttft")
        else:
            out[name] = v
    tpot = hists.get("tpot")
    if tpot and tpot.has_sum and tpot.count > 0:
        out["tpot_mean"] = tpot.total / tpot.count
    else:
        missing["tpot_mean"] = why("tpot")
    for name in ("tpot_p50", "tpot_p99"):
        missing[name] = "the store keeps TPOT as sum and count only, no buckets"
    for name, reading, target in (("miss_ttft", "ttft", ttft_slo_s),
                                  ("miss_tpot", "itl", tpot_slo_s)):
        h = hists.get(reading)
        v = h.frac_above(target) if h and target else None
        if v is not None:
            out[name] = v
        else:
            missing[name] = "no SLO target given" if not target else empty(reading)
    missing["stall_rate"] = "needs per-request ITL gaps; the store keeps ITL as a histogram"

    for reading, prefix in (("prompt_tokens", "in"), ("output_tokens", "out")):
        h = hists.get(reading)
        for q in (0.5, 0.9):
            name = f"{prefix}_p{int(q * 100)}"
            v = h.quantile(q) if h else None
            if v is None:
                missing[name] = empty(reading)
            else:
                out[name] = v
    pin, pout = hists.get("prompt_tokens"), hists.get("output_tokens")
    if pin and pout and pin.has_sum and pout.has_sum and pout.total > 0:
        out["in_out_ratio"] = pin.total / pout.total
    else:
        missing["in_out_ratio"] = "needs the sums of both token-length histograms"
    if engine == "sglang":
        put("prefix_hit", sum(hit_rates) / len(hit_rates) if hit_rates else None,
            why("prefix_hit_rate"))
    elif "prefix_hits" not in seen:
        missing["prefix_hit"] = why("prefix_hits")
    elif counters.get("prefix_queries", 0) > 0:
        out["prefix_hit"] = counters.get("prefix_hits", 0.0) / counters["prefix_queries"]
    else:
        missing["prefix_hit"] = (why("prefix_queries") if "prefix_queries" not in seen
                                 else "no prefix-cache queries in these windows")

    return Snapshot(engine, seconds, out, missing, problems)

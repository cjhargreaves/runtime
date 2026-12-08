"""Telemetry snapshot: one set of numbers per window, from the collector's store (ENG-248).

The ranking's signatures (ENG-226) read this snapshot. It is built from the rows the
collector writes (``metrics`` and ``windows`` tables, ENG-83), with engine-neutral field
names, so the signatures don't change between vLLM and SGLang.

Fields:

* **load:** ``offered_rate`` (from the caller: the store can't see the load generator),
  ``served_rate``, ``served_frac``, ``running_p50/p90``, ``waiting_p50/p90``,
  ``waiting_growth`` (mean waiting in the second half of the ticks minus the first), and
  ``busy_frac`` (share of ticks with a request running, to read the GPU means over busy
  time).
* **KV:** ``kv_p90`` and ``preempt_per_s``.
* **latency:** ``ttft_p50/p99`` and ``miss_ttft`` from the TTFT buckets; ``tpot_mean`` and
  ``tpot_p50/p99`` from TPOT's sum, count and buckets; ``miss_tpot`` from the ITL buckets.
* **traffic shape:** ``in_p50/p90``, ``out_p50/p90``, ``in_out_ratio``, ``prefix_hit``.
* **GPU (DCGM, when the collector runs with ``--gpu-source dcgm``):** ``gpus`` (devices the
  fields are over), ``gpu_sm_active_mean``, ``gpu_sm_active_spread`` (max - min over GPUs of each
  GPU's window mean: uneven GPUs, e.g. MoE experts), ``gpu_gr_active_mean`` (low while
  requests run: the GPU waits on the host), ``gpu_dram_active_mean``,
  ``gpu_tensor_active_mean`` (fractions, 0-1) and ``gpu_nvlink_tx_gbs_mean`` (GB/s per
  GPU). Means are over every tick in the windows, idle ones too. The keys are the same on
  both engines. The collector reads every GPU on the host, so the caller passes
  ``gpu_count``, the GPUs the model runs on: if DCGM saw more, the fields are over the
  busiest ``gpu_count`` and the rest are named in ``problems``. With no ``gpu_count`` and
  more than one GPU, fewer GPUs than ``gpu_count``, or a GPU with no activity reading to
  rank it by, the GPU fields are missing.

Keys are the ones the collector stores for both engines (``collector/data/signal_names.json``,
ENG-239). Engine gauges are summed across DP ranks per tick (vLLM labels each rank's series),
so ``running``, ``waiting`` and ``kv_p90`` are totals; the signatures divide by the DP size.

SGLang has no retraction counter. Its retractions come from its request log, as a histogram
of retractions per finished request, so ``preempt_per_s`` is that histogram's sum over the
window: retractions of the requests that finished in it.

**What the store can't show.** ``miss_tpot`` is the share of decode steps (ITL) over the TPOT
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

__all__ = ["GPU_KEYS", "KEYS", "Snapshot", "snapshot"]

#: Engine-neutral reading -> the key the collector stores it under, the same on both engines.
_SHARED = {
    "running": "gen_ai.server.requests.running",
    "waiting": "gen_ai.server.requests.waiting",
    "kv_usage": "gen_ai.server.kv_cache.usage",
    "finished": "gen_ai.server.request.count",
    "ttft": "gen_ai.server.time_to_first_token",
    "tpot": "gen_ai.server.time_per_output_token",
    "itl": "gen_ai.server.inter_token_latency",
    "prompt_tokens": "gen_ai.server.request.prompt_tokens",
    "output_tokens": "gen_ai.server.request.generation_tokens",
}
#: Reading -> its key per engine. ``None``: the collector stores no key for it on that engine.
KEYS: dict[str, dict[str, str | None]] = {
    **{r: {"vllm": k, "sglang": k} for r, k in _SHARED.items()},
    "preemptions": {"vllm": "gen_ai.server.preemptions",
                    "sglang": "gen_ai.server.request.preemptions"},
    "prefix_queries": {"vllm": "gen_ai.server.prefix_cache.queries", "sglang": None},
    "prefix_hits": {"vllm": "gen_ai.server.prefix_cache.hits", "sglang": None},
    "prefix_hit_rate": {"vllm": None, "sglang": "gen_ai.server.prefix_cache.hit_rate"},
}
#: DCGM fields the collector writes per GPU (``device_id`` on each row), engine-neutral.
#: NVLink rows carry both directions under one key; ``nvlink_tx`` reads the transmit ones.
GPU_KEYS: dict[str, str] = {
    "sm_active": "hw.gpu.sm.active",
    "gr_active": "hw.gpu.graphics_engine.active",
    "dram_active": "hw.gpu.dram.active",
    "tensor_active": "hw.gpu.tensor_pipe.active",
    "nvlink_tx": "hw.gpu.nvlink.throughput",
}
_GPU_OF = {v: k for k, v in GPU_KEYS.items()}
#: GPU readings that are 0-1 activity fractions, to rank devices by how busy they are.
_ACTIVITY = ("sm_active", "gr_active", "dram_active", "tensor_active")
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


def _device_order(dev: str) -> tuple[int, str]:
    """Sort key for device ids: numeric order for integer ids ("2" before "10")."""
    return len(dev), dev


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
    gpu_count: int | None = None,
) -> Snapshot:
    """The snapshot over ``windows`` (rows of the ``windows`` table) from their ``metrics`` rows.

    All windows must be from one host and one engine. Metrics rows outside them are ignored.
    """
    wins = list(windows)
    if not wins:
        raise ValueError("no windows")
    if gpu_count is not None and gpu_count < 1:
        raise ValueError(f"gpu_count must be at least 1, not {gpu_count}")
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
    #: GPU reading -> device -> values over the windows' ticks.
    gpu: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(metrics):
        attrs = r.get("attributes") or {}
        if isinstance(attrs, str):  # jsonb read back as text
            attrs = json.loads(attrs)
        if r.get("key") in _GPU_OF and str(r.get("window_id")) in keep:
            if attrs.get("network.io.direction", "transmit") != "transmit":
                continue
            v, dev = r.get("value"), r.get("device_id")
            if dev is None or isinstance(v, bool) or not isinstance(v, int | float) \
                    or not math.isfinite(v) or v < 0:
                problems.append(f"row {i} {r.get('key')}: no device_id, or an unusable value")
            else:
                gpu[_GPU_OF[r["key"]]][str(dev)].append(float(v))
            continue
        reading = of.get(r.get("key"))
        if reading is None or str(r.get("window_id")) not in keep:
            continue
        ts, v = _epoch(r.get("sample_ts")), r.get("value")
        if ts is None or isinstance(v, bool) or not isinstance(v, int | float) \
                or not math.isfinite(v) or v < 0:
            problems.append(f"row {i} {r.get('key')}: unusable sample_ts or value")
            continue
        seen.add(reading)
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
        elif reading == "finished" \
                and attrs.get("gen_ai.response.finish_reasons") in ("abort", "error"):
            continue  # an aborted or failed request wasn't served
        elif "le" in attrs:
            continue  # SGLang's retractions per request: the sum row is the count, not the buckets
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
            return f"the collector stores no {engine} key for {reading}"
        if engine == "sglang" and reading == "preemptions":
            return (f"no {key} rows in these windows (SGLang's come from its request log: "
                    "collector --engine-log, SGLang --log-requests)")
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
        if reading == "running":
            put("busy_frac", sum(v > 0 for v in series) / len(series) if series else None,
                why(reading))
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

    for reading in ("ttft", "tpot"):
        h = hists.get(reading)
        for q in (0.5, 0.99):
            name = f"{reading}_p{int(q * 100)}"
            v = h.quantile(q) if h else None
            if v is None:
                missing[name] = empty(reading)
            else:
                out[name] = v
    tpot = hists.get("tpot")
    if tpot and tpot.has_sum and tpot.count > 0:
        out["tpot_mean"] = tpot.total / tpot.count
    else:
        missing["tpot_mean"] = why("tpot")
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
    no_gpu = "no {} rows in these windows (is the collector running with --gpu-source dcgm?)"
    #: GPU reading -> device -> its mean over the windows' ticks.
    means = {name: {dev: sum(vs) / len(vs) for dev, vs in per_dev.items() if vs}
             for name, per_dev in gpu.items()}
    # A device counts if any of its GPU rows was usable, not only its SM-active ones.
    devices = {dev for per_dev in means.values() for dev in per_dev}
    unusable = None
    if gpu_count is None and len(devices) > 1:
        unusable = (f"DCGM saw {len(devices)} GPUs and no gpu_count was given: can't tell "
                    "which ones the model runs on")
    elif gpu_count is not None and 0 < len(devices) < gpu_count:
        unusable = f"DCGM saw {len(devices)} GPUs, fewer than gpu_count {gpu_count}"
    elif gpu_count is not None and len(devices) > gpu_count:
        # The collector reads every GPU on the host; keep the busiest, as gap.py does.
        unranked = [d for d in sorted(devices, key=_device_order)
                    if not any(d in means.get(n, {}) for n in _ACTIVITY)]
        if unranked:
            unusable = (f"DCGM saw {len(devices)} GPUs, more than gpu_count {gpu_count}, and "
                        f"{', '.join(unranked)} have no activity readings to rank them by")
        else:
            ranked = sorted(sorted(devices, key=_device_order),
                            key=lambda d: -max(means.get(n, {}).get(d, 0.0) for n in _ACTIVITY))
            kept, dropped = (sorted(ds, key=_device_order)
                             for ds in (ranked[:gpu_count], ranked[gpu_count:]))
            devices = set(kept)
            problems.append(f"DCGM saw {len(ranked)} GPUs; GPU fields are over the {gpu_count} "
                            f"busiest ({', '.join(kept)}), not {', '.join(dropped)}")
    for name, key in GPU_KEYS.items():
        per_gpu = [] if unusable else [m for d, m in means.get(name, {}).items() if d in devices]
        reason = unusable or no_gpu.format(key)
        field_ = "gpu_nvlink_tx_gbs_mean" if name == "nvlink_tx" else f"gpu_{name}_mean"
        scale = 1e-9 if name == "nvlink_tx" else 1.0
        put(field_, sum(per_gpu) / len(per_gpu) * scale if per_gpu else None, reason)
        if name == "sm_active":
            put("gpu_sm_active_spread", max(per_gpu) - min(per_gpu) if per_gpu else None, reason)
    put("gpus", float(len(devices)) if devices and not unusable else None,
        unusable or no_gpu.format(", ".join(GPU_KEYS.values())))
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

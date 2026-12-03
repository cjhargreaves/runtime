"""Collective time per call, on the rank that finished fastest (ENG-250).

Every rank runs the same collectives in the same order, so the k-th call of a
backend on each rank is the same collective. The rank that arrives last waits
least, so its kernel time is the closest a passive trace gets to the cost of the
collective itself. The other ranks add the time they waited for it.

Standard library only, so it runs on the GPU nodes as is.

    # ENG-108 probe capture (Job 574): per-rank trace-rank-N.json.gz
    python experiments/eng250/measure_fastest_rank.py eng108 /path/to/eng108-probe

    # gitm tracer shards (Job 678): one trace.jsonl.<pid> per rank
    python experiments/eng250/measure_fastest_rank.py shards /var/lib/gitm/results/678/trace.jsonl.31670*

Prints one row per (backend, launch mode[, phase]) with the fastest, median and
slowest rank's per-call time. A call whose ranks end more than
``--max-spread-us`` apart is misaligned and dropped, and the count is reported.
Ranks that recorded different numbers of calls are warned about; the calls are
still aligned by index, and the spread check drops any that slip.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def backend(name: str) -> str | None:
    """Collective backend from the kernel symbol, else ``None``."""
    n = name.lower()
    if "trtllm_mnnvl_allreduce" in n:
        return "flashinfer_mnnvl_allreduce"
    if "multimem_all_reduce" in n:
        return "symm_mem_multimem_allreduce"
    if "custom_all_reduce" in n or "custom_allreduce" in n:
        return "vllm_custom_allreduce"
    if "nccldevkernel_allgather" in n:
        return "nccl_allgather"
    if "nccldevkernel_allreduce" in n:
        return "nccl_allreduce"
    if "nccl" in n:
        return "nccl_other"
    return None


def _jsonl(path: Path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_eng108(root: Path) -> list[list[tuple[str, int, int]]]:
    """Per rank: ``(label, start_ns, end_ns)`` for each collective kernel.

    The label is ``backend/mode/phase``. Kernels are tied to an engine step by
    their launch's correlation id, as in ``experiments/eng108``.
    """
    ranks = []
    for rank in range(8):
        windows, phase = [], {}
        for kind in ("forward", "sample_tokens"):
            for op in _jsonl(root / f"rank-{rank}-{kind}.jsonl"):
                windows.append((op["cupti_start_ns"], op["cupti_end_ns"], op["step_index"]))
                if kind == "forward":
                    phase[op["step_index"]] = op["work"]["phase"]
        windows.sort()
        with gzip.open(root / f"trace-rank-{rank}.json.gz", "rt") as f:
            trace = json.load(f)
        step_of = {}
        for e in trace:
            if e["kind"] != "runtime":
                continue
            for a, b, step in windows:
                if a <= e["start_ns"] < e["end_ns"] <= b:
                    step_of[e["correlation_id"]] = step
                    break
        calls = []
        for e in trace:
            if e["kind"] != "kernel":
                continue
            be = backend(e["name"])
            step = step_of.get(e["correlation_id"])
            if be is None or step is None:
                continue
            mode = "graph" if e.get("graph_id") else "eager"
            calls.append((f"{be}/{mode}/{phase[step]}", e["start_ns"], e["end_ns"]))
        ranks.append(sorted(calls, key=lambda c: c[1]))
    return ranks


def load_shards(paths: list[Path]) -> list[list[tuple[str, int, int]]]:
    """Per rank (one shard per worker process): ``(label, start_ns, end_ns)``.

    Shards with no collective kernels (the API server, the engine core) are
    dropped. The label is ``backend/mode``.
    """
    ranks = []
    for path in paths:
        calls = []
        with path.open() as f:
            for line in f:
                if '"kind":"kernel"' not in line:
                    continue
                if not any(k in line for k in ("allreduce", "all_reduce", "nccl", "AllGather")):
                    continue
                e = json.loads(line)
                be = backend(e["name"])
                if be is None:
                    continue
                mode = "graph" if e.get("graph_id") else "eager"
                calls.append((f"{be}/{mode}", e["start_ns"], e["end_ns"]))
        if calls:
            ranks.append(sorted(calls, key=lambda c: c[1]))
    return ranks


def _q(xs: list[float], f: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, round(f * (len(s) - 1))))]


def summarise(ranks: list[list[tuple[str, int, int]]], max_spread_us: float) -> list[dict]:
    """Align the k-th call of each label across ranks and summarise per label."""
    per_rank = [defaultdict(list) for _ in ranks]
    for i, calls in enumerate(ranks):
        for label, a, b in calls:
            per_rank[i][label].append((a, b))
    labels = sorted(set().union(*per_rank))
    rows = []
    for label in labels:
        seqs = [r[label] for r in per_rank]
        counts = [len(s) for s in seqs]
        if len(set(counts)) != 1:
            print(f"warning {label}: ranks recorded different call counts {counts}",
                  file=sys.stderr)
        fastest, median, slowest, spread, dropped = [], [], [], [], 0
        for k in range(min(counts)):
            calls = [s[k] for s in seqs]
            ends = max(b for _, b in calls) - min(b for _, b in calls)
            if ends / 1e3 > max_spread_us:
                dropped += 1
                continue
            d = [(b - a) / 1e3 for a, b in calls]
            fastest.append(min(d))
            median.append(statistics.median(d))
            slowest.append(max(d))
            spread.append(ends / 1e3)
        if not fastest:
            continue
        rows.append({
            "label": label,
            "calls_aligned": len(fastest),
            "calls_dropped": dropped,
            "calls_per_rank": counts,
            "fastest_us": {"p10": _q(fastest, .1), "median": _q(fastest, .5),
                           "p90": _q(fastest, .9)},
            "median_rank_us": {"median": _q(median, .5), "mean": statistics.fmean(median)},
            "slowest_us": {"median": _q(slowest, .5)},
            "end_spread_us": {"median": _q(spread, .5), "p90": _q(spread, .9)},
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("format", choices=("eng108", "shards"))
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--max-spread-us", type=float, default=5.0,
                    help="drop calls whose ranks end further apart than this (default 5)")
    ap.add_argument("--json", action="store_true", help="print rows as JSON")
    args = ap.parse_args(argv)
    ranks = load_eng108(args.paths[0]) if args.format == "eng108" else load_shards(args.paths)
    if len(ranks) < 2:
        print(f"need at least two ranks with collectives, found {len(ranks)}", file=sys.stderr)
        return 2
    rows = summarise(ranks, args.max_spread_us)
    if args.json:
        print(json.dumps(rows, indent=1))
        return 0
    print(f"{len(ranks)} ranks")
    print(f"{'backend/mode[/phase]':48s} {'calls':>8s} {'dropped':>8s} "
          f"{'fastest p10/med/p90 us':>24s} {'median rank':>12s} {'slowest':>8s} "
          f"{'end spread':>11s}")
    for r in rows:
        f = r["fastest_us"]
        print(f"{r['label']:48s} {r['calls_aligned']:8d} {r['calls_dropped']:8d} "
              f"{f['p10']:7.2f} {f['median']:7.2f} {f['p90']:7.2f}  "
              f"{r['median_rank_us']['median']:11.2f} {r['slowest_us']['median']:8.2f} "
              f"{r['end_spread_us']['median']:10.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

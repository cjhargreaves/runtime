"""Join kernel launch correlations to worker operations; never infer unknown work."""

import gzip
import json
import statistics
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from collective_family import family

JOB574_DECODE_COLLECTIVES = {"flashinfer": 123, "nccl": 1}


def union_ns(spans):
    total = 0
    end = -1
    for a, b in sorted(spans):
        if b <= a:
            raise ValueError("invalid GPU interval")
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def join_rank(records, operations, summary):
    issues = []
    if summary.get("dropped_records") != 0:
        issues.append("lost or unknown records")
    if any(o.get("error") for o in operations):
        issues.append("failed worker operation")
    launches = defaultdict(list)
    for r in records:
        if r["kind"] == "runtime" and r.get("correlation_id"):
            launches[r["correlation_id"]].append(r)
    kernels = [r for r in records if r["kind"] == "kernel"]
    # Native Linux TIDs and CUPTI API thread IDs are distinct namespaces.
    # This controlled synchronous worker has one host-operation thread and one
    # captured API thread. Require exclusive, nonoverlapping process-scoped
    # operation ranges; never apply this policy to concurrent host operations.
    api_threads = {r["thread_id"] for r in records if r["kind"] == "runtime"}
    operation_threads = {o["thread_id"] for o in operations}
    ordered = sorted(operations, key=lambda o: o["cupti_start_ns"])
    scope_ok = (
        len(api_threads) == 1
        and operation_threads == {summary["pid"]}
        and all(a["cupti_end_ns"] <= b["cupti_start_ns"] for a, b in pairwise(ordered))
    )
    if not scope_ok:
        issues.append("exclusive single-operation process scope not established")
    expected_device = summary["identity"].get("device")
    if expected_device and ":" in expected_device:
        if any(k.get("device_id") != int(expected_device.rsplit(":", 1)[1]) for k in kernels):
            issues.append("kernel device differs from worker CUDA ordinal")
    matched = defaultdict(list)
    unmatched = ambiguous = 0
    for k in kernels:
        candidates = set()
        for api in launches.get(k.get("correlation_id"), []):
            for o in operations:
                if (
                    scope_ok
                    and o["cupti_start_ns"] <= api["start_ns"] < api["end_ns"] <= o["cupti_end_ns"]
                ):
                    candidates.add((o["step_index"], o["operation"]))
        if len(candidates) != 1:
            unmatched += not candidates
            ambiguous += len(candidates) > 1
            continue
        if not summary["start_ns"] <= k["start_ns"] < k["end_ns"] <= summary["end_ns"]:
            issues.append("kernel outside captured clock window")
            continue
        matched[next(iter(candidates))].append(k)
    if not kernels:
        issues.append("empty kernel trace")
    if unmatched or ambiguous:
        issues.append("incomplete or ambiguous launch attribution")
    steps = []
    for step in sorted({o["step_index"] for o in operations}):
        ops = [o for o in operations if o["step_index"] == step]
        signature = {json.dumps(o["work"], sort_keys=True) for o in ops}
        if len(signature) != 1:
            issues.append("operation work mismatch")
        ks = [k for (sid, _), items in matched.items() if sid == step for k in items]
        if not ks:
            issues.append("step without attributed kernels")
            continue
        spans = [(k["start_ns"], k["end_ns"]) for k in ks]
        active_ns = union_ns(spans)
        collective = []
        non_collective = []
        collective_counts = Counter()
        for kernel, span in zip(ks, spans, strict=True):
            backend = family(kernel["name"])
            if backend is None:
                non_collective.append(span)
            else:
                collective.append(span)
                collective_counts[backend] += 1
        if ops[0]["work"]["phase"] == "decode" and collective_counts != JOB574_DECODE_COLLECTIVES:
            issues.append(f"unexpected Job 574 decode collective inventory at step {step}")
        collective_ns = union_ns(collective)
        non_collective_ns = union_ns(non_collective)
        steps.append(
            {
                "step_index": step,
                "work": ops[0]["work"],
                "kernel_count": len(ks),
                "graph_kernel_count": sum(bool(k.get("graph_id")) for k in ks),
                "kernel_active_union_s": active_ns / 1e9,
                "collective_kernel_union_ns": collective_ns,
                "non_collective_kernel_union_ns": non_collective_ns,
                "non_collective_exclusive_ns": active_ns - collective_ns,
                "gpu_span_start_ns": min(a for a, b in spans),
                "gpu_span_end_ns": max(b for a, b in spans),
                "gpu_execution_span_s": (max(b for a, b in spans) - min(a for a, b in spans)) / 1e9,
            }
        )
    allspans = [(k["start_ns"], k["end_ns"]) for k in kernels]
    return {
        "rank": summary["rank"],
        "pid": summary["pid"],
        "thread_join_policy": "exclusive synchronous process ranges; no equality assumed between CUPTI and native thread IDs",
        "api_thread_ids": sorted(api_threads),
        "native_operation_thread_ids": sorted(operation_threads),
        "identity": summary["identity"],
        "issues": sorted(set(issues)),
        "kernels": len(kernels),
        "unattributed_kernels": unmatched,
        "ambiguous_kernels": ambiguous,
        "graph_kernels": sum(bool(k.get("graph_id")) for k in kernels),
        "whole_capture_kernel_union_s": union_ns(allspans) / 1e9,
        "sum_step_kernel_union_s": sum(s["kernel_active_union_s"] for s in steps),
        "steps": steps,
    }


def analyze(root):
    root = Path(root)
    ranks = []
    for rank in range(8):
        summary = json.loads((root / f"trace-rank-{rank}-summary.json").read_text())
        with gzip.open(root / f"trace-rank-{rank}.json.gz", "rt") as f:
            records = json.load(f)
        operations = []
        for name in ["forward", "sample_tokens"]:
            operations.extend(
                json.loads(line)
                for line in (root / f"rank-{rank}-{name}.jsonl").read_text().splitlines()
            )
        ranks.append(join_rank(records, operations, summary))
    issues = [f"rank {r['rank']}: {i}" for r in ranks for i in r["issues"]]
    if sorted(r["rank"] for r in ranks) != list(range(8)):
        issues.append("rank coverage")
    identities = {r["identity"].get("gpu_uuid") for r in ranks}
    if len(identities) != 8 or None in identities:
        issues.append("worker UUID coverage")
    ids = [{s["step_index"] for s in r["steps"]} for r in ranks]
    if any(s != ids[0] for s in ids[1:]):
        issues.append("rank step coverage mismatch")
    if any(not r["graph_kernels"] for r in ranks):
        issues.append("graph visibility missing")
    combined = []
    for sid in sorted(set.intersection(*ids)):
        ss = [next(s for s in r["steps"] if s["step_index"] == sid) for r in ranks]
        if len({json.dumps(s["work"], sort_keys=True) for s in ss}) != 1:
            issues.append("rank work mismatch")
        combined.append(
            {
                "step_index": sid,
                "phase": ss[0]["work"]["phase"],
                "scheduled_tokens": ss[0]["work"]["scheduled_tokens"],
                "max_rank_active_union_s": max(s["kernel_active_union_s"] for s in ss),
                "max_rank_execution_span_s": max(s["gpu_execution_span_s"] for s in ss),
                "cross_rank_enclosure_s": (
                    max(s["gpu_span_end_ns"] for s in ss) - min(s["gpu_span_start_ns"] for s in ss)
                )
                / 1e9,
            }
        )
    return {
        "trace_work_join_passed": not issues,
        "issues": sorted(set(issues)),
        "ranks": ranks,
        "combined_steps": combined,
        "planner_validated": False,
        "host_thread_identity_proven": False,
        "qualification": "controlled synchronous worker with exclusive nonoverlapping host operation ranges and exactly one captured API thread per process; not a general concurrent-thread join",
        "timing_definition": "kernel interval unions, per-rank execution spans and cross-rank kernel enclosures; distinct metrics, no automatic distributed busy-time equivalence",
    }


def compare_decode_timing(joined):
    if not joined["trace_work_join_passed"]:
        raise ValueError("qualified trace attribution required")
    by_step = defaultdict(dict)
    fields = (
        "collective_kernel_union_ns",
        "non_collective_kernel_union_ns",
        "non_collective_exclusive_ns",
    )
    for rank_row in joined["ranks"]:
        rank = rank_row["rank"]
        for step in rank_row["steps"]:
            if step["work"]["phase"] != "decode":
                continue
            ranks = by_step[step["step_index"]]
            if rank in ranks:
                raise ValueError("duplicate rank timing for decode step")
            ranks[rank] = {field: step[field] for field in fields}
    if len(by_step) != 62 or any(set(ranks) != set(range(8)) for ranks in by_step.values()):
        raise ValueError("expected 62 decode steps with all eight ranks")
    steps = []
    for step_id, ranks in sorted(by_step.items()):
        bounds = {}
        for field in fields:
            times = [row[field] for row in ranks.values()]
            bounds[field] = {"min": min(times), "max": max(times)}
        steps.append({"step_index": step_id, "ranks": ranks, "rank_bounds": bounds})
    return {
        "step_count": len(steps),
        "mean_step_rank_bounds_ns": {
            field: {
                bound: statistics.mean(row["rank_bounds"][field][bound] for row in steps)
                for bound in ("min", "max")
            }
            for field in fields
        },
        "steps_where_max_collective_exceeds_min_non_collective": sum(
            row["rank_bounds"]["collective_kernel_union_ns"]["max"]
            > row["rank_bounds"]["non_collective_kernel_union_ns"]["min"]
            for row in steps
        ),
        "per_step": steps,
    }


if __name__ == "__main__":
    import sys

    result = analyze(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "passed": result["trace_work_join_passed"],
                "issues": result["issues"],
                "steps": len(result["combined_steps"]),
            }
        )
    )

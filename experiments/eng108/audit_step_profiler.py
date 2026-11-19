"""Verify synchronous engine-step duration and direct NCCL profiler attribution."""

import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from audit_phase import read_jsonl


def key(work):
    (request,) = work["requests"]
    return (
        request["prompt_token_ids_sha256"],
        work["phase"],
        request["prior_computed_tokens"],
        work["scheduled_tokens"],
    )


def clipped_step_union(raw, rank, step_index, start_ns, end_ns):
    operations = [
        row
        for kind in ("forward", "sample_tokens")
        for row in read_jsonl(raw / f"rank-{rank}-{kind}.jsonl")
        if row["step_index"] == step_index
    ]
    with gzip.open(raw / f"trace-rank-{rank}.json.gz", "rt") as stream:
        trace = json.load(stream)
    correlations = {
        row["correlation_id"]
        for row in trace
        if row["kind"] == "runtime"
        and any(
            op["cupti_start_ns"] <= row["start_ns"] < row["end_ns"] <= op["cupti_end_ns"]
            for op in operations
        )
    }
    spans = sorted(
        (max(row["start_ns"], start_ns), min(row["end_ns"], end_ns))
        for row in trace
        if row["kind"] == "kernel"
        and row["correlation_id"] in correlations
        and row["start_ns"] < end_ns
        and row["end_ns"] > start_ns
    )
    total = 0
    right = start_ns
    for left, stop in spans:
        if stop > right:
            total += stop - max(left, right)
            right = stop
    return total / 1e9


def audit_steps(raw, joined):
    rows = read_jsonl(raw / "engine-step.jsonl")
    by_work = {key(row["work"]): row for row in rows}
    if len(rows) != 64 or len(by_work) != 64:
        raise ValueError("expected 64 distinct engine steps")
    if any(a["end_ns"] > b["start_ns"] for a, b in pairwise(rows)):
        raise ValueError("overlapping synchronous engine steps")
    if not joined["trace_work_join_passed"]:
        raise ValueError("GPU trace-to-scheduler join failed")
    results = []
    for rank in joined["ranks"]:
        phase_rows = defaultdict(list)
        if len(rank["steps"]) != 64:
            raise ValueError("GPU trace does not cover every engine step")
        for step in rank["steps"]:
            observed = by_work[key(step["work"])]
            a, b = observed["start_ns"], observed["end_ns"]
            if not a <= step["gpu_span_start_ns"] < b:
                raise ValueError("worker GPU span begins outside its engine step")
            wall_s = (b - a) / 1e9
            active_s = step["kernel_active_union_s"]
            clipped = step["gpu_span_end_ns"] > b
            if clipped:
                active_s = clipped_step_union(raw, rank["rank"], step["step_index"], a, b)
            if wall_s < active_s:
                raise ValueError("negative engine-step residual")
            phase_rows[step["work"]["phase"]].append(
                {
                    "traced_step_index": step["step_index"],
                    "scheduled_tokens": step["work"]["scheduled_tokens"],
                    "engine_step_s": wall_s,
                    "kernel_tail_clipped": clipped,
                    "gpu_tail_after_engine_return_ns": max(0, step["gpu_span_end_ns"] - b),
                    "gpu_kernel_union_s": active_s,
                    "engine_step_minus_gpu_kernel_union_s": wall_s - active_s,
                }
            )
        results.append(
            {
                "rank": rank["rank"],
                "phases": {
                    phase: {
                        "steps": len(items),
                        "steps_with_async_kernel_tail": sum(
                            row["kernel_tail_clipped"] for row in items
                        ),
                        "max_gpu_tail_after_engine_return_ns": max(
                            row["gpu_tail_after_engine_return_ns"] for row in items
                        ),
                        "scheduled_tokens": sum(row["scheduled_tokens"] for row in items),
                        **{
                            field: math.fsum(row[field] for row in items)
                            for field in (
                                "engine_step_s",
                                "gpu_kernel_union_s",
                                "engine_step_minus_gpu_kernel_union_s",
                            )
                        },
                    }
                    for phase, items in phase_rows.items()
                },
            }
        )
    return results


def audit_plugin(raw, eager):
    report = []
    for rank in range(8):
        events = json.loads((raw / f"collective-semantic-{rank}.json").read_text())["events"]
        calls = {
            event["event_id"]: event
            for event in events
            if event.get("origin") == "eager_registered_implementation"
            and event["family"] == "nccl"
        }
        selected = [row for row in eager[rank]["bound"] if row["backend"] == "nccl"]
        if len(selected) != 64 or set(calls) != {row["event_id"] for row in selected}:
            raise ValueError("unexpected NCCL trace scope")
        summary = json.loads((raw / f"trace-rank-{rank}-summary.json").read_text())
        worker_pid = summary["pid"]
        raw_events = []
        communicators = set()
        for path in sorted(raw.glob(f"nccl-*-{rank}-*.jsonl")):
            data = read_jsonl(path)
            init = data[0]
            if (
                init["kind"] != "init"
                or init["rank"] != rank
                or init["nranks"] != 8
                or init["pid"] != worker_pid
                or init["expected_nccl_version"] != 23007
                or data[-1] != {"kind": "finalize", "lost_or_invalid": 0}
            ):
                raise ValueError(f"NCCL profiler lifecycle was incomplete: {path.name}")
            if init["comm_id"] in communicators:
                raise ValueError("duplicate profiler communicator log")
            communicators.add(init["comm_id"])
            raw_events.extend(row for row in data if row["kind"] == "collective")
        if not raw_events:
            raise ValueError("no NCCL profiler events")
        rows = []
        used = set()
        for call_id, call in calls.items():
            candidates = [
                event
                for event in raw_events
                if event["payload_valid"]
                and event["pid"] == worker_pid
                and event["operation"] == "AllGather"
                and event["algorithm"] == "RING"
                and event["protocol"] == "LL"
                and call["host_monotonic_start_ns"]
                <= event["host_start_ns"]
                <= event["host_end_ns"]
                <= call["host_monotonic_end_ns"]
                and event["logical_payload_bytes"] == call["logical_payload_bytes"]
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"NCCL call {call_id} had {len(candidates)} qualified profiler events"
                )
            event = candidates[0]
            identity = (event["comm_id"], event["event_id"])
            if identity in used:
                raise ValueError("NCCL profiler event matched multiple calls")
            used.add(identity)
            rows.append(
                {
                    "call_id": call_id,
                    "phase": call["phase"],
                    "profiler_communicator": identity[0],
                    "profiler_event_id": identity[1],
                    "clock_domain": "same-process Linux CLOCK_MONOTONIC",
                    "profiler_start_ns": event["host_start_ns"],
                    "profiler_end_ns": event["host_end_ns"],
                    "logical_payload_bytes": event["logical_payload_bytes"],
                }
            )
        report.append(
            {
                "rank": rank,
                "calls": rows,
                "counts_by_phase": dict(Counter(row["phase"] for row in rows)),
            }
        )
    return report


def main(directory):
    raw = directory / "results/eng108-probe"
    joined = json.loads((directory / "joined-phase-trace.json").read_text())
    eager = json.loads((directory / "eager-audit.json").read_text())["ranks"]
    outcomes = {}
    for name, function, args in (
        ("engine_step", audit_steps, (raw, joined)),
        ("nccl_profiler", audit_plugin, (raw, eager)),
    ):
        try:
            outcomes[name] = {"passed": True, "ranks": function(*args)}
        except (OSError, ValueError, KeyError) as exc:
            outcomes[name] = {"passed": False, "error": str(exc)}
    return outcomes


if __name__ == "__main__":
    print(json.dumps(main(Path(__file__).resolve().parent), indent=2))

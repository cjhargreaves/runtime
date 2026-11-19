"""Join eager communication kernels to observed collective calls."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from collective_family import family

BACKENDS = {
    "symmetric_memory_unspecified_owner": {"torch_symmetric"},
    "flashinfer": {"flashinfer"},
    "nccl": {"nccl", "nccl_symmetric"},
    "vllm_custom": {"vllm_custom"},
}


def contains(start, end, api):
    return start <= api["start_ns"] < api["end_ns"] <= end


def audit_rank(root, rank):
    summary = json.loads((root / f"trace-rank-{rank}-summary.json").read_text())
    semantic = json.loads((root / f"collective-semantic-{rank}.json").read_text())
    if summary["rank"] != rank or summary["dropped_records"] != 0:
        raise ValueError("trace rank or loss check failed")
    if semantic["native_operation_thread_ids"] != [summary["pid"]]:
        raise ValueError("expected one semantic host thread")
    steps = [
        json.loads(line)
        for operation in ("forward", "sample_tokens")
        for line in (root / f"rank-{rank}-{operation}.jsonl").read_text().splitlines()
    ]
    events = [
        event
        for event in semantic["events"]
        if event.get("origin") == "eager_registered_implementation"
    ]
    with gzip.open(root / f"trace-rank-{rank}.json.gz", "rt") as stream:
        trace = json.load(stream)
    launches = defaultdict(list)
    for row in trace:
        if row["kind"] == "runtime":
            launches[row["correlation_id"]].append(row)
    bound = []
    unmatched = []
    threads = set()
    for kernel in trace:
        if kernel["kind"] != "kernel" or kernel.get("graph_id"):
            continue
        backend = family(kernel["name"])
        if backend is None:
            continue
        apis = launches[kernel["correlation_id"]]
        matches = {}
        for api in apis:
            enclosing = [
                step
                for step in steps
                if contains(step["cupti_start_ns"], step["cupti_end_ns"], api)
            ]
            if len(enclosing) != 1:
                continue
            step = enclosing[0]
            threads.add(api["thread_id"])
            for event in events:
                if (
                    event["rank"] == rank
                    and event["family"] in BACKENDS[backend]
                    and event["clock_domain"] == "cupti_timestamp"
                    and event["step_id"] == str(step["step_index"])
                    and event["phase"] == step["work"]["phase"]
                    and contains(event["host_start_ns"], event["host_end_ns"], api)
                ):
                    matches[event["event_id"]] = event
        row = {
            "backend": backend,
            "kernel": kernel["name"],
            "correlation_id": kernel["correlation_id"],
        }
        if len(matches) == 1:
            event = next(iter(matches.values()))
            bound.append(
                {
                    **row,
                    "event_id": event["event_id"],
                    "phase": event["phase"],
                    "logical_payload_bytes": event["logical_payload_bytes"],
                }
            )
        else:
            unmatched.append({**row, "candidate_count": len(matches)})
    if len(threads) != 1:
        raise ValueError(f"expected one relevant CUDA launch thread, found {len(threads)}")
    if len({row["event_id"] for row in bound}) != len(bound):
        raise ValueError("multiple kernels share a semantic call; deduplicate before totaling")
    return {
        "rank": rank,
        "bound_counts": dict(Counter(r["backend"] for r in bound)),
        "unmatched_counts": dict(Counter(r["backend"] for r in unmatched)),
        "bound": bound,
        "unmatched": unmatched,
    }


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1])
    print(json.dumps({"ranks": [audit_rank(root, rank) for rank in range(8)]}, indent=2))

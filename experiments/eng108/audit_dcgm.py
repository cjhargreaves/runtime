"""Decode DCGM dmon receipts and validate coverage during the Kimi load stage."""

import itertools
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

from audit_phase import normalized_uuid, read_jsonl

# Keys and attributes as the collector stores them (collector/data/dcgm_fields.json).
FIELDS = (
    (1002, "hw.gpu.sm.active", {}, "fraction"),
    (1005, "hw.gpu.dram.active", {}, "fraction"),
    (1011, "hw.gpu.nvlink.throughput", {"network.io.direction": "transmit"}, "bytes/s"),
    (1012, "hw.gpu.nvlink.throughput", {"network.io.direction": "receive"}, "bytes/s"),
)
DEVICE = re.compile(
    r"^\|\s*(\d+)\s*\|\s*Name:[^\n]*\n"
    r"^\|[^\n]*PCI Bus ID:[^\n]*\n"
    r"^\|[^\n]*Device UUID:\s*(GPU-[\da-fA-F-]{36})\b",
    re.MULTILINE,
)
ROW = re.compile(r"^\s*GPU\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$")


def audit(root):
    ids = {
        int(match[1]): normalized_uuid(match[2])
        for match in DEVICE.finditer((root / "dcgm-preflight.log").read_text())
    }
    workers = {
        normalized_uuid(
            json.loads((root / f"trace-rank-{rank}-summary.json").read_text())["identity"][
                "gpu_uuid"
            ]
        ): rank
        for rank in range(8)
    }
    if len(ids) != 8 or set(ids.values()) != set(workers):
        raise ValueError(f"DCGM GPU discovery UUIDs do not match the eight workers: {ids}")
    boundaries = read_jsonl(root / "dcgm-load-boundaries.jsonl")
    if {(row["index"], row["kind"]) for row in boundaries} != {
        (i, kind) for i in range(32) for kind in ("start", "end")
    }:
        raise ValueError("incomplete DCGM load-stage timing")
    start = min(row["utc_ns"] for row in boundaries if row["kind"] == "start")
    end = max(row["utc_ns"] for row in boundaries if row["kind"] == "end")
    samples = []
    receipt_times = {gpu: [] for gpu in ids}
    availability = Counter()
    positives = Counter()
    for record in read_jsonl(root / "dcgm-timestamped.jsonl"):
        stamp = record["received_utc_ns"]
        # The first tick can include pre-load time.
        if not start + 1_000_000_000 <= stamp <= end:
            continue
        if not (match := ROW.match(record["line"])):
            continue
        gpu = int(match[1])
        gpu_uuid = ids[gpu]
        receipt_times[gpu].append(stamp)
        for (field, key, attributes, unit), item in zip(FIELDS, match.groups()[1:], strict=True):
            if item == "N/A":
                continue
            value = float(item)
            if not math.isfinite(value) or value < 0 or (unit == "fraction" and value > 1):
                raise ValueError(f"DCGM out-of-range field {field}: {item}")
            availability[gpu, field] += 1
            positives[gpu, field] += value > 0
            samples.append(
                {
                    "received_utc_ns": stamp,
                    "dcgm_entity_id": gpu,
                    "gpu_uuid": gpu_uuid,
                    "rank": workers[gpu_uuid],
                    "field_id": field,
                    "key": key,
                    "attributes": attributes,
                    "unit": unit,
                    "value": value,
                }
            )
    expected = {(gpu, field) for gpu in ids for field, _, _, _ in FIELDS}
    if set(availability) != expected or min(availability.values()) < 2:
        raise ValueError("fewer than two finite in-load DCGM samples per GPU and field")
    if any(positives[gpu, field] == 0 for gpu, field in expected):
        raise ValueError("a requested field never registered positive traffic during load")
    intervals = [
        (right - left) / 1e9
        for receipts in receipt_times.values()
        for left, right in itertools.pairwise(receipts)
    ]
    cadence = statistics.median(intervals)
    if not 0.8 <= cadence <= 1.2:
        raise ValueError(f"DCGM receipt cadence outside expected 1 Hz tolerance: {cadence}")
    return {
        "scope": "independent Kimi load stage after the CUPTI trace and phase-counter passes",
        "timestamp_basis": "host receipt of line-buffered DCGM CLI output",
        "median_interval_s": cadence,
        "valid_samples": len(samples),
        "minimum_per_gpu_field": min(availability.values()),
        "samples": samples,
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(audit(Path(sys.argv[1])), indent=2))

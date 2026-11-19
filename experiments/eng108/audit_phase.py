"""Qualify Kimi phase counter windows and compute a peak-bandwidth candidate."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

KEYS = ("data_tx", "data_rx", "raw_tx", "raw_rx")
H200_NVLINK_BYTES_PER_SECOND_PER_DIRECTION = 450_000_000_000
H200_CAPACITY_SOURCE = "https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html"
# Allow for request-boundary work and endpoint polling granularity.
MAX_DATA_DISAGREEMENT = 0.02
MAX_RAW_DISAGREEMENT = 0.05


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def normalized_uuid(uuid):
    return uuid.lower().removeprefix("gpu-")


def delta(before, after):
    values = {}
    for key in KEYS:
        left, right = before[key], after[key]
        if (
            left["status"] != 0
            or right["status"] != 0
            or type(left["kib"]) is not int
            or type(right["kib"]) is not int
            or left["kib"] > right["kib"]
            or left["sample_timestamp_us"] >= right["sample_timestamp_us"]
        ):
            raise ValueError(f"unavailable, decreasing or stale counter: {key}")
        values[key] = 1024 * (right["kib"] - left["kib"])
    return values


def compare(value, reference):
    return abs(value - reference) / max(abs(reference), 1)


def audit(
    root,
    *,
    tx_bytes_per_s=H200_NVLINK_BYTES_PER_SECOND_PER_DIRECTION,
    rx_bytes_per_s=H200_NVLINK_BYTES_PER_SECOND_PER_DIRECTION,
    capacity_source=H200_CAPACITY_SOURCE,
):
    if not isinstance(capacity_source, str) or not capacity_source.strip():
        raise ValueError("capacity source is required")
    for value in (tx_bytes_per_s, rx_bytes_per_s):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("endpoint capacity must be finite positive bytes per second")
    if (tx_bytes_per_s, rx_bytes_per_s) != (
        H200_NVLINK_BYTES_PER_SECOND_PER_DIRECTION,
    ) * 2 and capacity_source == H200_CAPACITY_SOURCE:
        raise ValueError("nondefault capacity requires its own source")
    endpoint = {
        (row["stage"], row["index"]): row for row in read_jsonl(root / "endpoint-counters.jsonl")
    }
    results = read_jsonl(root / "request-results.jsonl")
    runs = {
        row["prompt_token_ids_sha256"]: row["index"]
        for row in results
        if row["stage"] == "phase_counters"
    }
    if sorted(runs.values()) != [0, 1]:
        raise ValueError("expected two distinct phase-pass requests")
    request_metadata = {
        (row["stage"], row["index"]): row for row in read_jsonl(root / "request-manifest.jsonl")
    }
    for index in (0, 1):
        paired = [
            request_metadata[(stage, index)]
            for stage in ("control_before", "primary", "prefill_only", "phase_counters")
        ]
        if len({row["prompt_token_ids_sha256"] for row in paired}) != 1:
            raise ValueError("paired requests use different prompts")
        if [row["output_tokens"] for row in paired] != [32, 32, 1, 32]:
            raise ValueError("unexpected paired request output lengths")

    outputs = {(row["stage"], row["index"]): row["output_token_ids"] for row in results}
    control_output_ids_match = all(
        outputs["control_before", i] == outputs["primary", i] == outputs["phase_counters", i]
        and outputs["prefill_only", i] == outputs["phase_counters", i][:1]
        for i in (0, 1)
    )
    step_inventory = {}
    diagnostics = []
    raw_diagnostics = []
    rank_rows = []
    uuids = set()
    for rank in range(8):
        phase_totals = Counter()
        per_request = {}
        previous_end = 0
        phase_counts = Counter()
        positions = Counter()
        scheduler_ids = {}
        uuid = None
        for row in read_jsonl(root / f"phase-counters-{rank}.jsonl"):
            before, after = row["before"], row["after"]
            if before["rank"] != rank or after["rank"] != rank:
                raise ValueError("worker counter rank mismatch")
            current = normalized_uuid(before["gpu_uuid"])
            if uuid is None:
                uuid = current
            if current != uuid or normalized_uuid(after["gpu_uuid"]) != uuid:
                raise ValueError("counter UUID changed inside rank")
            if (
                not previous_end
                <= before["host_before_ns"]
                <= before["host_after_ns"]
                <= after["host_before_ns"]
                <= after["host_after_ns"]
            ):
                raise ValueError("overlapping or invalid host counter boundaries")
            previous_end = after["host_after_ns"]
            work = row["work"]
            phase = work["phase"]
            if phase not in ("prefill", "decode") or len(work["requests"]) != 1:
                raise ValueError("expected one scheduler request per phase counter step")
            request = work["requests"][0]
            if request["phase"] != phase or work["scheduled_tokens"] != (
                512 if phase == "prefill" else 1
            ):
                raise ValueError("phase and scheduled work disagree")
            request_index = runs[request["prompt_token_ids_sha256"]]
            sid = request["request_id"]
            if scheduler_ids.setdefault(request_index, sid) != sid:
                raise ValueError("multiple scheduler requests for one phase-pass prompt")
            positions[request_index, phase, request["prior_computed_tokens"]] += 1
            for point in (before, after):
                for key, field in point["fields"].items():
                    sample_ns = field["sample_timestamp_us"] * 1000
                    if not point["host_before_ns"] - 1000 <= sample_ns <= point["host_after_ns"]:
                        diagnostics.append(
                            f"rank {rank}, step {row['step_index']}, {key}: counter timestamp outside read window"
                        )
            phase_counts[request_index, phase] += 1
            values = delta(before["fields"], after["fields"])
            per_request.setdefault(request_index, {}).setdefault(phase, Counter()).update(values)
            phase_totals.update({(phase, key): value for key, value in values.items()})
            identity = (
                row["step_index"],
                request_index,
                phase,
                work["scheduled_tokens"],
            )
            ranks = step_inventory.setdefault(identity, {})
            if rank in ranks:
                raise ValueError("duplicate counter step on rank")
            ranks[rank] = values
        if phase_counts != {
            (i, phase): count for i in (0, 1) for phase, count in (("prefill", 1), ("decode", 31))
        }:
            raise ValueError(f"rank {rank} has incomplete scheduler phase coverage")
        if positions != {
            (i, phase, position): 1
            for i in (0, 1)
            for phase, observed in (("prefill", [0]), ("decode", range(512, 543)))
            for position in observed
        }:
            raise ValueError("counter pass context positions differ from primary workload")
        uuids.add(uuid)
        checks = []
        for index, phase_values in sorted(per_request.items()):
            measured = {}
            for stage in (
                "control_before",
                "primary",
                "prefill_only",
                "phase_counters",
            ):
                window = endpoint[(stage, index)]
                a, b = [
                    next(
                        device["counters"]
                        for device in window[side]
                        if normalized_uuid(device["gpu_uuid"]) == uuid
                    )
                    for side in ("before", "after")
                ]
                measured[stage] = delta(a, b)
            for key in KEYS:
                prefill, decode = (phase_values[phase][key] for phase in ("prefill", "decode"))
                standalone = measured["prefill_only"][key]
                difference = measured["control_before"][key] - standalone
                checks.append(
                    {
                        "request_index": index,
                        "field": key,
                        "prefill_step_bytes": prefill,
                        "decode_step_bytes": decode,
                        "prefill_only_request_bytes": standalone,
                        "decode_from_paired_requests_bytes": difference,
                        "whole_phase_pass_request_bytes": measured["phase_counters"][key],
                        "whole_traced_request_bytes": measured["primary"][key],
                        "fractional_phase_pass_disagreement": compare(
                            prefill + decode, measured["phase_counters"][key]
                        ),
                        "fractional_traced_pass_disagreement": compare(
                            prefill + decode, measured["primary"][key]
                        ),
                        "fractional_prefill_disagreement": compare(prefill, standalone),
                        "fractional_decode_disagreement": compare(decode, difference),
                    }
                )
                check = checks[-1]
                is_data = key.startswith("data_")
                limit = MAX_DATA_DISAGREEMENT if is_data else MAX_RAW_DISAGREEMENT
                if any(
                    value > limit
                    for label, value in check.items()
                    if label.startswith("fractional_")
                ):
                    target = diagnostics if is_data else raw_diagnostics
                    target.append(
                        f"rank {rank}, request {index}, {key} disagrees with independent windows"
                    )
        rank_rows.append(
            {
                "rank": rank,
                "gpu_uuid": uuid,
                "phase_totals_bytes": {
                    phase: {key: phase_totals[phase, key] for key in KEYS}
                    for phase in ("prefill", "decode")
                },
                "request_checks": checks,
            }
        )
    if len(uuids) != 8 or any(set(ranks) != set(range(8)) for ranks in step_inventory.values()):
        raise ValueError("phase windows do not agree across eight distinct GPUs")

    phases = {}
    for phase in ("prefill", "decode"):
        selected = [
            (identity, rows) for identity, rows in step_inventory.items() if identity[2] == phase
        ]
        tokens = sum(identity[3] for identity, _ in selected)
        row = {"steps": len(selected), "scheduled_tokens": tokens}
        for basis in ("data", "raw"):
            floor = math.fsum(
                max(
                    max(rank[f"{basis}_tx"] / tx_bytes_per_s, rank[f"{basis}_rx"] / rx_bytes_per_s)
                    for rank in rows.values()
                )
                for _, rows in selected
            )
            row[f"{basis}_endpoint_peak_bandwidth_floor_s"] = floor
            row[f"{basis}_diagnostic_candidate_tokens_per_s"] = (
                tokens / floor if floor > 0 else None
            )
        phases[phase] = row
    return {
        "measurement_scope": "Kimi TP8 counter pass with CUDA-complete step windows; latency is measured separately",
        "bandwidth_scope": "independent full-duplex per-GPU endpoint capacities",
        "bandwidth_source": capacity_source,
        "tx_capacity_bytes_per_s": tx_bytes_per_s,
        "rx_capacity_bytes_per_s": rx_bytes_per_s,
        "data_disagreement_limit": MAX_DATA_DISAGREEMENT,
        "paired_output_token_ids_match": control_output_ids_match,
        "phase_reconciliation_passed": not diagnostics,
        "raw_disagreement_limit": MAX_RAW_DISAGREEMENT,
        "raw_phase_reconciliation_passed": not diagnostics and not raw_diagnostics,
        "raw_diagnostics": raw_diagnostics,
        "diagnostics": diagnostics,
        "per_operation_physical_bytes_verified": False,
        "phase_diagnostics": phases,
        "ranks": rank_rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--tx-bytes-per-s", type=float, default=H200_NVLINK_BYTES_PER_SECOND_PER_DIRECTION
    )
    parser.add_argument(
        "--rx-bytes-per-s", type=float, default=H200_NVLINK_BYTES_PER_SECOND_PER_DIRECTION
    )
    parser.add_argument("--capacity-source", default=H200_CAPACITY_SOURCE)
    args = parser.parse_args()
    print(
        json.dumps(
            audit(
                args.results,
                tx_bytes_per_s=args.tx_bytes_per_s,
                rx_bytes_per_s=args.rx_bytes_per_s,
                capacity_source=args.capacity_source,
            ),
            indent=2,
        )
    )

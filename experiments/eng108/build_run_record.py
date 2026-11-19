"""Attach verified Kimi interconnect observations to a local engine run record."""

import gzip
import json
from itertools import pairwise

from audit_phase import normalized_uuid


def load(path):
    return json.loads(path.read_text())


def build(root, out):
    run = load(root / "engine_record.json")
    phase = load(out / "phase-counter-audit.json")
    work = load(out / "request-work-verification.json")
    if not phase["raw_phase_reconciliation_passed"] or work["ranks_verified"] != 8:
        raise ValueError("qualified counter reconciliation and scheduler evidence required")
    reference = load(out / "compute-hbm-reference.json")
    decode_timing = load(out / "decode-timing.json")
    timing = load(out / "step-profiler-audit.json")
    if not all(timing[name]["passed"] for name in ("engine_step", "nccl_profiler")):
        raise ValueError("engine-step and direct NCCL profiler verification required")
    eager = load(out / "eager-audit.json")["ranks"]
    joined = load(out / "joined-phase-trace.json")["ranks"]
    rank_records = []
    for rank in range(8):
        gpu = phase["ranks"][rank]
        if eager[rank]["unmatched"] or gpu["gpu_uuid"] != normalized_uuid(
            joined[rank]["identity"]["gpu_uuid"]
        ):
            raise ValueError("eager coverage or rank/UUID binding failed")
        with gzip.open(root / f"trace-rank-{rank}.json.gz", "rt") as stream:
            events = json.load(stream)
        kernels = {
            row["correlation_id"]: row
            for row in events
            if row["kind"] == "kernel"
            and not row["graph_id"]
            and "ncclDevKernel_AllGather_RING_LL" in row["name"]
        }
        values = {}
        for name in ("prefill", "decode"):
            calls = [
                row
                for row in eager[rank]["bound"]
                if row["backend"] == "nccl" and row["phase"] == name
            ]
            spans = sorted(
                (
                    kernels[c["correlation_id"]]["start_ns"],
                    kernels[c["correlation_id"]]["end_ns"],
                )
                for c in calls
            )
            if len(calls) != (2 if name == "prefill" else 62) or any(
                a[1] > b[0] for a, b in pairwise(spans)
            ):
                raise ValueError("unexpected NCCL phase coverage or overlapping kernel spans")
            plugin_calls = [
                row
                for row in timing["nccl_profiler"]["ranks"][rank]["calls"]
                if row["phase"] == name
            ]
            semantic_by_id = {row["event_id"]: row["logical_payload_bytes"] for row in calls}
            if len(plugin_calls) != len(calls) or semantic_by_id != {
                row["call_id"]: row["logical_payload_bytes"] for row in plugin_calls
            }:
                raise ValueError("NCCL profiler and semantic payloads differ")
            engine_step = timing["engine_step"]["ranks"][rank]["phases"][name]
            steps = [row for row in joined[rank]["steps"] if row["work"]["phase"] == name]
            values[name] = {
                "nccl.coll.bytes": sum(row["logical_payload_bytes"] for row in plugin_calls),
                "nccl.coll.exec_us": sum(b - a for a, b in spans) / 1000,
                "nccl.coll.count": len(calls),
                "nccl.coll.coverage": len(plugin_calls) / len(calls),
                "nvlink_endpoint_bytes": gpu["phase_totals_bytes"][name],
                "engine_step_s": engine_step["engine_step_s"],
                "engine_step_minus_gpu_kernel_union_s": engine_step[
                    "engine_step_minus_gpu_kernel_union_s"
                ],
                "gpu_span_minus_active_kernel_s": sum(
                    row["gpu_execution_span_s"] - row["kernel_active_union_s"] for row in steps
                ),
            }
        rank_records.append({"rank": rank, "gpu_uuid": gpu["gpu_uuid"], "phases": values})

    dcgm = load(out / "dcgm-audit.json")
    ceilings = {}
    for row in reference["conditional_phase_rows"]:
        name = row["phase"]
        counter_result = phase["phase_diagnostics"][name]
        if (
            row["tokens"] != counter_result["scheduled_tokens"]
            or row["steps"] != counter_result["steps"]
        ):
            raise ValueError("phase counter and trace workload differ")
        bounds = {
            "compute": row["conditional_compute_ceiling_tokens_s"],
            "hbm": row["conditional_hbm_ceiling_tokens_s"],
            "interconnect": counter_result["raw_diagnostic_candidate_tokens_per_s"],
        }
        ceilings[name] = {
            "scheduled_tokens": row["tokens"],
            "ceiling_tokens_per_s": bounds,
            "binding_under_peak_bandwidth_model": min(bounds, key=bounds.get),
            "interconnect_basis": "protocol-inclusive endpoint bytes",
        }
    run["gitm.eng108_interconnect"] = {
        "slurm_job_id": int(load(root / "run_manifest.json")["slurm_job_id"]),
        "ranks": rank_records,
        "phase_bandwidth_ceiling_comparison": ceilings,
        "compute_hbm_capacity_inputs": reference["capacity_inputs"],
        "batch1_decode_timing": {
            "trace_steps": decode_timing["step_count"],
            "mean_step_rank_bounds_ns": decode_timing["mean_step_rank_bounds_ns"],
            "steps_where_max_collective_exceeds_min_non_collective": decode_timing[
                "steps_where_max_collective_exceeds_min_non_collective"
            ],
            "scope": "Kernel interval occupancy from the Job 574 CUPTI pass. "
            "Collectives can include synchronization and fused work. "
            "The comparison does not establish latency on the end-to-end critical path.",
        },
        "nvlink_peak_bandwidth_source": phase["bandwidth_source"],
        "tx_capacity_bytes_per_s": phase["tx_capacity_bytes_per_s"],
        "rx_capacity_bytes_per_s": phase["rx_capacity_bytes_per_s"],
        "nccl_bytes_basis": "NCCL profiler logical payload matched to recognized NCCL kernels in the traced requests",
        "nccl_coverage_scope": "Matched NCCL profiler calls divided by traced NCCL AllGather calls. "
        "Each decode rank-step has one NCCL call among 124 recognized collective kernels.",
        "timing_residual_scope": "Synchronous vLLM EngineCore step elapsed minus attributed GPU kernel interval union, per rank",
        "telemetry": {
            "source": "DCGM 4.7.1 dmon",
            "file": "dcgm-timestamped.jsonl",
            "timestamp_basis": dcgm["timestamp_basis"],
            "median_interval_s": dcgm["median_interval_s"],
            "minimum_valid_samples_per_gpu_and_key": dcgm["minimum_per_gpu_field"],
            "dcgm_capture_verified": True,
            "dcgm_ingestion_verified": False,
        },
        "counter_phase_windows_reconciled": True,
        "paired_output_token_ids_match": phase["paired_output_token_ids_match"],
        "per_operation_physical_bytes_verified": False,
        "collector_postgres_persistence_verified": False,
        "collector_observation_scope": "historical import; DCGM separate load pass; NCCL phase aggregates",
    }
    return run

"""Re-derive the comparison with the reviewed-path code from ENG-104 PR #255."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from gitm.planner.kimi_work import (
    derive_step,
    execution_profile,
    flashattn_attention_path,
    observation_value,
)
from gitm.planner.phase_ceilings import DeviceCapacity, RankWork, price_rank_work


def load(path):
    return json.loads(path.read_text())


def derive(raw, joined, capacity):
    if not joined["trace_work_join_passed"]:
        raise ValueError("qualified per-rank step work required")
    manifest = load(raw / "run_manifest.json")
    engine = load(raw / "engine_record.json")["gitm.engine_descriptions"][manifest["experiment_id"]]
    execution = execution_profile(
        engine, load(raw / "worker-precision.json"), load(raw / "execution-scope.json")
    )
    config = observation_value(engine["static_config"])
    version = observation_value(engine["engine_version"])
    rank_overrides = capacity.get("by_rank", {})
    if set(rank_overrides) - {str(rank) for rank in range(8)}:
        raise ValueError("capacity overrides must use ranks 0 through 7")
    devices = {}
    step_work = defaultdict(list)
    for row in joined["ranks"]:
        rank = row["rank"]
        if rank in devices:
            raise ValueError("duplicate device rank in trace")
        limits = {**capacity["defaults"], **rank_overrides.get(str(rank), {})}
        devices[rank] = DeviceCapacity(
            rank=rank,
            gpu_uuid=row["identity"]["gpu_uuid"],
            driver_version="not retained in Job 574 capture",
            **limits,
        )
        for step in row["steps"]:
            step_work[step["step_index"]].append((rank, step["work"]))
    phases = {}
    for step in joined["combined_steps"]:
        demands = []
        for rank, work in step_work[step["step_index"]]:
            requests = work["requests"]
            path, evidence = flashattn_attention_path(engine, requests, engine_version=version)
            model = derive_step(
                config,
                requests,
                execution,
                attention_path=path,
                attention_evidence=evidence,
            )
            traffic = model["per_rank_hbm"]
            demands.append(
                RankWork.model_validate(
                    {
                        "rank": rank,
                        "compute": {
                            "flops_by_execution_path": model["flops_by_execution_path"],
                            "basis": "source_derived",
                            "evidence": evidence,
                        },
                        "hbm": {
                            "read_bytes": traffic["read_bytes"],
                            "write_bytes": traffic["write_bytes"],
                            "basis": traffic["basis"],
                            "routing_basis": traffic["routing_basis"],
                            "evidence": "conditional streamed-weight work model",
                        },
                    }
                )
            )
        floors = price_rank_work(demands, devices)
        phases.setdefault(step["phase"], []).append(
            (
                step["scheduled_tokens"],
                floors["compute_resource_floor_s"],
                floors["hbm_resource_floor_s"],
            )
        )
    results = []
    for phase, rows in phases.items():
        tokens = sum(row[0] for row in rows)
        compute_floor = math.fsum(row[1] for row in rows)
        hbm_floor = math.fsum(row[2] for row in rows)
        results.append(
            {
                "phase": phase,
                "tokens": tokens,
                "steps": len(rows),
                "compute_resource_floor_s": compute_floor,
                "hbm_resource_floor_s": hbm_floor,
                "conditional_compute_ceiling_tokens_s": tokens / compute_floor,
                "conditional_hbm_ceiling_tokens_s": tokens / hbm_floor,
            }
        )
    return {"conditional_phase_rows": results, "capacity_inputs": capacity}


if __name__ == "__main__":
    print(
        json.dumps(
            derive(Path(sys.argv[1]), load(Path(sys.argv[2])), load(Path(sys.argv[3]))), indent=2
        )
    )

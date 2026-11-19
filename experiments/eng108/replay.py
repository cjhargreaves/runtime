"""Rebuild the Job 574 evidence from an extracted archive without GPUs or Postgres."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import audit_dcgm
import audit_eager
import audit_phase
import audit_step_profiler
import build_run_record
import join_trace_process_scope
import verify_requests

JOB_574_MANIFEST_SHA256 = "d04b68f9e56c86d83c8bfef0e18b6b244210960263d39dca9ba5ad0885318f82"
ENG104_COMMIT = "c91782880a8fdf1ab1dc8ac57e13d7c90f2ecc7c"


def verify_archive(raw):
    manifest_file = raw / "SHA256SUMS.json"
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != JOB_574_MANIFEST_SHA256:
        raise ValueError("expected the frozen job 574 raw manifest")
    manifest = json.loads(manifest_file.read_text())
    for name, expected in manifest.items():
        path = raw / name
        if path.parent != raw or path.is_symlink():
            raise ValueError(f"invalid archive path: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"raw file hash mismatch: {name}")
    return len(manifest)


def write_json(out, name, contents):
    with (out / name).open("x") as stream:
        json.dump(contents, stream, allow_nan=False, indent=2)
        stream.write("\n")


def replay(raw, out, eng104, *, peaks, tx_bytes_per_s, rx_bytes_per_s, capacity_source):
    raw = raw.resolve(strict=True)
    out = out.resolve()
    eng104 = eng104.resolve(strict=True)
    peaks = peaks.resolve(strict=True)
    if out.resolve().is_relative_to(raw):
        raise ValueError("output must be outside the raw capture directory")
    count = verify_archive(raw)
    commit = subprocess.check_output(
        ["git", "-C", str(eng104), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != ENG104_COMMIT:
        raise ValueError(f"expected ENG-104 comparison checkout at {ENG104_COMMIT}")
    if subprocess.check_output(
        [
            "git",
            "-C",
            str(eng104),
            "status",
            "--porcelain",
            "--",
            "gitm/planner/kimi_work.py",
            "gitm/planner/phase_ceilings.py",
        ],
        text=True,
    ):
        raise ValueError("ENG-104 work model or resource pricer has local changes")
    out.mkdir()
    phase = audit_phase.audit(
        raw,
        tx_bytes_per_s=tx_bytes_per_s,
        rx_bytes_per_s=rx_bytes_per_s,
        capacity_source=capacity_source,
    )
    if not phase["raw_phase_reconciliation_passed"]:
        raise ValueError("raw phase counter reconciliation failed")
    write_json(out, "phase-counter-audit.json", phase)
    write_json(out, "dcgm-audit.json", audit_dcgm.audit(raw))
    eager = [audit_eager.audit_rank(raw, rank) for rank in range(8)]
    if any(row["unmatched"] for row in eager):
        raise ValueError("the eager trace contains unmatched recognized collectives")
    write_json(out, "eager-audit.json", {"ranks": eager})
    joined = join_trace_process_scope.analyze(raw)
    if not joined["trace_work_join_passed"]:
        raise ValueError(f"trace attribution failed: {joined['issues']}")
    write_json(out, "joined-phase-trace.json", joined)
    write_json(out, "request-work-verification.json", verify_requests.verify(raw, joined))
    decode_timing = join_trace_process_scope.compare_decode_timing(joined)
    write_json(out, "decode-timing.json", decode_timing)
    comparison_script = Path(__file__).with_name("compute_hbm_reference.py")
    comparison = subprocess.check_output(
        [
            sys.executable,
            str(comparison_script),
            str(raw),
            str(out / "joined-phase-trace.json"),
            str(peaks),
        ],
        cwd=eng104,
        env={**os.environ, "PYTHONPATH": str(eng104), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    write_json(out, "compute-hbm-reference.json", json.loads(comparison))
    timing = {
        "engine_step": {"passed": True, "ranks": audit_step_profiler.audit_steps(raw, joined)},
        "nccl_profiler": {"passed": True, "ranks": audit_step_profiler.audit_plugin(raw, eager)},
    }
    write_json(out, "step-profiler-audit.json", timing)
    record = build_run_record.build(raw, out)
    write_json(out, "run-record-interconnect.json", record)
    return {
        "verified_raw_files": count,
        "comparison": record["gitm.eng108_interconnect"]["phase_bandwidth_ceiling_comparison"],
        "decode_timing": record["gitm.eng108_interconnect"]["batch1_decode_timing"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--eng104-checkout", required=True, type=Path)
    parser.add_argument("--peaks", required=True, type=Path, help="compute and HBM capacity JSON")
    parser.add_argument(
        "--tx-bytes-per-s",
        type=float,
        default=audit_phase.H200_NVLINK_BYTES_PER_SECOND_PER_DIRECTION,
    )
    parser.add_argument(
        "--rx-bytes-per-s",
        type=float,
        default=audit_phase.H200_NVLINK_BYTES_PER_SECOND_PER_DIRECTION,
    )
    parser.add_argument("--capacity-source", default=audit_phase.H200_CAPACITY_SOURCE)
    args = parser.parse_args()
    print(
        json.dumps(
            replay(
                args.raw,
                args.output,
                args.eng104_checkout,
                peaks=args.peaks,
                tx_bytes_per_s=args.tx_bytes_per_s,
                rx_bytes_per_s=args.rx_bytes_per_s,
                capacity_source=args.capacity_source,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

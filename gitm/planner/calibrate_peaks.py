"""Measure achievable peaks on the live SKU and compare to the datasheet catalogue.

Probes (PyTorch):
  - GEMM sweep per dtype → peak FLOP/s
  - device-to-device copy → HBM bytes/s
  - multi-GPU peer copy / NCCL allreduce → interconnect bytes/s

Writes ``peak_calibration.json`` and a drop-in ``peak_calibration.measured.yaml``
under ``--out``. Does not mutate the packaged catalogue (container jobs are
read-only on the install); paste the YAML snippet into catalogue.yaml after the run.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

DATASHEET_FIELDS = (
    "peak_flops_fp16_per_s",
    "peak_flops_fp8_per_s",
    "peak_flops_fp4_per_s",
    "peak_flops_fp32_per_s",
    "hbm_bw_bytes_per_s",
    "interconnect_bw_bytes_per_s",
)

# Catalogue peak field for each compute dtype we may sweep.
DTYPE_TO_FIELD = {
    "fp16": "peak_flops_fp16_per_s",
    "bf16": "peak_flops_fp16_per_s",  # datasheet shares one dense Tensor Core peak
    "fp8": "peak_flops_fp8_per_s",
    "fp4": "peak_flops_fp4_per_s",
    "fp32": "peak_flops_fp32_per_s",
}

DEFAULT_DTYPES = ("fp16", "bf16", "fp8", "fp32")
GEMM_SIZES = (4096, 8192, 16384)


def default_catalogue_path() -> Path:
    return Path(__file__).parent / "catalogue.yaml"


def load_catalogue(path: Path | str) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(data, dict) or not isinstance(data.get("skus"), list):
        raise ValueError(f"catalogue {path} has no skus list")
    return data


def match_sku_row(catalogue: dict[str, Any], sku: str) -> dict[str, Any] | None:
    """Best catalogue row whose ``sku`` is a substring of ``sku`` (case-insensitive).

    Prefer the longest key so ``GB200`` wins over ``B200`` on an NVML name that
    contains both.
    """
    needle = sku.lower()
    best: dict[str, Any] | None = None
    best_len = -1
    for row in catalogue["skus"]:
        key = str(row.get("sku") or "")
        if key and key.lower() in needle and len(key) > best_len:
            best = row
            best_len = len(key)
    return best


def dtypes_to_measure(
    row: dict[str, Any] | None,
    requested: tuple[str, ...],
) -> tuple[list[str], list[str]]:
    """Return (measure, skipped) dtype names.

    Skip when the catalogue datasheet peak for that dtype is null (no tensor path).
    bf16 uses the fp16 datasheet peak; it is never skipped for a null-fp16 reason
    separately from fp16.
    """
    measure: list[str] = []
    skipped: list[str] = []
    for dt in requested:
        field_name = DTYPE_TO_FIELD.get(dt)
        if field_name is None:
            skipped.append(dt)
            continue
        if row is not None and row.get(field_name) is None:
            skipped.append(dt)
            continue
        measure.append(dt)
    return measure, skipped


def ratio(measured: float | None, datasheet: float | None) -> float | None:
    if measured is None or datasheet is None or datasheet == 0:
        return None
    return measured / datasheet


def mint_run_id(sku: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = "".join(c if c.isalnum() else "-" for c in sku.lower()).strip("-") or "sku"
    return f"{ts}-peak-cal-{slug}-{secrets.token_hex(2)}"


def any_probe_succeeded(measured: dict[str, float | None]) -> bool:
    return any(isinstance(v, int | float) for v in measured.values())


@dataclass
class CalibrationResult:
    sku: str
    sku_matched: str | None
    datasheet: dict[str, Any]
    measured: dict[str, float | None]
    ratios: dict[str, float]
    dtypes_measured: list[str]
    dtypes_skipped: list[str]
    notes: list[str] = field(default_factory=list)
    run_id: str = ""
    slurm_job_id: str | None = None
    started_utc: str = ""
    finished_utc: str = ""

    def measured_block(self) -> dict[str, Any]:
        return {
            "peak_flops_fp16_per_s": self.measured.get("peak_flops_fp16_per_s"),
            "peak_flops_fp8_per_s": self.measured.get("peak_flops_fp8_per_s"),
            "peak_flops_fp4_per_s": self.measured.get("peak_flops_fp4_per_s"),
            "peak_flops_fp32_per_s": self.measured.get("peak_flops_fp32_per_s"),
            "hbm_bw_bytes_per_s": self.measured.get("hbm_bw_bytes_per_s"),
            "interconnect_bw_bytes_per_s": self.measured.get("interconnect_bw_bytes_per_s"),
            "run_id": self.run_id,
            "ratios": self.ratios,
        }


def _cuda_sync(*devices: int) -> None:
    import torch

    if devices:
        for d in devices:
            torch.cuda.synchronize(d)
    else:
        torch.cuda.synchronize()


def _time_iters(fn, *, warmup: int, iters: int, sync_devices: tuple[int, ...] = ()) -> float:
    """Return average seconds per iteration after warmup (CUDA synced)."""
    for _ in range(warmup):
        fn()
    _cuda_sync(*sync_devices)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _cuda_sync(*sync_devices)
    return (time.perf_counter() - t0) / iters


def _torch_dtype(name: str):
    import torch

    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
        "fp8": getattr(torch, "float8_e4m3fn", None),
        "fp4": None,
    }[name]


def measure_gemm_dtype(
    dtype_name: str, *, sizes: tuple[int, ...] = GEMM_SIZES
) -> tuple[float | None, list[str]]:
    """Best sustained GEMM FLOP/s for ``dtype_name`` on cuda:0.

    Returns ``(peak_or_none, failure_notes)``. Each failed size records dtype, n, and error.
    """
    import torch

    if not torch.cuda.is_available():
        return None, [f"gemm {dtype_name}: CUDA unavailable"]
    if dtype_name == "fp4":
        return None, [f"gemm {dtype_name}: not supported on this path"]
    dt = _torch_dtype(dtype_name)
    if dt is None:
        return None, [f"gemm {dtype_name}: torch dtype unavailable"]
    if dtype_name == "fp8" and not hasattr(torch, "_scaled_mm"):
        # True FP8 GEMM needs _scaled_mm; do not fall back to FP32 matmul
        # (that would be stored under peak_flops_fp8_per_s and mislead).
        return None, [f"gemm {dtype_name}: torch._scaled_mm not available"]
    device = torch.device("cuda:0")
    best = 0.0
    failures: list[str] = []
    for n in sizes:
        try:
            if dtype_name == "fp8":
                a = torch.randn(n, n, device=device, dtype=torch.float16).to(dt)
                b = torch.randn(n, n, device=device, dtype=torch.float16).to(dt)
                scale_a = torch.tensor(1.0, device=device)
                scale_b = torch.tensor(1.0, device=device)

                def run(a=a, b=b, scale_a=scale_a, scale_b=scale_b):
                    torch._scaled_mm(
                        a, b.t(), scale_a=scale_a, scale_b=scale_b, out_dtype=torch.float16
                    )

            else:
                a = torch.randn(n, n, device=device, dtype=dt)
                b = torch.randn(n, n, device=device, dtype=dt)

                def run(a=a, b=b):
                    torch.matmul(a, b)

            # Smaller sizes: more iters; large: fewer.
            iters = 20 if n <= 8192 else 5
            t = _time_iters(run, warmup=3, iters=iters)
            flops = 2.0 * n * n * n / t
            best = max(best, flops)
        except Exception as exc:
            failures.append(f"gemm {dtype_name} n={n}: {type(exc).__name__}: {exc}")
            continue
    if best > 0:
        return best, failures
    if not failures:
        failures.append(f"gemm {dtype_name}: no successful size")
    return None, failures


def measure_hbm_bw(*, bytes_target: int = 2 * 1024**3) -> tuple[float | None, str]:
    """Device-to-device copy bandwidth (bytes/s) on cuda:0.

    Counts read + write traffic (``2 * nbytes / t``), matching how HBM datasheet
    peaks are quoted. Returns ``(bytes/s or None, note)``; allocation / timing
    failures are caught so earlier probes are not discarded.
    """
    import torch

    if not torch.cuda.is_available():
        return None, "hbm copy: CUDA unavailable"
    try:
        device = torch.device("cuda:0")
        # Cap at ~1/4 free memory so we don't OOM the node.
        free, _total = torch.cuda.mem_get_info(device)
        nbytes = min(bytes_target, max(64 * 1024**2, int(free * 0.25)))
        nelem = nbytes // 4
        src = torch.empty(nelem, device=device, dtype=torch.float32)
        dst = torch.empty_like(src)

        def run():
            dst.copy_(src)

        t = _time_iters(run, warmup=5, iters=20)
    except Exception as exc:
        return None, f"hbm copy failed: {type(exc).__name__}: {exc}"
    # copy_ reads nbytes from src and writes nbytes to dst.
    if t <= 0:
        return None, "hbm copy: zero elapsed time"
    return (2.0 * nbytes / t), "device D2D copy_ on cuda:0 (read+write bytes / wall time)"


def measure_interconnect_bw(*, bytes_target: int = 512 * 1024**2) -> tuple[float | None, str]:
    """Bidirectional NVLink-ish bandwidth via overlapping peer D2D copies.

    Distinct src/dst buffers per direction, each issued on its own CUDA stream so
    0→1 and 1→0 can run concurrently (default-stream ``non_blocking`` copies still
    serialize). Returns (bytes/s, note). Allocations are inside the try so an
    occupied peer GPU records a note instead of aborting the whole calibration.
    """
    import torch

    if not torch.cuda.is_available():
        return None, "CUDA unavailable"
    n = torch.cuda.device_count()
    if n < 2:
        return None, f"need >=2 GPUs for interconnect probe; found {n}"

    if not torch.cuda.can_device_access_peer(0, 1):
        return None, "cuda:0 cannot peer-access cuda:1"

    try:
        nelem = bytes_target // 4
        src0 = torch.empty(nelem, device="cuda:0", dtype=torch.float32)
        dst1 = torch.empty(nelem, device="cuda:1", dtype=torch.float32)
        src1 = torch.empty(nelem, device="cuda:1", dtype=torch.float32)
        dst0 = torch.empty(nelem, device="cuda:0", dtype=torch.float32)
        stream0 = torch.cuda.Stream(device=0)
        stream1 = torch.cuda.Stream(device=1)

        def run():
            # Issue both directions on separate streams, then wait for both.
            with torch.cuda.device(0), torch.cuda.stream(stream0):
                dst0.copy_(src1, non_blocking=True)
            with torch.cuda.device(1), torch.cuda.stream(stream1):
                dst1.copy_(src0, non_blocking=True)
            stream0.synchronize()
            stream1.synchronize()

        t = _time_iters(run, warmup=3, iters=10, sync_devices=(0, 1))
    except Exception as exc:
        return None, f"peer D2D copy failed: {type(exc).__name__}: {exc}"
    # Two directional copies of ``bytes_target`` each iteration (bidirectional aggregate).
    bw = (2.0 * bytes_target) / t if t > 0 else None
    return (
        bw,
        "overlapping peer D2D cuda:0↔cuda:1 on dual streams (bidirectional bytes / wall time)",
    )


def detect_sku(override: str | None = None) -> str:
    """Resolve SKU string: override → GITM_GPU_SKU → torch cuda:0 → NVML → unknown.

    Prefer PyTorch's visible ``cuda:0`` so detection matches the device the probes
    time (important when ``CUDA_VISIBLE_DEVICES`` remaps physical GPUs).
    """
    if override:
        return override
    env = (os.environ.get("GITM_GPU_SKU") or "").strip()
    if env:
        return env
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    try:
        from gitm.planner.context import _query_nvml

        name, _count = _query_nvml()
        if name:
            return name
    except Exception:
        pass
    return "unknown"


def _datasheet_peaks(row: dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {k: None for k in DATASHEET_FIELDS}
    return {k: row.get(k) for k in DATASHEET_FIELDS}


def run_calibration(
    *,
    sku: str,
    catalogue: dict[str, Any],
    dtypes: tuple[str, ...] = DEFAULT_DTYPES,
    max_minutes: float = 45.0,
) -> CalibrationResult:
    started = datetime.now(timezone.utc)
    deadline = time.monotonic() + max_minutes * 60.0
    row = match_sku_row(catalogue, sku)
    to_try, skipped = dtypes_to_measure(row, dtypes)
    notes: list[str] = []
    if row is None:
        notes.append(f"no catalogue row matched sku={sku!r}; ratios omitted")
    measured: dict[str, float | None] = {k: None for k in DATASHEET_FIELDS}
    dtypes_measured: list[str] = []

    # Prefer best of fp16/bf16 into peak_flops_fp16_per_s.
    fp16_best: float | None = None
    for dt in to_try:
        if time.monotonic() > deadline:
            notes.append(f"hit --max-minutes budget before dtype {dt}")
            break
        flops, gemm_notes = measure_gemm_dtype(dt)
        notes.extend(gemm_notes)
        if flops is None:
            continue
        dtypes_measured.append(dt)
        field_name = DTYPE_TO_FIELD[dt]
        if dt in ("fp16", "bf16"):
            fp16_best = flops if fp16_best is None else max(fp16_best, flops)
            measured[field_name] = fp16_best
        else:
            measured[field_name] = flops

    if time.monotonic() <= deadline:
        hbm, hbm_note = measure_hbm_bw()
        notes.append(hbm_note)
        if hbm is not None:
            measured["hbm_bw_bytes_per_s"] = hbm
    else:
        notes.append("hit --max-minutes budget before HBM probe")

    if time.monotonic() <= deadline:
        nvl, nvl_note = measure_interconnect_bw()
        notes.append(nvl_note)
        if nvl is not None:
            measured["interconnect_bw_bytes_per_s"] = nvl
    else:
        notes.append("hit --max-minutes budget before interconnect probe")

    sheet = _datasheet_peaks(row)
    ratios: dict[str, float] = {}
    for key in DATASHEET_FIELDS:
        r = ratio(measured.get(key), sheet.get(key) if isinstance(sheet.get(key), int | float) else None)
        if r is not None:
            ratios[key] = r

    finished = datetime.now(timezone.utc)
    return CalibrationResult(
        sku=sku,
        sku_matched=str(row["sku"]) if row else None,
        datasheet=sheet,
        measured=measured,
        ratios=ratios,
        dtypes_measured=dtypes_measured,
        dtypes_skipped=skipped,
        notes=notes,
        run_id=mint_run_id(row["sku"] if row else sku),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        started_utc=started.isoformat(),
        finished_utc=finished.isoformat(),
    )


def write_outputs(result: CalibrationResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = asdict(result)
    (out_dir / "peak_calibration.json").write_text(json.dumps(payload, indent=2) + "\n")
    yaml_body = {"measured": result.measured_block()}
    (out_dir / "peak_calibration.measured.yaml").write_text(
        yaml.safe_dump(yaml_body, sort_keys=False)
    )


def _print_summary(result: CalibrationResult) -> None:
    print(f"sku={result.sku} matched={result.sku_matched} run_id={result.run_id}")
    if result.slurm_job_id:
        print(f"slurm_job_id={result.slurm_job_id}")
    print(f"{'field':<32} {'datasheet':>14} {'measured':>14} {'ratio':>8}")
    for key in DATASHEET_FIELDS:
        sheet = result.datasheet.get(key)
        meas = result.measured.get(key)
        rat = result.ratios.get(key)
        sheet_s = f"{sheet:.3e}" if isinstance(sheet, int | float) else "null"
        meas_s = f"{meas:.3e}" if isinstance(meas, int | float) else "null"
        rat_s = f"{rat:.3f}" if rat is not None else "-"
        print(f"{key:<32} {sheet_s:>14} {meas_s:>14} {rat_s:>8}")
    if result.dtypes_measured:
        print("measured dtypes:", ", ".join(result.dtypes_measured))
    if result.dtypes_skipped:
        print("skipped dtypes:", ", ".join(result.dtypes_skipped))
    for note in result.notes:
        print(f"note: {note}")


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", type=Path, default=Path("."), help="Directory for JSON/YAML artifacts.")
    p.add_argument(
        "--sku",
        default=None,
        help="Override GPU SKU string (else torch cuda:0 / GITM_GPU_SKU / NVML).",
    )
    p.add_argument(
        "--catalogue",
        type=Path,
        default=None,
        help="Path to catalogue.yaml (default: packaged gitm/planner/catalogue.yaml).",
    )
    p.add_argument(
        "--dtypes",
        default=",".join(DEFAULT_DTYPES),
        help="Comma-separated dtypes to sweep (default fp16,bf16,fp8,fp32).",
    )
    p.add_argument(
        "--max-minutes",
        type=float,
        default=45.0,
        help="Soft wall budget for probes (default 45).",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="gitm calibrate-peaks",
        description="Measure GEMM / HBM / NVLink peaks vs the datasheet catalogue row.",
    )
    add_arguments(ap)
    args = ap.parse_args(argv)

    cat_path = args.catalogue or default_catalogue_path()
    if not Path(cat_path).exists():
        print(f"catalogue not found: {cat_path}", file=sys.stderr)
        return 2
    catalogue = load_catalogue(cat_path)
    sku = detect_sku(args.sku)
    dtypes = tuple(d.strip().lower() for d in args.dtypes.split(",") if d.strip())

    try:
        import torch  # noqa: F401
    except ImportError:
        print("gitm calibrate-peaks requires torch", file=sys.stderr)
        return 2

    result = run_calibration(
        sku=sku,
        catalogue=catalogue,
        dtypes=dtypes,
        max_minutes=args.max_minutes,
    )
    write_outputs(result, Path(args.out))
    _print_summary(result)
    print(f"wrote {Path(args.out) / 'peak_calibration.json'}")
    print(f"wrote {Path(args.out) / 'peak_calibration.measured.yaml'}")
    if not any_probe_succeeded(result.measured):
        print(
            "gitm calibrate-peaks: no probe succeeded (empty calibration)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

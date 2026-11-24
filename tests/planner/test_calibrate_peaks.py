"""Unit tests for gitm.planner.calibrate_peaks (no CUDA required)."""

from __future__ import annotations

import json
import types
from pathlib import Path
from unittest import mock

import yaml

from gitm.planner.calibrate_peaks import (
    DATASHEET_FIELDS,
    CalibrationResult,
    any_probe_succeeded,
    default_catalogue_path,
    detect_sku,
    dtypes_to_measure,
    load_catalogue,
    main,
    match_sku_row,
    measure_gemm_dtype,
    ratio,
    run_calibration,
    write_outputs,
)


def test_ratio_math():
    assert ratio(500.0, 1000.0) == 0.5
    assert ratio(None, 1000.0) is None
    assert ratio(500.0, None) is None
    assert ratio(500.0, 0.0) is None


def test_fp8_without_scaled_mm_returns_none():
    """Missing _scaled_mm must not report an FP32 matmul as an FP8 peak."""
    fake_cuda = types.SimpleNamespace(is_available=lambda: True)
    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        float8_e4m3fn=object(),
        float16=object(),
        bfloat16=object(),
        float32=object(),
    )
    assert not hasattr(fake_torch, "_scaled_mm")
    with mock.patch.dict("sys.modules", {"torch": fake_torch}):
        flops, notes = measure_gemm_dtype("fp8")
        assert flops is None
        assert any("_scaled_mm" in n for n in notes)


def test_dtypes_skip_when_datasheet_null():
    row = {
        "peak_flops_fp16_per_s": 1.0e14,
        "peak_flops_fp8_per_s": None,
        "peak_flops_fp4_per_s": None,
        "peak_flops_fp32_per_s": 1.0e13,
    }
    measure, skipped = dtypes_to_measure(row, ("fp16", "bf16", "fp8", "fp4", "fp32"))
    assert measure == ["fp16", "bf16", "fp32"]
    assert skipped == ["fp8", "fp4"]


def test_dtypes_all_when_no_row():
    measure, skipped = dtypes_to_measure(None, ("fp16", "fp8"))
    assert measure == ["fp16", "fp8"]
    assert skipped == []


def test_match_sku_prefers_longest():
    cat = {
        "skus": [
            {"sku": "B200", "peak_flops_fp16_per_s": 1.0},
            {"sku": "GB200", "peak_flops_fp16_per_s": 2.0},
        ]
    }
    row = match_sku_row(cat, "NVIDIA GB200")
    assert row is not None
    assert row["sku"] == "GB200"
    assert match_sku_row(cat, "NVIDIA H200") is None


def test_catalogue_loader_reads_measured_shape():
    """Every SKU has a measured block; populated calibrations are allowed on any row."""
    cat = load_catalogue(default_catalogue_path())
    assert cat["skus"]
    for row in cat["skus"]:
        measured = row.get("measured")
        assert isinstance(measured, dict), row["sku"]
        assert isinstance(measured.get("run_id"), str)
        assert isinstance(measured.get("ratios"), dict)
        for key in DATASHEET_FIELDS:
            assert key in measured
            val = measured[key]
            assert val is None or isinstance(val, int | float), f"{row['sku']}.{key}"
        for ratio_val in measured["ratios"].values():
            assert isinstance(ratio_val, int | float)
        # Populated rows must have a run_id; empty stubs keep "".
        if any(measured[k] is not None for k in DATASHEET_FIELDS):
            assert measured["run_id"]
    # H200 currently has a live fill — sanity-check accounting, not exclusivity.
    h200 = next(r for r in cat["skus"] if r["sku"] == "H200")
    m = h200["measured"]
    assert m["peak_flops_fp16_per_s"] is not None
    assert m["hbm_bw_bytes_per_s"] > 4.0e12
    assert m["ratios"]["hbm_bw_bytes_per_s"] > 0.8


def test_write_outputs_json_schema_keys(tmp_path: Path):
    result = CalibrationResult(
        sku="NVIDIA H200",
        sku_matched="H200",
        datasheet={k: None for k in DATASHEET_FIELDS},
        measured={k: None for k in DATASHEET_FIELDS},
        ratios={},
        dtypes_measured=["fp16"],
        dtypes_skipped=["fp4"],
        notes=["unit test"],
        run_id="test-run-id",
        slurm_job_id="12345",
        started_utc="2026-01-01T00:00:00+00:00",
        finished_utc="2026-01-01T00:01:00+00:00",
    )
    result.measured["peak_flops_fp16_per_s"] = 8.0e14
    result.datasheet["peak_flops_fp16_per_s"] = 9.89e14
    result.ratios["peak_flops_fp16_per_s"] = 8.0e14 / 9.89e14

    write_outputs(result, tmp_path)
    payload = json.loads((tmp_path / "peak_calibration.json").read_text())
    for key in (
        "sku",
        "sku_matched",
        "datasheet",
        "measured",
        "ratios",
        "dtypes_measured",
        "dtypes_skipped",
        "notes",
        "run_id",
        "slurm_job_id",
        "started_utc",
        "finished_utc",
    ):
        assert key in payload
    assert payload["run_id"] == "test-run-id"
    assert payload["slurm_job_id"] == "12345"

    snippet = yaml.safe_load((tmp_path / "peak_calibration.measured.yaml").read_text())
    assert "measured" in snippet
    assert snippet["measured"]["run_id"] == "test-run-id"
    assert "peak_flops_fp16_per_s" in snippet["measured"]["ratios"]


def test_detect_sku_prefers_torch_visible_device(monkeypatch):
    monkeypatch.delenv("GITM_GPU_SKU", raising=False)
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda idx: "NVIDIA H200",
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    with mock.patch.dict("sys.modules", {"torch": fake_torch}):
        with mock.patch("gitm.planner.context._query_nvml", return_value=("NVIDIA A100", 1)):
            assert detect_sku() == "NVIDIA H200"


def test_any_probe_succeeded():
    assert not any_probe_succeeded({k: None for k in DATASHEET_FIELDS})
    assert any_probe_succeeded({"hbm_bw_bytes_per_s": 1.0, "peak_flops_fp16_per_s": None})


def test_dtypes_measured_only_successes():
    cat = {"skus": [{"sku": "H200", "peak_flops_fp16_per_s": 1.0, "peak_flops_fp8_per_s": 2.0,
                     "peak_flops_fp4_per_s": None, "peak_flops_fp32_per_s": 0.5,
                     "hbm_bw_bytes_per_s": 1.0, "interconnect_bw_bytes_per_s": 1.0}]}

    def fake_gemm(dt):
        if dt == "fp16":
            return 1.0e14, []
        return None, [f"gemm {dt} n=4096: RuntimeError: boom"]

    with mock.patch("gitm.planner.calibrate_peaks.measure_gemm_dtype", side_effect=fake_gemm):
        with mock.patch(
            "gitm.planner.calibrate_peaks.measure_hbm_bw",
            return_value=(None, "hbm copy: unsupported or failed"),
        ):
            with mock.patch(
                "gitm.planner.calibrate_peaks.measure_interconnect_bw",
                return_value=(None, "skip"),
            ):
                result = run_calibration(
                    sku="H200",
                    catalogue=cat,
                    dtypes=("fp16", "fp8"),
                    max_minutes=1.0,
                )
    assert result.dtypes_measured == ["fp16"]
    assert any("gemm fp8 n=4096" in n for n in result.notes)


def test_probe_oom_keeps_earlier_measurements(tmp_path: Path):
    """HBM/interconnect OOM must not discard GEMM results or skip write_outputs."""
    cat = {
        "skus": [
            {
                "sku": "H200",
                "peak_flops_fp16_per_s": 1.0e15,
                "peak_flops_fp8_per_s": None,
                "peak_flops_fp4_per_s": None,
                "peak_flops_fp32_per_s": None,
                "hbm_bw_bytes_per_s": 4.8e12,
                "interconnect_bw_bytes_per_s": 9.0e11,
            }
        ]
    }

    with mock.patch(
        "gitm.planner.calibrate_peaks.measure_gemm_dtype",
        return_value=(8.0e14, []),
    ):
        with mock.patch(
            "gitm.planner.calibrate_peaks.measure_hbm_bw",
            return_value=(4.0e12, "device D2D copy_ on cuda:0"),
        ):
            with mock.patch(
                "gitm.planner.calibrate_peaks.measure_interconnect_bw",
                return_value=(None, "peer D2D copy failed: RuntimeError: CUDA out of memory"),
            ):
                result = run_calibration(
                    sku="H200",
                    catalogue=cat,
                    dtypes=("fp16",),
                    max_minutes=1.0,
                )

    assert result.measured["peak_flops_fp16_per_s"] == 8.0e14
    assert result.measured["hbm_bw_bytes_per_s"] == 4.0e12
    assert result.measured["interconnect_bw_bytes_per_s"] is None
    assert any("CUDA out of memory" in n for n in result.notes)
    assert any_probe_succeeded(result.measured)

    write_outputs(result, tmp_path)
    payload = json.loads((tmp_path / "peak_calibration.json").read_text())
    assert payload["measured"]["peak_flops_fp16_per_s"] == 8.0e14
    assert payload["measured"]["hbm_bw_bytes_per_s"] == 4.0e12


def test_measure_hbm_bw_catches_oom():
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        mem_get_info=lambda device: (8 * 1024**3, 80 * 1024**3),
    )

    class _Boom:
        def __call__(self, *args, **kwargs):
            raise RuntimeError("CUDA out of memory")

    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        device=lambda name: name,
        float32="float32",
        empty=_Boom(),
    )
    with mock.patch.dict("sys.modules", {"torch": fake_torch}):
        from gitm.planner.calibrate_peaks import measure_hbm_bw

        bw, note = measure_hbm_bw(bytes_target=64 * 1024**2)
    assert bw is None
    assert "CUDA out of memory" in note


def test_measure_interconnect_bw_catches_oom_on_alloc():
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        can_device_access_peer=lambda a, b: True,
        Stream=lambda **kwargs: object(),
    )

    class _Boom:
        def __call__(self, *args, **kwargs):
            raise RuntimeError("CUDA out of memory")

    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        float32="float32",
        empty=_Boom(),
    )
    with mock.patch.dict("sys.modules", {"torch": fake_torch}):
        from gitm.planner.calibrate_peaks import measure_interconnect_bw

        bw, note = measure_interconnect_bw(bytes_target=64 * 1024**2)
    assert bw is None
    assert "peer D2D copy failed" in note
    assert "CUDA out of memory" in note


def test_main_nonzero_when_empty(tmp_path: Path):
    # CI has no torch; main() imports it before the mocked calibration runs.
    fake_torch = types.SimpleNamespace()
    with mock.patch.dict("sys.modules", {"torch": fake_torch}):
        with mock.patch("gitm.planner.calibrate_peaks.detect_sku", return_value="H200"):
            with mock.patch(
                "gitm.planner.calibrate_peaks.run_calibration",
                return_value=CalibrationResult(
                    sku="H200",
                    sku_matched="H200",
                    datasheet={k: None for k in DATASHEET_FIELDS},
                    measured={k: None for k in DATASHEET_FIELDS},
                    ratios={},
                    dtypes_measured=[],
                    dtypes_skipped=[],
                    notes=["CUDA unavailable"],
                    run_id="empty",
                ),
            ):
                rc = main(["--out", str(tmp_path), "--sku", "H200"])
    assert rc == 1
    assert (tmp_path / "peak_calibration.json").exists()

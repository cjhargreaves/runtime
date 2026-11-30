"""ENG-106: calibration rows, and the two manifests that populate the table."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gitm.telemetry.calibration import (
    CalibrationRow,
    Ceiling,
    ceilings_from_manifest,
    config_hash,
    insert_sql,
    main,
    resolve_config,
    rows_from_file,
    rows_from_manifest,
    rows_from_record,
    vendor_of,
)

MANIFESTS = Path(__file__).parents[2] / "deploy" / "collector" / "calibration"


def record(**over):
    return {
        "run_id": "run-1", "state": "baseline", "node_healthy_for_window": True,
        "baseline_config": {"model": "m", "engine_kwargs": {"max_num_seqs": 256}},
        "driver_version": "595.91.07", "cuda_version": "13.2",
        "gitm.gpu": {"name": "NVIDIA H200", "count": 8},
        "gitm.measurement": {"throughput_tok_s": 434.37},
    } | over


def row(**over):
    return CalibrationRow(**({"run_id": "r", "phase": "decode", "measured_basis": "non_comm",
                              "measured_tok_s": 100.0, "config_hash": "h", "vendor": "nvidia",
                              "chip": "H200", "gpu_count": 8} | over))


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": {"c": 2, "d": 3}}) == config_hash({"b": {"d": 3, "c": 2}, "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


@pytest.mark.parametrize(("chip", "vendor"), [
    ("NVIDIA H200", "nvidia"), ("H200", "nvidia"), ("AMD Instinct MI355X", "amd"), ("MI355X", "amd"),
])
def test_vendor(chip, vendor):
    assert vendor_of(chip) == vendor
    with pytest.raises(ValueError, match="vendor"):
        vendor_of("Gaudi 3")


def test_a_default_left_out_hashes_as_the_default_set():
    # ymlei on #280: #261 sets chunked prefill, prefix caching and the policy to vLLM's
    # defaults; the ENG-95 manifest leaves them out. Same config, so the same hash.
    bare = {"model": "m", "hf_revision": "abc", "engine_kwargs": {"max_num_seqs": 256}}
    full = {"model": "m", "revision": "abc", "engine": "vllm",
            "engine_kwargs": {"max_num_seqs": 256, "enable_chunked_prefill": True,
                              "enable_prefix_caching": True, "scheduling_policy": "fcfs"}}
    assert config_hash(bare) == config_hash(full)
    off = full | {"engine_kwargs": full["engine_kwargs"] | {"enable_chunked_prefill": False}}
    assert config_hash(off) != config_hash(bare)
    assert config_hash(full | {"engine_kwargs": full["engine_kwargs"] | {"scheduling_policy": "priority"}}) \
        != config_hash(bare)


def test_resolving_leaves_an_unknown_engine_alone_and_refuses_two_revisions():
    assert resolve_config({"engine": "other", "engine_kwargs": {}}) == {"engine": "other", "engine_kwargs": {}}
    with pytest.raises(ValueError, match="revision"):
        resolve_config({"revision": "a", "hf_revision": "b"})
    assert resolve_config({"revision": "a", "hf_revision": "a"})["revision"] == "a"


def ceiling_fields(compute=1000.0, hbm=200.0, ceiling=None, binding=None):
    ceiling = min(compute, hbm) if ceiling is None else ceiling
    binding = binding or ("hbm" if hbm < compute else "compute")
    return {"derived_compute_tok_s": compute, "derived_hbm_tok_s": hbm,
            "derived_ceiling_tok_s": ceiling, "binding": binding, "ceiling_method": "m"}


@pytest.mark.parametrize(("measured", "residual"), [(100.0, -0.5), (300.0, 0.5)])
def test_residual_against_the_stored_ceiling(measured, residual):
    assert row(measured_tok_s=measured, **ceiling_fields()).residual == pytest.approx(residual)
    assert row().residual is None
    # ymlei on #280: a step-summed ceiling is below both parts, and the residual uses it.
    mixed = row(measured_tok_s=417.91, **ceiling_fields(2505.45, 2483.11, 1481.97, "mixed"))
    assert mixed.residual == pytest.approx(417.91 / 1481.97 - 1)


@pytest.mark.parametrize("bad", [
    {"derived_ceiling_tok_s": 300.0},          # above the HBM part
    {"binding": "neither"},
    {"binding": None},                          # a ceiling comes whole
    {"ceiling_method": None},
])
def test_a_ceiling_that_does_not_hold_together_is_refused(bad):
    with pytest.raises(ValueError):
        row(**(ceiling_fields() | bad))


def test_a_ceiling_without_an_explicit_value_is_the_lower_part():
    c = Ceiling("h", "decode", 900.0, 800.0, "m", "H200", 8)
    assert (c.ceiling_tok_s, c.binding) == (800.0, "hbm")
    assert Ceiling("h", "decode", 5.0, 5.0, "m", "H200", 8).binding == "tie"
    with pytest.raises(ValueError, match="above"):
        Ceiling("h", "decode", 900.0, 800.0, "m", "H200", 8, ceiling_tok_s=850.0, binding="mixed")


@pytest.mark.parametrize("bad", [{"phase": "warmup"}, {"measured_basis": "wall"},
                                 {"measured_tok_s": 0.0}])
def test_bad_row_refused(bad):
    with pytest.raises(ValueError):
        row(**bad)


def test_record_row():
    [r] = rows_from_record(record())
    assert (r.phase, r.measured_basis, r.measured_tok_s) == ("combined", "engine_decode", 434.37)
    assert (r.vendor, r.gpu_count, r.driver_version, r.runtime_version) == (
        "nvidia", 8, "595.91.07", "13.2")


@pytest.mark.parametrize(("over", "n"), [({"state": "invalid"}, 0),
                                         ({"node_healthy_for_window": False}, 0),
                                         ({"node_healthy_for_window": None}, 1)])
def test_only_usable_runs_give_rows(over, n):
    assert len(rows_from_record(record(**over))) == n


def test_record_without_gpu_refused():
    with pytest.raises(ValueError, match="GPU"):
        rows_from_record(record(**{"gitm.gpu": {}}))


def test_ceiling_attaches_only_to_its_own_config():
    rec = record()
    own = Ceiling(config_hash(rec["baseline_config"]), "combined", 900.0, 800.0, "m", "NVIDIA H200", 8)
    other = Ceiling("0" * 64, "combined", 1.0, 1.0, "m", "NVIDIA H200", 8)
    assert rows_from_record(rec, [other])[0].residual is None
    assert rows_from_record(rec, [own, other])[0].residual == pytest.approx(434.37 / 800 - 1)
    twin = Ceiling(own.config_hash, "combined", 1.0, 1.0, "m", "NVIDIA H200", 8)
    with pytest.raises(ValueError, match="two ceilings"):
        rows_from_record(rec, [own, twin])


@pytest.mark.parametrize(("chip", "count"), [("AMD Instinct MI355X", 8), ("NVIDIA H200", 4)])
def test_ceiling_attaches_only_to_its_own_hardware(chip, count):
    # The config hash leaves the hardware out, so the same settings on other GPUs share it.
    rec = record()
    elsewhere = Ceiling(config_hash(rec["baseline_config"]), "combined", 900.0, 800.0, "m", chip, count)
    assert rows_from_record(rec, [elsewhere])[0].residual is None


def test_ceilings_from_a_manifest():
    got = {c.phase: c for c in ceilings_from_manifest(
        json.loads((MANIFESTS / "eng104_job339.json").read_text(encoding="utf-8")))}
    assert set(got) == {"prefill", "decode"}
    assert (got["decode"].chip, got["decode"].gpu_count, got["decode"].hbm_tok_s) == ("NVIDIA H200", 8, 791.17)
    assert ceilings_from_manifest(json.loads((MANIFESTS / "eng95_series.json").read_text(encoding="utf-8"))) == []


def test_manifest_ceiling_needs_a_method():
    manifest = {"chip": "H200", "gpu_count": 8, "config": {}, "runs": [{"run_id": "r", "phases": [
        {"phase": "decode", "compute_tok_s": 2.0, "hbm_tok_s": 1.0, "measured": {"non_comm": 1.0}}]}]}
    with pytest.raises(ValueError, match="ceiling_method"):
        rows_from_manifest(manifest)


def test_the_two_manifests():
    job339 = {(r.phase, r.measured_basis): r for r in rows_from_file(MANIFESTS / "eng104_job339.json")}
    assert len(job339) == 6
    assert job339["prefill", "activity_union"].residual == pytest.approx(4299.15 / 31992.97 - 1)
    assert job339["decode", "activity_union"].residual == pytest.approx(131.43 / 791.17 - 1)
    series = rows_from_file(MANIFESTS / "eng95_series.json")
    assert len({r.run_id for r in series}) == 11 and len({r.config_hash for r in series}) == 1
    assert all(r.residual is None for r in series)
    assert sum(r.measured_tok_s for r in series) / 11 == pytest.approx(434.63, abs=0.01)
    assert series[0].config_hash != job339["decode", "non_comm"].config_hash


def test_eng105_ceilings_attach_to_the_eng95_series(capsys):
    eng105 = json.loads((MANIFESTS / "eng105_slot1.json").read_text(encoding="utf-8"))
    [own] = rows_from_manifest(eng105)
    assert (own.measured_basis, own.binding) == ("engine_iteration", "mixed")
    assert own.residual == pytest.approx(417.91 / 1481.97 - 1)

    [ceiling] = ceilings_from_manifest(eng105)
    series = rows_from_file(MANIFESTS / "eng95_series.json", [ceiling])
    assert {r.config_hash for r in series} == {own.config_hash}
    assert all(r.derived_ceiling_tok_s == 1481.97 and r.binding == "mixed" for r in series)
    assert series[0].residual == pytest.approx(434.37 / 1481.97 - 1)

    assert main(["rows", "--ceilings", str(MANIFESTS / "eng105_slot1.json"),
                 str(MANIFESTS / "eng95_series.json")]) == 0
    assert capsys.readouterr().out.count("1481.97, 'mixed'") == 11


def test_insert_is_an_upsert_and_quotes():
    sql = insert_sql(row(run_id="it's"))
    assert "'it''s'" in sql
    assert "ON CONFLICT (run_id, phase, measured_basis) DO UPDATE SET" in sql
    assert "residual" not in sql  # the table generates it


def test_cli_reads_measured_at_from_inputs(tmp_path, capsys):
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record()), encoding="utf-8")
    assert rows_from_file(path)[0].measured_at is None
    (tmp_path / "inputs.json").write_text('{"finished_at": "2026-10-29T00:00:00Z"}', encoding="utf-8")
    assert rows_from_file(path)[0].measured_at == "2026-10-29T00:00:00Z"
    assert main(["rows", str(path), str(MANIFESTS / "eng104_job339.json")]) == 0
    assert capsys.readouterr().out.count("INSERT INTO calibration_records") == 7


def test_cli_attaches_ceilings_to_records(tmp_path, capsys):
    rec = record()
    manifest = {"chip": "NVIDIA H200", "gpu_count": 8, "ceiling_method": "m", "config": rec["baseline_config"],
                "runs": [{"run_id": "c", "phases": [{"phase": "combined", "compute_tok_s": 900.0,
                                                     "hbm_tok_s": 800.0, "measured": {"non_comm": 1.0}}]}]}
    (tmp_path / "ceilings.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "record.json").write_text(json.dumps(rec), encoding="utf-8")
    assert main(["rows", str(tmp_path / "record.json")]) == 0
    assert "NULL, NULL, NULL, NULL, NULL" in capsys.readouterr().out
    assert main(["rows", "--ceilings", str(tmp_path / "ceilings.json"), str(tmp_path / "record.json")]) == 0
    assert "900.0, 800.0, 800.0, 'hbm', 'm'" in capsys.readouterr().out


def test_a_collector_only_record_points_to_gap_rows(tmp_path, capsys):
    # The ENG-238 harness writes no gitm.measurement: its rate is in the collector windows.
    rec = {k: v for k, v in record().items() if k != "gitm.measurement"} | {"measured_by": "collector"}
    with pytest.raises(ValueError, match="gitm.telemetry.gap") as e:
        rows_from_record(rec)
    assert "measured_by: collector" in str(e.value)
    path = tmp_path / "record.json"
    path.write_text(json.dumps(rec), encoding="utf-8")
    assert main(["rows", str(path)]) == 2
    out = capsys.readouterr()
    assert not out.out and "gap" in out.err and "Traceback" not in out.err

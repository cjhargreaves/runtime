"""The offline gap stage (ENG-73): the config in, ENG-238's analysis out, as a stage result.

No database: the collector read is passed in, and returns a snapshot in the shape
:func:`gitm.telemetry.gap.snapshot_sql` selects.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gitm.offline import config, gap, pipeline
from gitm.offline.pipeline import PipelineConfig
from gitm.offline.stages import BLOCKED, FAILED, OK, SKIPPED
from gitm.telemetry.calibration import config_hash

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "traffic"
MOONCAKE = FIXTURES / "mooncake_slice.jsonl"

W1, W2 = "00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002"
TARGET = {"engine": "vllm", "version": "0.31.0", "model": "Qwen/Qwen3.8-27B",
          "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "chip": "NVIDIA H200"}
TELEMETRY = {"collector": "postgresql://collector@gm1/collector", "node": "gitmachine-2",
             "window": "2026-11-18T10:00:00Z/PT1H"}


def _window(wid, start, **over):
    return {"window_id": wid, "host_name": "gitmachine-2", "model_name": TARGET["model"],
            "engine_name": "vllm", "engine_version": "0.31.0", "window_start": start,
            "seconds": 100.0, "ticks_expected": 100, "ticks_taken": 100, "scrape_failures": 0} | over


def _metric(wid, key, value, device=None, n=1, **attrs):
    return {"window_id": wid, "key": key, "device_id": device, "attributes": attrs,
            "value": value, "sample_count": None, "n": n}


def snapshot(**window_over):
    rows = []
    for wid in (W1, W2):
        rows += [_metric(wid, "gen_ai.client.token.usage", 60_000.0, token_type="prompt"),
                 _metric(wid, "gen_ai.client.token.usage", 30_000.0, token_type="generation"),
                 _metric(wid, "vllm.prefix_cache_hits", 10_000.0),
                 _metric(wid, "gen_ai.server.request.count", 120.0)]
    return {"run_id": None, "selected_by": "time",
            "windows": [_window(W1, "2026-11-18T10:00:00+00:00", **window_over),
                        _window(W2, "2026-11-18T10:01:40+00:00", **window_over)],
            "metrics": rows,
            "busy": [{"window_id": w, "n": 100, "busy_n": 100} for w in (W1, W2)]}


def manifest(tmp_path, target=None, chip="NVIDIA H200"):
    """A manifest derived for exactly this target: its config is the stage's own."""
    cfg = config.parse({"target": target or TARGET, "traffic": {"trace": f"mooncake:{MOONCAKE}"}})
    doc = {"chip": chip, "gpu_count": 1, "ceiling_method": "planner test",
           "config": gap.baseline_config(cfg.target),
           "runs": [{"run_id": "planner", "phases": [
               {"phase": "prefill", "compute_tok_s": 2000.0, "hbm_tok_s": 8000.0},
               {"phase": "decode", "compute_tok_s": 9000.0, "hbm_tok_s": 600.0}]}]}
    path = tmp_path / "ceilings.json"
    path.write_text(json.dumps(doc))
    return str(path)


def _cfg(**over):
    doc = {"target": dict(TARGET), "telemetry": dict(TELEMETRY),
           "traffic": {"trace": f"mooncake:{MOONCAKE}"}} | over
    return config.parse(doc)


class Fetch:
    def __init__(self, snap):
        self.snap, self.calls = snap, []

    def __call__(self, url, sql):
        self.calls.append((url, sql))
        return self.snap


def test_the_gap_page_is_written(tmp_path):
    fetch = Fetch(snapshot())
    r = gap.run(_cfg(gap={"ceilings": [manifest(tmp_path)]}), "run1", tmp_path, fetch=fetch)
    assert r.status == OK, r.note
    assert r.outputs["gap"] == pytest.approx(0.25) and r.outputs["dominant"] == "decode"
    assert Path(r.outputs["page"]).read_text().strip()
    assert json.loads(Path(r.outputs["json"]).read_text())["run_id"] == "run1"
    assert json.loads(Path(r.outputs["telemetry"]).read_text()) == fetch.snap
    url, sql = fetch.calls[0]
    # The windows are the node's, inside the configured hour.
    assert url == TELEMETRY["collector"]
    assert "'gitmachine-2'" in sql and "2026-11-18T10:00:00+00:00" in sql
    assert "2026-11-18T11:00:00+00:00" in sql


def test_sglang_is_blocked_on_its_metric_names(tmp_path):
    r = gap.run(_cfg(target={**TARGET, "engine": "sglang", "version": "0.5.23"}),
                "run1", tmp_path, fetch=Fetch(snapshot()))
    assert (r.status, r.owner, r.issue) == (BLOCKED, "Nicholas", "ENG-244")


def test_a_trace_only_config_is_skipped(tmp_path):
    cfg = config.parse({"target": TARGET, "traffic": {"trace": f"mooncake:{MOONCAKE}"}})
    assert gap.run(cfg, "run1", tmp_path, fetch=Fetch(snapshot())).status == SKIPPED


def test_no_manifest_is_blocked_without_reading_the_collector(tmp_path):
    fetch = Fetch(snapshot())
    r = gap.run(_cfg(), "run1", tmp_path, fetch=fetch)
    assert (r.status, r.owner, r.issue) == (BLOCKED, "Nicholas", "ENG-238")
    assert "Qwen/Qwen3.8-27B" in r.note and fetch.calls == []


@pytest.mark.parametrize("target, chip", [
    ({**TARGET, "launch_args": {"max_num_seqs": 64}}, "NVIDIA H200"),  # another config
    (TARGET, "NVIDIA H100 80GB HBM3"),                                  # another chip
])
def test_a_manifest_for_something_else_is_blocked(tmp_path, target, chip):
    r = gap.run(_cfg(gap={"ceilings": [manifest(tmp_path, target, chip)]}), "run1", tmp_path,
                fetch=Fetch(snapshot()))
    assert (r.status, r.issue) == (BLOCKED, "ENG-238")
    assert "no prefill ceiling" in r.note


def test_the_checked_in_manifest_matches_the_run_it_was_derived_for():
    """Against the real file, not one built from baseline_config: its config has a
    traffic field, so the offline config has to carry it too."""
    root = Path(__file__).resolve().parents[2]
    m = json.loads((root / "deploy/collector/calibration/eng238_qwen3_8b_512x32.json").read_text())
    c = m["config"]
    kwargs = {k: v for k, v in c["engine_kwargs"].items() if k != "tensor_parallel_size"}
    cfg = _cfg(target={"engine": c["engine"], "version": c["engine_version"], "model": c["model"],
                       "revision": c["hf_revision"], "chip": m["chip"], "launch_args": kwargs},
               gap={"ceiling_traffic": c["traffic"]})
    assert config_hash(gap.record(cfg, "run1")["baseline_config"]) == config_hash(c)
    cfg.gap.ceiling_traffic = None
    assert config_hash(gap.record(cfg, "run1")["baseline_config"]) != config_hash(c)


def test_windows_from_another_endpoint_fail_the_stage(tmp_path):
    cfg = _cfg(gap={"ceilings": [manifest(tmp_path)]})
    doc = pipeline.run(PipelineConfig(config=cfg, no_search=True, scratch=str(tmp_path)),
                       fetch_telemetry=Fetch(snapshot(model_name="Qwen/Qwen3-8B")))
    stage = json.loads(Path(doc["stages"][1]["file"]).read_text())
    assert stage["status"] == FAILED and "different endpoint" in stage["note"]


def test_the_pipeline_runs_the_gap_stage(tmp_path):
    cfg = _cfg(gap={"ceilings": [manifest(tmp_path)]})
    doc = pipeline.run(PipelineConfig(config=cfg, no_search=True, scratch=str(tmp_path)),
                       fetch_telemetry=Fetch(snapshot()))
    assert doc["stages"][1]["stage"] == "gap" and doc["stages"][1]["status"] == OK


@pytest.mark.parametrize("over, match", [
    ({"telemetry": {**TELEMETRY, "window": "2026-11-18T10:00/PT1H"}}, "no time zone"),
    ({"telemetry": {**TELEMETRY, "window": "2026-11-18T10:00Z"}}, "start/end"),
    ({"telemetry": {**TELEMETRY, "window": "2026-11-18T10:00Z/2026-11-18T09:00Z"}}, "ends before"),
    ({"telemetry": {k: v for k, v in TELEMETRY.items() if k != "node"}}, "telemetry.node"),
    ({"target": {k: v for k, v in TARGET.items() if k != "chip"}}, "target.chip"),
])
def test_a_telemetry_section_it_cannot_use_is_refused(over, match):
    with pytest.raises(config.ConfigError, match=match):
        _cfg(**over)


def test_a_window_may_end_at_a_time():
    start, end = config.parse_window("2026-11-18T10:00:00+05:30/2026-11-18T11:30:00+05:30")
    assert (end - start).total_seconds() == 5400 and start.utcoffset().total_seconds() == 0

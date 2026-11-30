"""ENG-214/238: the planner writes the per-phase ceilings the gap page reads."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from gitm.planner.phase_manifest import build_manifest, decode_steps, main, prefill_steps
from gitm.telemetry.calibration import ceilings_from_manifest, config_hash
from gitm.telemetry.gap import analyze

ROOT = Path(__file__).resolve().parents[2]
CAL = ROOT / "deploy" / "collector" / "calibration"
HF = json.loads((CAL / "hf" / "qwen3-8b-b968826d.config.json").read_text(encoding="utf-8"))
REV = "b968826d9c46dd6066d109eabc6255188de91218"
KW = {"tensor_parallel_size": 1, "max_num_seqs": 1, "max_num_batched_tokens": 4096}


def manifest(prompt=512, output=32, **over):
    args = dict(model="Qwen/Qwen3-8B", revision=REV, chip="NVIDIA H200", engine_version="0.31.0",
                engine_kwargs=KW, prompt_tokens=prompt, output_tokens=output) | over
    return build_manifest(HF, **args)


def phases(m):
    return {p["phase"]: p for p in m["runs"][0]["phases"]}


def test_steps_follow_the_workload():
    assert [(s.prefill_tokens, s.prefill_context) for s in prefill_steps(5000, 2048)] == [
        (2048, 0), (2048, 2048), (904, 4096)]
    # The first output token comes from the prefill step.
    assert [s.kv_cache_len for s in decode_steps(512, 4)] == [513, 514, 515]


def test_decode_is_hbm_bound_and_prefill_compute_side():
    p = phases(manifest())
    dec, pre = p["decode"], p["prefill"]
    assert dec["binding"] == "hbm" and dec["steps"] == 31 and dec["tokens"] == 32
    # ~15.1 GB of bf16 weights per step at the measured 4.275 TB/s, 32 tokens per 31 steps.
    assert dec["ceiling_tok_s"] == pytest.approx(32 / 31 / (15.15e9 / 4.275e12), rel=0.02)
    assert pre["binding"] in ("compute", "mixed")
    assert pre["ceiling_tok_s"] <= min(pre["compute_tok_s"], pre["hbm_tok_s"]) * (1 + 1e-9)
    assert pre["ceiling_tok_s"] > 0.9 * pre["compute_tok_s"]


def test_vendor_peaks_raise_the_ceiling():
    m, v = phases(manifest()), phases(manifest(peaks="vendor"))
    assert v["decode"]["ceiling_tok_s"] == pytest.approx(m["decode"]["ceiling_tok_s"] * 4.8 / 4.275, rel=1e-6)
    assert "vendor datasheet" in manifest(peaks="vendor")["ceiling_method"]


def _at_the_ceiling(m, requests=100):
    """Collector rows for a run that ran exactly at the manifest's ceilings."""
    p = phases(m)
    t = requests * sum(x["tokens"] / x["ceiling_tok_s"] for x in p.values())
    w = "00000000-0000-0000-0000-000000000001"
    return {"run_id": "r", "selected_by": "run_id",
            "windows": [{"window_id": w, "host_name": "gitmachine-1", "model_name": "Qwen/Qwen3-8B",
                         "engine_name": "vllm", "engine_version": "0.31.0",
                         "window_start": "2026-11-24T00:00:00+00:00", "seconds": t,
                         "ticks_expected": 10, "ticks_taken": 10, "scrape_failures": 0}],
            "metrics": [
                {"window_id": w, "key": "gen_ai.client.token.usage", "value": requests * p["prefill"]["tokens"],
                 "attributes": {"token_type": "prompt"}},
                {"window_id": w, "key": "gen_ai.client.token.usage", "value": requests * p["decode"]["tokens"],
                 "attributes": {"token_type": "generation"}},
                {"window_id": w, "key": "vllm.prefix_cache_hits", "value": 0},
            ],
            "busy": []}


def _record(m, chip="NVIDIA H200", count=1):
    return {"run_id": "r", "state": "baseline", "baseline_config": m["config"],
            "gitm.gpu": {"name": chip, "count": count}}


@pytest.mark.parametrize("shape", [(512, 32), (2048, 128)])
def test_a_run_at_the_ceiling_has_no_gap(shape):
    m = manifest(*shape)
    a = analyze(_record(m), _at_the_ceiling(m), ceilings_from_manifest(m))
    assert a.ceiling_time == pytest.approx(1.0)
    assert a.gap == pytest.approx(0.0, abs=1e-9)
    assert a.dominant.phase == "decode" and a.dominant.binding == "hbm"


@pytest.mark.parametrize("chip,count", [("NVIDIA H200", 2), ("AMD Instinct MI355X", 1),
                                        ("NVIDIA H100 80GB HBM3", 1)])
def test_the_same_config_on_other_hardware_gets_no_ceiling(chip, count):
    m = manifest()
    with pytest.raises(LookupError, match="no prefill ceiling"):
        analyze(_record(m, chip, count), _at_the_ceiling(m), ceilings_from_manifest(m))


def test_a_different_shape_does_not_borrow_a_ceiling():
    with pytest.raises(LookupError):
        analyze(_record(manifest(2048, 128)), _at_the_ceiling(manifest()), ceilings_from_manifest(manifest()))


@pytest.mark.parametrize("over,match", [
    ({"engine_kwargs": KW | {"tensor_parallel_size": 2}}, "unsharded"),
    ({"engine_kwargs": KW | {"max_num_seqs": 8}}, "one request at a time"),
    ({"chip": "Some Accelerator 9000"}, "no catalogue row"),
    ({"output_tokens": 1}, "at least 2 output tokens"),
    ({"engine_kwargs": KW | {"speculative_config": {"method": "ngram", "num_speculative_tokens": 4}}},
     "speculative_config"),
    ({"engine_kwargs": KW | {"num_scheduler_steps": 8}}, "num_scheduler_steps"),
    ({"engine_kwargs": KW | {"enable_expert_parallel": True}}, "enable_expert_parallel"),
])
def test_refusals(over, match):
    with pytest.raises((ValueError, LookupError), match=match):
        manifest(**over)


@pytest.mark.parametrize("kw,match", [
    ({"dtype": "float32"}, "dtype='float32'"),
    ({"dtype": "half"}, "dtype='half'"),
    ({"quantization": "fp8"}, "quantization='fp8'"),
    ({"kv_cache_dtype": "fp8_e4m3"}, "kv_cache_dtype='fp8_e4m3'"),
])
def test_precision_overrides_are_refused(kw, match):
    # Qwen3-8B is BF16: an FP32 run moves twice the bytes on other peaks, and FP8 weights
    # or KV move half. A manifest for any of them would price work the run didn't do.
    with pytest.raises(ValueError, match="change the precision") as e:
        manifest(engine_kwargs=KW | kw)
    assert match in str(e.value)


@pytest.mark.parametrize("kw", [{"dtype": "auto"}, {"dtype": "bfloat16"}, {"dtype": "BF16"},
                                {"kv_cache_dtype": "auto"}, {"quantization": None}])
def test_the_checkpoints_own_precision_is_allowed(kw):
    assert phases(manifest(engine_kwargs=KW | kw)) == phases(manifest())


def test_an_fp32_checkpoint_is_refused():
    # FP32 passes the precision check (no override), but the dense graph would price
    # four-byte weights against the FP16 compute peak: a prefill ceiling for other math.
    with pytest.raises(ValueError, match="FP32"):
        build_manifest(HF | {"torch_dtype": "float32"}, model="Qwen/Qwen3-8B", revision=REV,
                       chip="NVIDIA H200", engine_version="0.31.0", engine_kwargs=KW,
                       prompt_tokens=512, output_tokens=32)


def _close(a, b):
    """Equal, floats to 1e-9: the last digits of a summed step time vary by machine."""
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, int | float) and isinstance(b, int | float) and a == pytest.approx(b, rel=1e-9)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(_close, a, b))
    return a == b


def test_the_checked_in_manifests_are_the_commands_output():
    for prompt, output in ((512, 32), (2048, 128)):
        path = CAL / f"eng238_qwen3_8b_{prompt}x{output}.json"
        assert _close(json.loads(path.read_text(encoding="utf-8")), manifest(prompt, output)), path
    assert not _close(manifest(512, 32), manifest(512, 33))


def test_cli(tmp_path):
    out = tmp_path / "m.json"
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(HF), encoding="utf-8")
    assert main(["--hf-config", str(cfg), "--model", "Qwen/Qwen3-8B", "--revision", REV,
                 "--chip", "NVIDIA H200", "--engine-version", "0.31.0", "--prompt-tokens", "512",
                 "--output-tokens", "32", "-o", str(out)]) == 0
    assert _close(json.loads(out.read_text(encoding="utf-8")), manifest())
    assert main(["--hf-config", str(cfg), "--model", "m", "--revision", REV, "--chip", "x",
                 "--engine-version", "0.31.0", "--prompt-tokens", "1", "--output-tokens", "2"]) == 2


def _harness(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    path = ROOT / "deploy" / "h200" / "experiments" / "eng238_run.py"
    spec = importlib.util.spec_from_file_location("eng238_run_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("prompt,output", [(512, 32), (2048, 128)])
def test_the_harness_records_the_manifests_config(monkeypatch, prompt, output):
    mod = _harness(monkeypatch, PROMPT_TOKENS=str(prompt), OUTPUT_TOKENS=str(output))
    assert config_hash(mod.baseline_config(REV, "0.31.0")) == config_hash(manifest(prompt, output)["config"])
    # A different served version is a different config: no ceiling, by design.
    assert config_hash(mod.baseline_config(REV, "0.31.1")) != config_hash(manifest(prompt, output)["config"])


def test_the_harness_clock_keeps_microseconds(monkeypatch):
    # A window closed in the same millisecond as finished_at must not look later than it.
    from datetime import datetime
    stamp = _harness(monkeypatch).now()
    assert len(stamp.split(".")[1].split("+")[0]) == 6
    assert datetime.fromisoformat(stamp).tzinfo is not None


def test_a_nonpositive_chunk_is_refused_not_looped_on():
    with pytest.raises(ValueError, match="max_num_batched_tokens must be positive"):
        prefill_steps(512, 0)
    with pytest.raises(ValueError, match="max_num_batched_tokens must be positive"):
        manifest(engine_kwargs=KW | {"max_num_batched_tokens": -1})


class _Proc:
    returncode = 0

    def poll(self):
        return None


@pytest.mark.parametrize("mode", ["start", "wait"])
def test_the_harness_span_holds_the_first_and_last_requests_windows(monkeypatch, tmp_path, mode):
    """gap.py takes whole windows inside started_at..finished_at, so the span must open before
    the window holding the first request and close after the one holding the last."""
    mod = _harness(monkeypatch, OUT=str(tmp_path), COLLECTOR=mode, TRAFFIC_S="0")
    clock, events = iter(range(1000)), []

    def tick(label):
        t = next(clock)
        events.append((label, t))
        return t

    monkeypatch.setattr(mod, "now", lambda: f"2026-11-25T00:00:{tick('now'):02d}+00:00")
    monkeypatch.setattr(mod, "get", lambda path, timeout=10: b'{"version": "0.31.0"}')
    monkeypatch.setattr(mod.time, "sleep", lambda s: events.append(("sleep", s)))
    monkeypatch.setattr(mod, "start_collector", lambda: (tick("collector_start"), _Proc())[1])
    monkeypatch.setattr(mod, "stop_collector", lambda proc: tick("collector_stop"))
    monkeypatch.setattr(mod, "collector_stats", lambda path: {"rows_written": 1, "write_errors": 0})
    if mode == "wait":
        (tmp_path / "collector_attached").touch()
    assert mod.run(_Proc(), [], "r", REV, "NVIDIA H200", 1, "d", []) == 0
    inputs = json.loads((tmp_path / "inputs.json").read_text())
    stamp = {v: int(v[-8:-6]) for v in (inputs["started_at"], inputs["finished_at"],
                                        inputs["traffic_started_at"], inputs["traffic_finished_at"])}
    start, end = stamp[inputs["started_at"]], stamp[inputs["finished_at"]]
    assert start < stamp[inputs["traffic_started_at"]] and end > stamp[inputs["traffic_finished_at"]]
    if mode == "start":
        assert start < dict(events)["collector_start"] and end > dict(events)["collector_stop"]
    else:
        # A full window of lead-in and settle around the traffic.
        assert [s for label, s in events if label == "sleep"].count(mod.COLLECTOR_WINDOW_S + 5) == 2


def test_plain_step_options_are_allowed():
    for kw in ({"speculative_config": None}, {"num_scheduler_steps": 1},
               {"enable_expert_parallel": False}, {"pipeline_parallel_size": 1}):
        manifest(engine_kwargs=KW | kw)


def test_the_harness_waits_for_the_collectors_first_sample(monkeypatch, tmp_path):
    mod = _harness(monkeypatch, OUT=str(tmp_path))
    log = tmp_path / "collector.log"
    log.write_text("gitm-collector: mode serve: scraping http://localhost:8000/metrics ...\n")
    assert not mod.first_sample_taken(log)
    log.write_text(log.read_text() + "collector: stats ticks=2 scrape_failures=2 rows_written=0\n")
    assert not mod.first_sample_taken(log)
    log.write_text(log.read_text() + "collector: stats ticks=3 scrape_failures=2 rows_written=0\n")
    assert mod.first_sample_taken(log)


@pytest.mark.parametrize("bad_shape,collector_ok", [(True, True), (False, False)])
def test_a_failed_run_is_marked_invalid(monkeypatch, tmp_path, bad_shape, collector_ok):
    mod = _harness(monkeypatch, OUT=str(tmp_path), COLLECTOR="start", TRAFFIC_S="0.01")
    monkeypatch.setattr(mod, "get", lambda path, timeout=10: b'{"version": "0.31.0"}')
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    monkeypatch.setattr(mod, "start_collector", lambda: _Proc())
    monkeypatch.setattr(mod, "stop_collector", lambda proc: None)
    monkeypatch.setattr(mod, "collector_stats", lambda path: {"rows_written": 1,
                                                              "write_errors": 0 if collector_ok else 4})
    usage = {"prompt_tokens": mod.PROMPT_TOKENS, "completion_tokens": mod.OUTPUT_TOKENS - bad_shape}
    monkeypatch.setattr(mod, "post", lambda path, body, timeout=300: {"usage": usage})
    assert mod.run(_Proc(), [], "r", REV, "NVIDIA H200", 1, "d", []) == (2 if bad_shape else 3)
    rec = json.loads((tmp_path / "record.json").read_text())
    assert rec["state"] == "invalid"
    assert ("wrong token counts" if bad_shape else "collector failed") in " ".join(rec["invalid_reasons"])

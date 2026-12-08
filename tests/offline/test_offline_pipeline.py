"""The offline pipeline (ENG-73): one config, six stages, each written, blocked ones named.

No engine is built here. The search stage takes ``optimize`` as a parameter, and
these tests pass a fake that checks what the real loop would have been handed.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
import yaml

from gitm.offline import config, pipeline, search, traffic
from gitm.offline.config import ConfigError
from gitm.offline.pipeline import ORDER, PENDING, PipelineConfig
from gitm.offline.stages import BLOCKED, FAILED, OK, SKIPPED, StageResult
from gitm.traffic.adapters import read_mooncake
from gitm.traffic.schema import CanonicalRequest, Trace, TraceMeta

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "traffic"
MOONCAKE = FIXTURES / "mooncake_slice.jsonl"
BURSTGPT = FIXTURES / "burstgpt_slice.csv"
EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "offline"

REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
VLLM_TARGET = {"engine": "vllm", "version": "0.31.0", "model": "Qwen/Qwen3.8-27B",
               "revision": REVISION}


def _doc(**over) -> dict:
    doc = {"target": dict(VLLM_TARGET), "traffic": {"trace": f"mooncake:{MOONCAKE}"}}
    doc.update(over)
    return doc


def _cfg(**over) -> config.OfflineConfig:
    return config.parse(_doc(**over))


def _pc(tmp_path, *, no_search=False, **over) -> PipelineConfig:
    return PipelineConfig(config=_cfg(**over), no_search=no_search, scratch=str(tmp_path))


def _installed(version="0.31.0"):
    return lambda: version


def _trace(requests: list[CanonicalRequest], **meta) -> Trace:
    n = len(requests)
    return Trace(TraceMeta(source="t", path="p", sha256="0", rows_read=n, rows_emitted=n,
                           **meta), requests)


def _statuses(doc: dict) -> dict[str, str]:
    return {s["stage"]: s["status"] for s in doc["stages"]}


class FakeOptimize:
    """Stands in for gitm.api.optimize: records what it saw, writes a loop run dir."""

    def __init__(self, root: Path, results: list[dict] | None = None):
        self.root = root
        self.results = results if results is not None else [
            {"intervention_name": "mbt4096", "knob": "max_num_batched_tokens", "value": 4096,
             "delta": 0.031, "via": "restart", "kept": True, "threshold": 0.01,
             "candidate_config": {"max_num_batched_tokens": 4096}},
            {"intervention_name": "seqs64", "knob": "max_num_seqs", "value": 64,
             "delta": -0.02, "via": "restart", "kept": False},
        ]
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append({"kwargs": kwargs,
                           "traffic": os.environ.get("GITM_VLLM_TRAFFIC"),
                           "prompts": os.environ.get("GITM_VLLM_PROMPTS")})
        loop_dir = self.root / "loop-run"
        loop_dir.mkdir(parents=True, exist_ok=True)
        (loop_dir / "verification.json").write_text(json.dumps({"results": self.results}))
        kept = sum(1 for r in self.results if r.get("kept"))
        return {"run_dir": str(loop_dir),
                "summary": {"run_id": "loop1", "n_measured": len(self.results),
                            "n_kept": kept, "report_path": str(loop_dir / "report.md"),
                            "final_check": {"delta": 0.03}, "engine_lost": None}}


# --- traffic stage ---------------------------------------------------------


def test_trace_round_trips_with_its_prefix_chain(tmp_path):
    src = read_mooncake(MOONCAKE)
    out = tmp_path / "trace.jsonl"
    assert traffic.write_mooncake(src, out) == len(src)
    back = read_mooncake(out)
    assert [r.prefix_blocks for r in back.requests] == [r.prefix_blocks for r in src.requests]
    assert back.input_tokens == src.input_tokens
    assert back.output_tokens == src.output_tokens
    # Arrivals to the millisecond: ENG-236 found 1 s is enough to keep the ranking.
    assert all(abs(a - b) < 1e-3 for a, b in zip(back.arrivals, src.arrivals, strict=True))


def test_a_request_with_no_output_length_is_refused(tmp_path):
    t = _trace([CanonicalRequest(arrival_s=0.0, input_tokens=10, output_tokens=None)])
    with pytest.raises(ValueError, match="no output length"):
        traffic.write_mooncake(t, tmp_path / "t.jsonl")


def test_blocks_of_another_size_are_refused(tmp_path):
    # The reader on the other side expands every id to 512 tokens.
    t = _trace([CanonicalRequest(arrival_s=0.0, input_tokens=64, output_tokens=4,
                                 prefix_blocks=(1, 2))],
               has_prefix_identity=True, prefix_block_tokens=32)
    with pytest.raises(ValueError, match="32 tokens"):
        traffic.write_mooncake(t, tmp_path / "t.jsonl")


def test_the_stage_writes_a_copy_and_points_search_at_it(tmp_path):
    r = traffic.run(f"mooncake:{MOONCAKE}", tmp_path)
    assert r.status == OK
    assert r.outputs["traffic_spec"] == f"mooncake:{tmp_path / 'traffic' / 'trace.jsonl'}"
    assert r.outputs["requests"] == r.outputs["rows"] > 0
    assert r.outputs["has_prefix_identity"] is True
    assert r.note is None


def test_a_trace_without_prefix_identity_says_so(tmp_path):
    r = traffic.run(f"burstgpt:{BURSTGPT}", tmp_path)
    assert r.status == OK
    assert r.outputs["has_prefix_identity"] is False
    assert "prefix" in r.note


def test_telemetry_traffic_is_blocked_on_its_owner(tmp_path):
    r = traffic.run("telemetry:host=gm2", tmp_path)
    assert (r.status, r.owner, r.issue) == (BLOCKED, "Abhiram", "ENG-236")


def test_an_unknown_source_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="expected <source>:<path>"):
        traffic.run("sharegpt:x.json", tmp_path)


# --- stage contract --------------------------------------------------------


def test_a_blocked_stage_must_name_who_unblocks_it():
    with pytest.raises(ValueError, match="owner and an issue"):
        StageResult("gap", BLOCKED, note="not built")


def test_every_pending_stage_names_an_owner_and_issue():
    for stage, (owner, issue, note) in PENDING.items():
        assert stage in ORDER and owner and issue.startswith("ENG-") and note


# --- search stage ----------------------------------------------------------


def test_search_sets_traffic_for_the_call_and_puts_it_back(tmp_path, monkeypatch):
    monkeypatch.setenv("GITM_VLLM_TRAFFIC", "mooncake:/somewhere/else.jsonl")
    monkeypatch.delenv("GITM_VLLM_PROMPTS", raising=False)
    fake = FakeOptimize(tmp_path)
    cfg = search.SearchConfig(budget="1h", requests=300,
                              skip_levers=("speculative*",))
    r = search.run("mooncake:/run/trace.jsonl", cfg, optimize=fake)
    assert fake.calls[0]["traffic"] == "mooncake:/run/trace.jsonl"
    assert fake.calls[0]["prompts"] == "300"
    assert fake.calls[0]["kwargs"]["workload"] == "vllm-decode"
    assert fake.calls[0]["kwargs"]["use_history"] is False
    assert os.environ["GITM_VLLM_TRAFFIC"] == "mooncake:/somewhere/else.jsonl"
    assert "GITM_VLLM_PROMPTS" not in os.environ
    assert r.status == OK
    assert [w["intervention_name"] for w in r.outputs["winners"]] == ["mbt4096"]


@pytest.mark.parametrize("gpus, engine, var", [
    (1, "vllm", "GITM_VLLM_TP"), (1, "sglang", "GITM_SGLANG_TP"), (2, "vllm", "GITM_VLLM_TP")])
def test_the_tp_is_always_set_so_the_shell_cannot_change_it(gpus, engine, var):
    assert search.target_env("m", "r", gpus, {}, engine)[var] == str(gpus)


@pytest.mark.parametrize("summary, says", [
    ({"status": "no_data", "diagnostic": "no CUPTI shim"}, "no CUPTI shim"),
    ({"engine_lost": "restore failed", "n_measured": 3}, "lost its engine: restore failed"),
    ({"live": True, "n_measured": 0}, "no candidate was measured"),
])
def test_a_loop_that_measured_nothing_fails_the_search(tmp_path, summary, says):
    def fake(**_):
        (tmp_path / "loop").mkdir(exist_ok=True)
        return {"run_dir": str(tmp_path / "loop"), "summary": summary}

    r = search.run("mooncake:/t.jsonl", search.SearchConfig(), optimize=fake)
    assert r.status == FAILED and says in r.note


def test_no_winner_is_said(tmp_path):
    fake = FakeOptimize(tmp_path, results=[{"intervention_name": "x", "kept": False}])
    r = search.run("mooncake:/t.jsonl", search.SearchConfig(), optimize=fake)
    assert r.outputs["winners"] == [] and "nothing to land" in r.note


def test_search_refuses_a_workload_that_ignores_the_trace():
    with pytest.raises(ValueError, match="reads no trace"):
        search.run("mooncake:/t.jsonl", search.SearchConfig(workload="other"),
                   optimize=lambda **_: None)


# --- the pipeline ----------------------------------------------------------


def test_no_search_writes_every_stage_and_names_the_blocked_ones(tmp_path):
    doc = pipeline.run(_pc(tmp_path, no_search=True))
    # A trace-only vLLM config gives the gap stage no windows to measure.
    assert _statuses(doc) == {"telemetry": BLOCKED, "gap": SKIPPED, "traffic": OK,
                              "replica": BLOCKED, "search": SKIPPED, "verify": BLOCKED}
    run_dir = Path(doc["run_dir"])
    assert sorted(p.name for p in run_dir.glob("[0-9]*.json")) == [
        f"{i:02d}-{s}.json" for i, s in enumerate(ORDER, 1)]
    assert json.loads((run_dir / "pipeline.json").read_text()) == doc
    assert {(b["stage"], b["owner"]) for b in doc["blocked_handoffs"]} == {
        ("telemetry", "Gaurang"), ("replica", "Mohammed"), ("verify", "Nathan")}


def test_a_full_run_hands_search_the_copy_and_verify_the_winners(tmp_path):
    fake = FakeOptimize(tmp_path)
    doc = pipeline.run(_pc(tmp_path), optimize=fake, installed=_installed())
    run_dir = Path(doc["run_dir"])
    assert _statuses(doc)["search"] == OK
    assert fake.calls[0]["traffic"] == f"mooncake:{run_dir / 'traffic' / 'trace.jsonl'}"
    assert fake.calls[0]["kwargs"]["scratch"] == str(tmp_path)
    verify = json.loads((run_dir / "06-verify.json").read_text())
    assert verify["status"] == BLOCKED
    assert [w["intervention_name"] for w in verify["inputs"]["winners"]] == ["mbt4096"]


def test_a_failed_traffic_stage_is_written_and_search_is_skipped(tmp_path):
    fake = FakeOptimize(tmp_path)
    doc = pipeline.run(_pc(tmp_path, traffic={"trace": f"mooncake:{tmp_path / 'missing.jsonl'}"}),
                       optimize=fake, installed=_installed())
    s = _statuses(doc)
    assert (s["traffic"], s["search"]) == (FAILED, SKIPPED)
    assert fake.calls == []
    assert "FileNotFoundError" in json.loads(
        (Path(doc["run_dir"]) / "03-traffic.json").read_text())["note"]


def test_a_search_that_raises_is_failed_and_verify_still_reports(tmp_path):
    def boom(**_):
        raise RuntimeError("engine did not build")
    doc = pipeline.run(_pc(tmp_path), optimize=boom, installed=_installed())
    s = _statuses(doc)
    assert (s["search"], s["verify"]) == (FAILED, BLOCKED)


# --- the command -----------------------------------------------------------


def _write(tmp_path, doc) -> Path:
    path = tmp_path / "offline.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


def test_gitm_offline_run_no_search(tmp_path, capsys):
    from gitm.cli import main

    code = main(["offline", "run", "--config", str(_write(tmp_path, _doc())), "--no-search",
                 "--scratch", str(tmp_path)])
    assert code == 0
    doc = json.loads(capsys.readouterr().out)
    assert _statuses(doc)["traffic"] == OK


def test_gitm_offline_run_exits_nonzero_when_a_stage_fails(tmp_path, capsys):
    from gitm.offline.cli import main

    path = _write(tmp_path, _doc(traffic={"trace": f"mooncake:{tmp_path / 'nope.jsonl'}"}))
    assert main(["run", "--config", str(path), "--no-search", "--scratch", str(tmp_path)]) == 1


def test_a_bad_config_exits_2_and_names_the_field(tmp_path, capsys):
    from gitm.offline.cli import main

    path = _write(tmp_path, _doc(slo={"ttft_s": 2.0}))
    assert main(["run", "--config", str(path), "--no-search", "--scratch", str(tmp_path)]) == 2
    assert "slo.tpot_s" in capsys.readouterr().err


# --- the config ------------------------------------------------------------


@pytest.mark.parametrize("name", ["qwen3-sglang-lab.yaml", "qwen3-vllm-lab.yaml"])
def test_the_examples_load(name):
    cfg = config.load(EXAMPLES / name)
    assert cfg.target.model == "Qwen/Qwen3.8-27B"
    assert cfg.target.revision == "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
    assert cfg.slo is None and cfg.apply.restart_allowed is True


def test_defaults_are_filled_in():
    out = config.resolved(_cfg())
    assert out["target"]["revision"] == REVISION and out["target"]["gpus"] == 1
    assert out["objective"] == "goodput"
    assert out["search"]["budget"] == "24h" and out["search"]["use_history"] is False
    assert out["apply"] == {"restart_allowed": True}


@pytest.mark.parametrize("doc, field", [
    ({"traffic": {"trace": "mooncake:/t.jsonl"}}, "target"),
    (_doc(slo={"ttft_s": 2.0, "tpot_s": 0.05}, sol={}), "sol"),
    (_doc(target={**VLLM_TARGET, "engne": "vllm"}), "target.engne"),
    (_doc(target={**VLLM_TARGET, "engine": "tgi"}), "target.engine"),
    (_doc(slo={"ttft_s": -1, "tpot_s": 0.05}), "slo.ttft_s"),
    (_doc(slo={"ttft_s": 2.0}), "slo.tpot_s"),
    (_doc(search={"rerank": "recapture"}), "search.rerank"),
    (_doc(search={"requests": 0}), "search.requests"),
    (_doc(objective="throughput"), "objective"),
    (_doc(traffic={"trace": "/no/source.jsonl"}), "<source>:<path>"),
    (_doc(traffic={"trace": "sharegpt:/t.json"}), "no trace source 'sharegpt'"),
    (_doc(search={"budget": "nonsense"}), "unparseable budget"),
    (_doc(target={k: v for k, v in VLLM_TARGET.items() if k != "revision"}), "target.revision"),
    (_doc(target={**VLLM_TARGET, "launch_args": {"tensor_parallel_size": 2}}),
     "target.launch_args: Value error, sets what the target already says: tensor_parallel_size (set target.gpus)"),
    (_doc(target={**VLLM_TARGET, "launch_args": {"revision": "abc"}}),
     "revision (set target.revision)"),
    (_doc(target={**VLLM_TARGET, "engine": "sglang", "launch_args": {"tp-size": 2}}),
     "tp-size (set target.gpus)"),
])
def test_a_bad_config_is_refused_naming_the_field(doc, field):
    with pytest.raises(ConfigError, match=re.escape(field)):
        config.parse(doc)


def test_nothing_to_search_on_is_refused():
    with pytest.raises(ConfigError, match="nothing to search on"):
        config.parse({"target": VLLM_TARGET})


def test_a_trace_wins_over_telemetry_and_telemetry_alone_is_blocked(tmp_path):
    tel = {"collector": "postgresql://c/collector", "node": "gm2",
           "window": "2026-11-21T10:00Z/PT1H"}
    target = {**VLLM_TARGET, "chip": "NVIDIA H200"}
    assert _cfg(target=target, telemetry=tel).traffic_spec == f"mooncake:{MOONCAKE}"
    alone = config.parse({"target": target, "telemetry": tel})
    assert alone.traffic_spec == "telemetry:postgresql://c/collector"
    doc = pipeline.run(PipelineConfig(config=alone, scratch=str(tmp_path)),
                       fetch_telemetry=lambda url, sql: {"windows": [], "metrics": []})
    assert _statuses(doc)["traffic"] == BLOCKED


def test_the_trace_path_is_expanded(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = _cfg(traffic={"trace": "mooncake:~/t.jsonl"})
    assert cfg.traffic_spec == f"mooncake:{tmp_path / 't.jsonl'}"


def test_paths_are_read_from_the_config_files_directory(tmp_path, monkeypatch):
    conf = tmp_path / "configs"
    conf.mkdir()
    (conf / "run.yaml").write_text(yaml.safe_dump(_doc(
        traffic={"trace": "mooncake:traces/t.jsonl"}, gap={"ceilings": ["../m.json"]})))
    monkeypatch.chdir("/")
    cfg = config.load(conf / "run.yaml")
    assert cfg.traffic_spec == f"mooncake:{conf / 'traces' / 't.jsonl'}"
    assert cfg.gap.ceilings == [str(tmp_path / "m.json")]


def test_a_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError, match="cannot read"):
        config.load(tmp_path / "nope.yaml")


# --- what the config does to a run -----------------------------------------


def test_the_run_records_its_config_and_an_slo_from_it(tmp_path):
    doc = pipeline.run(_pc(tmp_path, no_search=True, slo={"ttft_s": 2.0, "tpot_s": 0.05}))
    assert json.loads(Path(doc["config"]).read_text())["slo"] == {"ttft_s": 2.0, "tpot_s": 0.05}
    assert doc["slo"] == {"status": "set", "ttft_s": 2.0, "tpot_s": 0.05, "source": "config",
                          "owner": None, "issue": None}
    verify = json.loads((Path(doc["run_dir"]) / "06-verify.json").read_text())
    assert verify["inputs"]["slo"] == doc["slo"]


def test_no_slo_is_pending_on_the_replica_stage_not_made_up(tmp_path):
    doc = pipeline.run(_pc(tmp_path, no_search=True))
    assert doc["slo"]["status"] == "pending"
    assert doc["slo"]["ttft_s"] is None and doc["slo"]["tpot_s"] is None
    assert (doc["slo"]["owner"], doc["slo"]["issue"]) == PENDING["replica"][:2]


SGLANG_ENV = ("GITM_SGLANG_MODEL", "GITM_SGLANG_REVISION", "GITM_SGLANG_TP",
              "GITM_SGLANG_LAUNCH_JSON", "GITM_SGLANG_TRAFFIC", "GITM_SGLANG_PROMPTS",
              "GITM_VLLM_MODEL", "GITM_VLLM_TRAFFIC")


def test_an_sglang_target_searches_on_sglang_decode_with_the_trace(tmp_path, monkeypatch):
    """The search runs sglang-decode, hands it the trace and the deployment through the
    variables it reads, and leaves nothing for vllm-decode to pick up."""
    for k in SGLANG_ENV:
        monkeypatch.delenv(k, raising=False)
    fake = FakeOptimize(tmp_path)
    seen = {}

    def spy(**kwargs):
        seen.update({k: os.environ.get(k) for k in SGLANG_ENV})
        return fake(**kwargs)

    target = {"engine": "sglang", "version": "0.5.23", "model": "Qwen/Qwen3.8-27B",
              "revision": "abc123", "gpus": 2, "launch_args": {"chunked_prefill_size": 8192}}
    doc = pipeline.run(_pc(tmp_path, target=target, search={"requests": 300}),
                       optimize=spy, installed=_installed("0.5.23"))
    assert _statuses(doc)["search"] == OK and doc["engine"] == "sglang"
    assert fake.calls[0]["kwargs"]["workload"] == "sglang-decode"
    assert seen["GITM_SGLANG_TRAFFIC"].startswith("mooncake:")
    assert seen["GITM_SGLANG_PROMPTS"] == "300"
    assert (seen["GITM_SGLANG_MODEL"], seen["GITM_SGLANG_REVISION"], seen["GITM_SGLANG_TP"]) == (
        "Qwen/Qwen3.8-27B", "abc123", "2")
    assert json.loads(seen["GITM_SGLANG_LAUNCH_JSON"]) == {"chunked_prefill_size": 8192}
    assert seen["GITM_VLLM_MODEL"] is None and seen["GITM_VLLM_TRAFFIC"] is None
    assert all(k not in os.environ for k in SGLANG_ENV)


@pytest.mark.parametrize("have", [None, "0.5.22"])
def test_another_sglang_build_is_refused_before_anything_is_built(tmp_path, have):
    fake = FakeOptimize(tmp_path)
    target = {"engine": "sglang", "version": "0.5.23", "model": "Qwen/Qwen3.8-27B",
              "revision": REVISION}
    doc = pipeline.run(_pc(tmp_path, target=target), optimize=fake, installed=_installed(have))
    assert _statuses(doc)["search"] == FAILED and fake.calls == []
    note = json.loads((Path(doc["run_dir"]) / "05-search.json").read_text())["note"]
    assert "SGLang 0.5.23" in note


def test_the_target_reaches_the_loop_as_its_baseline(tmp_path, monkeypatch):
    for k in ("GITM_VLLM_MODEL", "GITM_VLLM_TP", "GITM_VLLM_EXTRA_JSON"):
        monkeypatch.delenv(k, raising=False)
    fake = FakeOptimize(tmp_path)
    seen = {}

    def spy(**kwargs):
        seen.update({k: os.environ.get(k) for k in
                     ("GITM_VLLM_MODEL", "GITM_VLLM_TP", "GITM_VLLM_EXTRA_JSON")})
        return fake(**kwargs)

    target = {**VLLM_TARGET, "gpus": 2, "revision": "abc123",
              "launch_args": {"max_num_seqs": 64}}
    pipeline.run(_pc(tmp_path, target=target, search={"skip_levers": ["speculative*"]}),
                 optimize=spy, installed=_installed())
    assert seen["GITM_VLLM_MODEL"] == "Qwen/Qwen3.8-27B" and seen["GITM_VLLM_TP"] == "2"
    assert json.loads(seen["GITM_VLLM_EXTRA_JSON"]) == {"revision": "abc123",
                                                        "max_num_seqs": 64}
    assert fake.calls[0]["kwargs"]["skip_levers"] == ("speculative*",)
    assert "GITM_VLLM_MODEL" not in os.environ


@pytest.mark.parametrize("have", [None, "0.30.1"])
def test_another_vllm_build_is_refused_before_anything_is_built(tmp_path, have):
    fake = FakeOptimize(tmp_path)
    doc = pipeline.run(_pc(tmp_path), optimize=fake, installed=_installed(have))
    assert _statuses(doc)["search"] == FAILED and fake.calls == []
    note = json.loads((Path(doc["run_dir"]) / "05-search.json").read_text())["note"]
    assert "0.31.0" in note


def test_a_local_build_suffix_is_the_same_vllm():
    search.check_version("0.31.0", "0.31.0+cu129")


def test_no_restart_hands_the_winner_to_the_operator(tmp_path):
    doc = pipeline.run(_pc(tmp_path, no_search=True, apply={"restart_allowed": False}))
    verify = json.loads((Path(doc["run_dir"]) / "06-verify.json").read_text())
    assert verify["inputs"]["restart_allowed"] is False
    assert "operator" in verify["note"]


def _fields(model) -> set[str]:
    names = set()
    for name, info in model.model_fields.items():
        names.add(name)
        ann = info.annotation
        for sub in (ann, *getattr(ann, "__args__", ())):
            if isinstance(sub, type) and issubclass(sub, config.BaseModel):
                names |= _fields(sub)
    return names


def test_the_template_loads_and_lists_every_field():
    text = (EXAMPLES / "template.yaml").read_text()
    config.load(EXAMPLES / "template.yaml")
    missing = sorted(f for f in _fields(config.OfflineConfig) if f"{f}:" not in text)
    assert missing == [], f"template.yaml does not mention {missing}"


def test_the_template_loads_with_every_optional_field_uncommented(tmp_path):
    # Uncomment "#   key: value" lines (one level of "# " stripped), keep prose comments.
    lines = []
    for line in (EXAMPLES / "template.yaml").read_text().splitlines():
        body = line.lstrip()
        if body.startswith("# ") and ":" in body and not body.startswith("# ---"):
            candidate = line.replace("# ", "", 1)
            key = candidate.split("#")[0].strip()
            name = key.split(":")[0]
            if name and name.replace("_", "").isalnum() and name.islower():
                lines.append(candidate)
                continue
        lines.append(line)
    path = tmp_path / "full.yaml"
    path.write_text("\n".join(lines) + "\n")
    cfg = config.load(path)
    assert cfg.slo is not None and cfg.telemetry is not None
    assert cfg.apply.restart_allowed is True


def test_the_search_never_reranks_on_traces(tmp_path):
    fake = FakeOptimize(tmp_path)
    search.run("mooncake:/run/trace.jsonl", search.SearchConfig(), optimize=fake)
    assert fake.calls[0]["kwargs"]["rerank"] == "off"

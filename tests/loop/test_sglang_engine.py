"""SGLang engine layer, with no GPU and no server."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from gitm.engines import sglang
from gitm.engines.contract import check_kind
from gitm.engines.interface import Batch, Knob, LaunchError
from gitm.engines.sglang import SGLangEngine, SGLangKind, request_records, sample_from_metrics

UNDER_LOAD = """\
sglang:num_retracted_reqs{engine_type="unified",model_name="moonshotai/Kimi-K2.6",moe_ep_rank="0",pid="3343609",pp_rank="0",tp_rank="0"} 0.0
sglang:num_running_reqs{engine_type="unified",model_name="moonshotai/Kimi-K2.6",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 2.0
sglang:num_queue_reqs{engine_type="unified",model_name="moonshotai/Kimi-K2.6",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 356.0
sglang:token_usage{engine_type="unified",model_name="moonshotai/Kimi-K2.6",moe_ep_rank="0",pp_rank="0",tp_rank="0"} 0.06
"""


def test_knob_maps_catalogue_levers():
    kind = SGLangKind(model="moonshotai/Kimi-K2.6")
    assert kind.knob("max_num_seqs") == Knob(name="max_num_seqs", default=None)
    assert kind.knob("max_num_batched_tokens") is not None
    assert kind.knob("gpu_memory_utilization") is not None
    assert kind.knob("block_size") is None


def test_launch_argv_maps_flags():
    kind = SGLangKind(model="moonshotai/Kimi-K2.6", tp=8)
    argv = kind.launch_argv({"max_num_seqs": 128}, port=30000)
    assert argv[:3] == [sys.executable, "-m", "sglang.launch_server"]
    assert argv[argv.index("--tp") + 1] == "8"
    assert argv[argv.index("--max-running-requests") + 1] == "128"
    assert "--enable-metrics" in argv
    assert "--trust-remote-code" not in argv


def test_remote_code_runs_only_when_asked():
    kind = SGLangKind(model="moonshotai/Kimi-K2.6", trust_remote_code=True)
    assert "--trust-remote-code" in kind.launch_argv({}, port=30000)


def test_chunk_size_pins_memory_fraction():
    kind = SGLangKind(model="moonshotai/Kimi-K2.6", tp=8, mem_fraction_static=0.806)
    argv = kind.launch_argv({"max_num_batched_tokens": 32768}, port=30000)
    assert argv[argv.index("--chunked-prefill-size") + 1] == "32768"
    assert argv[argv.index("--mem-fraction-static") + 1] == "0.806"


def test_chunk_size_without_pinned_memory_is_refused():
    kind = SGLangKind(model="moonshotai/Kimi-K2.6")
    with pytest.raises(ValueError, match="mem_fraction_static"):
        kind.launch_argv({"max_num_batched_tokens": 32768}, port=30000)


def test_unknown_lever_is_refused():
    kind = SGLangKind(model="moonshotai/Kimi-K2.6")
    with pytest.raises(ValueError, match="block_size"):
        kind.launch_argv({"block_size": 16}, port=30000)


AFTER_RETRACTIONS = UNDER_LOAD + "".join(
    f'sglang:num_retracted_requests_total{{engine_type="unified",model_name="moonshotai/Kimi-K2.6",'
    f'moe_ep_rank="0",pp_rank="0",tp_rank="{rank}"}} 127.0\n'
    for rank in (4, 6, 2, 5, 7, 3, 0, 1)
)


def test_retractions_count_once_not_per_tp_rank():
    assert sample_from_metrics(AFTER_RETRACTIONS, t_ns=1).preemptions_cumulative == 127


def test_sample_from_metrics():
    sample = sample_from_metrics(UNDER_LOAD, t_ns=1)
    assert sample.num_running == 2
    assert sample.num_waiting == 356
    assert sample.gpu_cache_usage == 0.06


def test_no_retraction_yet_reads_zero_preemptions():
    assert sample_from_metrics(UNDER_LOAD, t_ns=1).preemptions_cumulative == 0


def test_no_retraction_metrics_at_all_reads_none():
    lines = [line for line in UNDER_LOAD.splitlines() if "retracted" not in line]
    assert sample_from_metrics("\n".join(lines), t_ns=1).preemptions_cumulative is None


#: SGLang 0.5.23's /metrics page, cut to one series of each family the adapter publishes. Names,
#: types and help text as python/sglang/srt/observability/metrics_collector.py declares them.
METRICS_PAGE = """\
# HELP sglang:num_running_reqs The number of running requests.
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="moonshotai/Kimi-K2.6",tp_rank="0"} 2.0
# HELP sglang:num_queue_reqs The number of requests in the waiting queue.
# TYPE sglang:num_queue_reqs gauge
sglang:num_queue_reqs{model_name="moonshotai/Kimi-K2.6",tp_rank="0"} 356.0
# HELP sglang:token_usage The token usage.
# TYPE sglang:token_usage gauge
sglang:token_usage{model_name="moonshotai/Kimi-K2.6",tp_rank="0"} 0.06
# HELP sglang:num_retracted_reqs The number of retracted requests.
# TYPE sglang:num_retracted_reqs gauge
sglang:num_retracted_reqs{model_name="moonshotai/Kimi-K2.6",tp_rank="0"} 0.0
# HELP sglang:num_retracted_requests_total Total number of retracted requests.
# TYPE sglang:num_retracted_requests_total counter
sglang:num_retracted_requests_total{model_name="moonshotai/Kimi-K2.6",tp_rank="0"} 127.0
# HELP sglang:time_to_first_token_seconds Histogram of time to first token in seconds.
# TYPE sglang:time_to_first_token_seconds histogram
sglang:time_to_first_token_seconds_sum{is_streaming="false",model_name="moonshotai/Kimi-K2.6"} 41.5
sglang:time_to_first_token_seconds_count{is_streaming="false",model_name="moonshotai/Kimi-K2.6"} 356.0
# HELP sglang:request_time_per_output_token_seconds Per-request TPOT in seconds: (finished_time - first_token_time) / (completion_tokens - 1).
# TYPE sglang:request_time_per_output_token_seconds histogram
sglang:request_time_per_output_token_seconds_sum{is_streaming="false",model_name="moonshotai/Kimi-K2.6"} 7.1
sglang:request_time_per_output_token_seconds_count{is_streaming="false",model_name="moonshotai/Kimi-K2.6"} 354.0
"""


def test_metric_keys_name_what_the_server_reports():
    families = {line.split()[2] for line in METRICS_PAGE.splitlines() if line.startswith("# TYPE ")}
    published = SGLangKind(model="moonshotai/Kimi-K2.6").metric_keys.values()
    assert sorted(set(published) - families) == []


def test_every_lever_is_restart_only():
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={})
    assert engine.live_range("max_num_seqs") is None
    assert engine.set_live({}) == {}
    with pytest.raises(ValueError):
        engine.set_live({"max_num_seqs": 64})


def test_pinned_memory_applies_with_no_levers():
    kind = SGLangKind(model="moonshotai/Kimi-K2.6", mem_fraction_static=0.806)
    argv = kind.launch_argv({}, port=30000)
    assert argv[argv.index("--mem-fraction-static") + 1] == "0.806"


def test_explicit_memory_lever_beats_the_pin():
    kind = SGLangKind(model="moonshotai/Kimi-K2.6", mem_fraction_static=0.806)
    argv = kind.launch_argv({"gpu_memory_utilization": 0.6}, port=30000)
    assert argv[argv.index("--mem-fraction-static") + 1] == "0.6"
    assert argv.count("--mem-fraction-static") == 1


def test_revision_is_passed_to_the_server():
    kind = SGLangKind(model="moonshotai/Kimi-K2.6", revision="a" * 40)
    argv = kind.launch_argv({}, port=30000)
    assert argv[argv.index("--revision") + 1] == "a" * 40


def test_model_config_reads_the_launched_revision(tmp_path, monkeypatch):
    repo = tmp_path / "models--org--Model"
    pinned, newer = "a" * 40, "b" * 40
    for revision, layers in ((pinned, 61), (newer, 99)):
        (repo / "snapshots" / revision).mkdir(parents=True)
        (repo / "snapshots" / revision / "config.json").write_text(f'{{"num_hidden_layers": {layers}}}')
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(sglang, "_get_json", lambda url, timeout=15.0: {"model_path": "org/Model"})
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={}, revision=pinned)
    assert engine.model_config()["num_hidden_layers"] == 61


def test_failed_version_read_stops_the_server(tmp_path, monkeypatch):
    stopped = []

    def no_version(url, timeout=15.0):
        raise OSError("server info timed out")

    monkeypatch.setattr(sglang.subprocess, "Popen", lambda *args, **kwargs: "process")
    monkeypatch.setattr(sglang, "wait_healthy", lambda *args: None)
    monkeypatch.setattr(sglang, "_get_json", no_version)
    monkeypatch.setattr(sglang, "stop_server", stopped.append)
    kind = SGLangKind(model="moonshotai/Kimi-K2.6", log_dir=tmp_path)
    with pytest.raises(LaunchError, match="server info timed out"):
        kind.launch({})
    assert stopped == ["process"]


def test_a_config_that_cannot_launch_is_a_launch_error(tmp_path):
    kind = SGLangKind(model="moonshotai/Kimi-K2.6", log_dir=tmp_path)
    with pytest.raises(LaunchError, match="block_size"):
        kind.launch({"block_size": 16})


def test_rejects_says_why_before_anything_launches():
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={"max_num_seqs": 64})
    unpinned = SGLangKind(model="moonshotai/Kimi-K2.6")
    pinned = SGLangKind(model="moonshotai/Kimi-K2.6", mem_fraction_static=0.806)
    assert "mem_fraction_static" in unpinned.rejects(engine, {"max_num_batched_tokens": 32768})
    assert pinned.rejects(engine, {"max_num_batched_tokens": 32768}) is None
    assert unpinned.rejects(engine, {"max_num_batched_tokens": 32768, "gpu_memory_utilization": 0.7}) is None
    assert "block_size" in pinned.rejects(engine, {"block_size": 16})


def test_knob_value_reads_what_the_server_resolved(monkeypatch):
    monkeypatch.setattr(sglang, "_get_json", lambda url, timeout=15.0: {"max_running_requests": 128,
                                                                         "mem_fraction_static": 0.806})
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={})
    assert engine.knob_value("max_num_seqs") == 128
    assert engine.knob_value("gpu_memory_utilization") == 0.806
    with pytest.raises(KeyError):
        engine.knob_value("block_size")
    with pytest.raises(KeyError):
        engine.knob_value("max_num_batched_tokens")


def test_knob_value_refuses_a_lever_the_server_left_unset(monkeypatch):
    monkeypatch.setattr(sglang, "_get_json", lambda url, timeout=15.0: {"max_running_requests": None})
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={})
    with pytest.raises(KeyError):
        engine.knob_value("max_num_seqs")


def test_run_sends_each_request_its_own_length(monkeypatch):
    sent = {}

    def generate(url, body=None, timeout=1800.0):
        sent.update(url=url, body=body)
        return b'[{"meta_info": {"completion_tokens": 8}}, {"meta_info": {"completion_tokens": 4}}]'

    monkeypatch.setattr(sglang, "_post", generate)
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={})
    result = engine.run(Batch(prompts=[[1, 2, 3], [4, 5]], output_tokens=[8, 4], ignore_eos=True))
    assert sent["url"] == "http://127.0.0.1:30000/generate"
    assert sent["body"]["input_ids"] == [[1, 2, 3], [4, 5]]
    assert "text" not in sent["body"]
    assert [params["max_new_tokens"] for params in sent["body"]["sampling_params"]] == [8, 4]
    assert all(params["ignore_eos"] is True for params in sent["body"]["sampling_params"])
    assert result.tokens == 12
    assert result.requests == []


def test_run_sends_text_prompts_as_text(monkeypatch):
    sent = {}

    def generate(url, body=None, timeout=1800.0):
        sent.update(body=body)
        return b'[{"meta_info": {"completion_tokens": 3}}]'

    monkeypatch.setattr(sglang, "_post", generate)
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={})
    engine.run(Batch(prompts=["hello"], output_tokens=[3]))
    assert sent["body"]["text"] == ["hello"]
    assert sent["body"]["sampling_params"][0]["ignore_eos"] is False


def test_run_waits_no_longer_than_the_decode_timeout(monkeypatch):
    sent = {}

    def generate(url, body=None, *, timeout):
        sent.update(timeout=timeout)
        return b'[{"meta_info": {"completion_tokens": 3}}]'

    monkeypatch.setattr(sglang, "_post", generate)
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={},
                          decode_timeout_s=60.0)
    engine.run(Batch(prompts=["hello"], output_tokens=[3]))
    assert sent["timeout"] == 60.0


def test_request_records_come_from_the_server_timing():
    records = request_records([{"completion_tokens": 8, "request_received_ts": 100.0,
                                "first_token_latency": 0.25, "e2e_latency": 2.0}])
    assert records[0].arrival_wall_s == 100.0
    assert records[0].first_token_wall_s == 100.25
    assert records[0].finished_wall_s == 102.0
    assert records[0].n_output_tokens == 8


def test_request_records_are_all_or_none():
    timed = {"completion_tokens": 8, "request_received_ts": 100.0,
             "first_token_latency": 0.25, "e2e_latency": 2.0}
    assert request_records([timed, {"completion_tokens": 4}]) == []


@dataclass
class StandInKind(SGLangKind):
    def launch_argv(self, config, port):
        argv = super().launch_argv(config, port)
        server = str(Path(__file__).parent / "fake_sglang_server.py")
        return [sys.executable, server, *argv[3:]]


def test_the_adapter_passes_the_engine_contract_over_http(tmp_path):
    (tmp_path / "config.json").write_text('{"vocab_size": 151936}')
    kind = StandInKind(model=str(tmp_path), mem_fraction_static=0.806, log_dir=tmp_path,
                       ready_timeout_s=30.0)
    batch = Batch(prompts=[[1, 2, 3], [4, 5]], output_tokens=[8, 4], ignore_eos=True)
    passed = check_kind(kind, batch, "max_num_seqs", 128)
    assert len(passed) == 27


@pytest.mark.parametrize("extra", [["--revision", "b" * 40], [f"--revision={'b' * 40}"]])
def test_revision_in_extra_args_is_refused(extra):
    kind = SGLangKind(model="moonshotai/Kimi-K2.6", revision="a" * 40, extra_args=extra)
    with pytest.raises(ValueError, match="revision"):
        kind.launch_argv({}, port=30000)


@pytest.mark.parametrize("extra", [["--mem-fraction-static", "0.7"], ["--max-running-requests=64"],
                                   ["--chunked-prefill-size", "4096"]])
def test_a_lever_flag_in_extra_args_is_refused(extra):
    kind = SGLangKind(model="moonshotai/Kimi-K2.6", extra_args=extra)
    with pytest.raises(ValueError, match="levers the loop sets"):
        kind.launch_argv({}, port=30000)


def test_stop_kills_workers_that_outlive_the_server_parent(tmp_path):
    import signal
    import subprocess

    pid_file = tmp_path / "worker.pid"
    parent = subprocess.Popen(
        [sys.executable, "-c",
         "import subprocess, sys, time\n"
         "worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
         f"open({str(pid_file)!r}, 'w').write(str(worker.pid))\n"
         "time.sleep(600)\n"],
        start_new_session=True)
    deadline = time.monotonic() + 20.0
    while not (pid_file.exists() and pid_file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    worker = int(pid_file.read_text())
    os.kill(parent.pid, signal.SIGKILL)
    parent.wait(timeout=10)
    os.kill(worker, 0)
    engine = SGLangEngine(process=parent, base_url="http://127.0.0.1:1", config={})
    engine.stop()
    with pytest.raises(ProcessLookupError):
        os.kill(worker, 0)
    engine.stop()


@pytest.fixture
def spawned(tmp_path, monkeypatch):
    from gitm.tracer import injection

    seen = []

    def spawn(argv, **kwargs):
        seen.append((list(argv), os.environ.get(injection.ENV_LIB)))
        return "process"

    monkeypatch.setenv(injection.ENV_LIB, "/x/libgitm_inject.so")
    monkeypatch.setenv(injection.ENV_OUT, str(tmp_path / "trace.jsonl"))
    monkeypatch.setattr(sglang.subprocess, "Popen", spawn)
    monkeypatch.setattr(sglang, "wait_healthy", lambda *args: None)
    monkeypatch.setattr(sglang, "_get_json", lambda url, timeout=15.0: {"version": "0.5.23"})
    return seen


def test_a_traced_launch_keeps_the_tracer_and_turns_cuda_graphs_off(tmp_path, spawned):
    engine = SGLangKind(model="Qwen/Qwen3-8B", log_dir=tmp_path).launch({}, traced=True)
    argv, tracer = spawned[-1]
    assert tracer == "/x/libgitm_inject.so"
    assert "--disable-cuda-graph" in argv
    assert engine.traced and not engine.labelled
    assert engine.config == {}


def test_an_untraced_launch_starts_the_server_without_the_tracer(tmp_path, spawned):
    engine = SGLangKind(model="Qwen/Qwen3-8B", log_dir=tmp_path).launch({})
    argv, tracer = spawned[-1]
    assert tracer is None
    assert "--disable-cuda-graph" not in argv
    assert not engine.traced
    assert os.environ["CUDA_INJECTION64_PATH"] == "/x/libgitm_inject.so"


def test_a_traced_launch_with_no_tracer_loaded_is_untraced(tmp_path, spawned, monkeypatch):
    monkeypatch.delenv("CUDA_INJECTION64_PATH")
    engine = SGLangKind(model="Qwen/Qwen3-8B", log_dir=tmp_path).launch({}, traced=True)
    assert not engine.traced
    assert "--disable-cuda-graph" not in spawned[-1][0]


def test_the_sglang_decode_workload_hands_the_loop_an_engine_a_kind_and_a_batch(tmp_path, monkeypatch):
    from gitm.scheduler.loop import LoopConfig
    from gitm.workloads import get_factory

    (tmp_path / "config.json").write_text('{"vocab_size": 151936}')
    real_argv = SGLangKind.launch_argv

    def stand_in_argv(kind, config, port):
        server = str(Path(__file__).parent / "fake_sglang_server.py")
        return [sys.executable, server, *real_argv(kind, config, port)[3:]]

    monkeypatch.setattr(SGLangKind, "launch_argv", stand_in_argv)
    monkeypatch.setenv("GITM_BUILD_TIMEOUT_S", "30")
    monkeypatch.setenv("GITM_SGLANG_MODEL", str(tmp_path))
    monkeypatch.setenv("GITM_SGLANG_PROMPTS", "4")
    monkeypatch.setenv("GITM_SGLANG_MAX_TOKENS", "8")
    monkeypatch.setenv("GITM_SGLANG_MEM_FRACTION", "0.806")
    monkeypatch.setenv("GITM_SGLANG_LOG_DIR", str(tmp_path))
    runner = get_factory("sglang-decode")(LoopConfig(workload="sglang-decode"))
    try:
        assert runner.kind.mem_fraction_static == 0.806
        assert runner.batch.output_tokens == [8] * 4
        assert runner()["generated_tokens"] == 32
        assert runner.kind.rejects(runner.engine, {"block_size": 16})
    finally:
        runner.engine.stop()


MOONCAKE = Path(__file__).resolve().parents[1] / "fixtures" / "traffic" / "mooncake_slice.jsonl"


def _fake_server(monkeypatch):
    real_argv = SGLangKind.launch_argv

    def stand_in_argv(kind, config, port):
        server = str(Path(__file__).parent / "fake_sglang_server.py")
        return [sys.executable, server, *real_argv(kind, config, port)[3:]]

    monkeypatch.setattr(SGLangKind, "launch_argv", stand_in_argv)


def test_the_sglang_decode_workload_replays_a_trace(tmp_path, monkeypatch):
    """With GITM_SGLANG_TRAFFIC set, the server gets the trace's requests as token ids,
    each generated to exactly its own length, not the synthetic batch. The vocabulary and
    the context limit come from the server: here a multimodal-style config and a served
    context that drops the trace's longer requests."""
    from gitm.scheduler.loop import LoopConfig
    from gitm.traffic.adapters import read_mooncake
    from gitm.workloads import get_factory

    trace = read_mooncake(MOONCAKE)
    context = 4096
    fits = [r for r in trace.requests if r.output_tokens and r.input_tokens + r.output_tokens <= context]
    assert 0 < len(fits) < len(trace.requests), "the fixture must have requests on both sides of the limit"

    (tmp_path / "config.json").write_text('{"text_config": {"vocab_size": 151936}}')
    _fake_server(monkeypatch)
    monkeypatch.setenv("FAKE_SGLANG_CONTEXT_LENGTH", str(context))
    monkeypatch.setenv("GITM_BUILD_TIMEOUT_S", "30")
    monkeypatch.setenv("GITM_SGLANG_MODEL", str(tmp_path))
    monkeypatch.setenv("GITM_SGLANG_PROMPTS", "1000")
    monkeypatch.setenv("GITM_SGLANG_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("GITM_SGLANG_TRAFFIC", f"mooncake:{MOONCAKE}")
    with pytest.warns(RuntimeWarning, match="sglang-decode traffic"):
        runner = get_factory("sglang-decode")(LoopConfig(workload="sglang-decode"))
    try:
        batch = runner.batch
        assert batch.ignore_eos
        assert batch.output_tokens == [r.output_tokens for r in fits]
        assert [len(p) for p in batch.prompts] == [r.input_tokens for r in fits]
        assert all(0 <= t < 151936 for p in batch.prompts for t in p)
        out = runner()
        assert out["generated_tokens"] == sum(batch.output_tokens)
        assert out["traffic"]["source"] == "mooncake"
        assert out["traffic"]["requests"] == len(fits)
    finally:
        runner.engine.stop()


def test_sglang_traffic_with_nothing_that_fits_stops_the_server(tmp_path, monkeypatch):
    from gitm.scheduler.loop import LoopConfig
    from gitm.workloads import get_factory

    (tmp_path / "config.json").write_text('{"vocab_size": 151936}')
    stopped = []
    real_stop = SGLangEngine.stop

    def recording_stop(engine):
        stopped.append(engine)
        real_stop(engine)

    _fake_server(monkeypatch)
    monkeypatch.setattr(SGLangEngine, "stop", recording_stop)
    monkeypatch.setenv("FAKE_SGLANG_CONTEXT_LENGTH", "8")
    monkeypatch.setenv("GITM_BUILD_TIMEOUT_S", "30")
    monkeypatch.setenv("GITM_SGLANG_MODEL", str(tmp_path))
    monkeypatch.setenv("GITM_SGLANG_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("GITM_SGLANG_TRAFFIC", f"mooncake:{MOONCAKE}")
    with pytest.raises(RuntimeError, match="no usable request"):
        get_factory("sglang-decode")(LoopConfig(workload="sglang-decode"))
    assert len(stopped) == 1


def test_the_sglang_decode_workload_launches_the_deployment_as_its_baseline(monkeypatch):
    """The revision and launch settings reach the server: a setting a lever owns becomes
    that lever's baseline (so candidates inherit it and the flag is not passed twice),
    any other is passed as its flag."""
    from gitm.scheduler.loop import LoopConfig
    from gitm.workloads import get_factory

    launched = {}

    def capture(kind, config, **flags):
        launched.update(config=dict(config), argv=kind.launch_argv(config, 30000))

    monkeypatch.setattr(SGLangKind, "launch", capture)
    monkeypatch.setenv("GITM_SGLANG_MODEL", "Qwen/Qwen3.8-27B")
    monkeypatch.setenv("GITM_SGLANG_REVISION", "abc123")
    monkeypatch.setenv("GITM_SGLANG_LAUNCH_JSON", json.dumps(
        {"chunked_prefill_size": 8192, "mem_fraction_static": 0.85, "context_length": 40960,
         "enable_mixed_chunk": True, "disable_radix_cache": False}))
    monkeypatch.delenv("GITM_SGLANG_TRAFFIC", raising=False)
    kind = get_factory("sglang-decode")(LoopConfig(workload="sglang-decode")).kind
    base = {"max_num_batched_tokens": 8192, "gpu_memory_utilization": 0.85}
    assert kind.base_config() == base and launched["config"] == base
    argv = launched["argv"]
    assert argv[argv.index("--revision") + 1] == "abc123"
    assert argv[argv.index("--chunked-prefill-size") + 1] == "8192"
    assert argv.count("--chunked-prefill-size") == 1
    assert argv[argv.index("--mem-fraction-static") + 1] == "0.85"
    assert argv[argv.index("--context-length") + 1] == "40960"
    assert "--enable-mixed-chunk" in argv and "--disable-radix-cache" not in argv


def test_sglang_launch_lists_and_mappings_are_passed_as_sglang_reads_them():
    from gitm.workloads import _sglang_launch

    _, extra = _sglang_launch(json.dumps(
        {"json_model_override_args": {"a": 1}, "cuda_graph_bs": [1, 2],
         "enable_mixed_chunk": True, "disable_radix_cache": False}))
    assert extra == ("--json-model-override-args", '{"a":1}', "--cuda-graph-bs", "1", "2",
                     "--enable-mixed-chunk")


def test_the_sglang_launch_settings_refuse_a_revision(monkeypatch):
    from gitm.scheduler.loop import LoopConfig
    from gitm.workloads import get_factory

    monkeypatch.setattr(SGLangKind, "launch", lambda kind, config, **flags: None)
    monkeypatch.setenv("GITM_SGLANG_MODEL", "Qwen/Qwen3.8-27B")
    monkeypatch.setenv("GITM_SGLANG_LAUNCH_JSON", '{"revision": "abc"}')
    with pytest.raises(RuntimeError, match="GITM_SGLANG_REVISION"):
        get_factory("sglang-decode")(LoopConfig(workload="sglang-decode"))


def test_the_sglang_decode_workload_reads_remote_code_and_the_timeouts(monkeypatch):
    from gitm.scheduler.loop import LoopConfig
    from gitm.workloads import get_factory

    monkeypatch.setattr(SGLangKind, "launch", lambda kind, config, **flags: None)
    monkeypatch.setenv("GITM_SGLANG_MODEL", "Qwen/Qwen3-8B")
    monkeypatch.setenv("GITM_SGLANG_TRUST_REMOTE_CODE", "1")
    monkeypatch.setenv("GITM_BUILD_TIMEOUT_S", "0")
    monkeypatch.setenv("GITM_DECODE_TIMEOUT_S", "60")
    kind = get_factory("sglang-decode")(LoopConfig(workload="sglang-decode")).kind
    assert kind.trust_remote_code
    assert kind.ready_timeout_s == float("inf")
    assert kind.decode_timeout_s == 60.0


def test_the_sglang_decode_workload_needs_a_model(monkeypatch):
    from gitm.scheduler.loop import LoopConfig
    from gitm.workloads import get_factory

    monkeypatch.delenv("GITM_SGLANG_MODEL", raising=False)
    with pytest.raises(RuntimeError, match="GITM_SGLANG_MODEL"):
        get_factory("sglang-decode")(LoopConfig(workload="sglang-decode"))


def test_a_decode_past_its_deadline_stops_the_server_and_says_the_engine_is_gone(monkeypatch):
    import socket

    from gitm.engines.interface import EngineLost, EngineTimeout

    stopped = []
    monkeypatch.setattr(sglang, "stop_server", stopped.append)
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen(1)
        engine = SGLangEngine(process="process", base_url=f"http://127.0.0.1:{silent.getsockname()[1]}",
                              config={}, decode_timeout_s=0.3)
        started = time.monotonic()
        with pytest.raises(EngineTimeout, match="decode ran past 0.3s") as raised:
            engine.run(Batch(prompts=["hello"], output_tokens=[4]))
    assert time.monotonic() - started < 5
    assert isinstance(raised.value, EngineLost)
    assert stopped == ["process"]


def test_a_decode_that_fails_for_another_reason_leaves_the_server_alone(monkeypatch):
    stopped = []

    def refused(url, body=None, *, timeout):
        raise sglang.urllib.error.URLError(ConnectionRefusedError("refused"))

    monkeypatch.setattr(sglang, "_post", refused)
    monkeypatch.setattr(sglang, "stop_server", stopped.append)
    engine = SGLangEngine(process="process", base_url="http://127.0.0.1:1", config={})
    with pytest.raises(sglang.urllib.error.URLError):
        engine.run(Batch(prompts=["hello"], output_tokens=[4]))
    assert stopped == []


@pytest.mark.parametrize(("setting", "decode", "startup"),
                         [(None, 1800.0, 3600.0), ("45", 45.0, 45.0), ("0", None, float("inf"))])
def test_the_workload_takes_both_deadlines_from_the_environment(monkeypatch, setting, decode, startup):
    from gitm.scheduler.loop import LoopConfig
    from gitm.workloads import get_factory

    monkeypatch.setattr(SGLangKind, "launch", lambda kind, config, **flags: None)
    monkeypatch.setenv("GITM_SGLANG_MODEL", "Qwen/Qwen3-8B")
    for name in ("GITM_DECODE_TIMEOUT_S", "GITM_BUILD_TIMEOUT_S"):
        if setting is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, setting)
    kind = get_factory("sglang-decode")(LoopConfig(workload="sglang-decode")).kind
    assert (kind.decode_timeout_s, kind.ready_timeout_s) == (decode, startup)


def test_launch_waits_for_the_kinds_startup_deadline_and_hands_the_engine_the_decode_one(tmp_path, monkeypatch):
    waited = []
    monkeypatch.setattr(sglang.subprocess, "Popen", lambda *args, **kwargs: "process")
    monkeypatch.setattr(sglang, "wait_healthy", lambda base, process, timeout_s, log: waited.append(timeout_s))
    monkeypatch.setattr(sglang, "_get_json", lambda url, timeout=15.0: {"version": "0.5.23"})
    engine = SGLangKind(model="Qwen/Qwen3-8B", log_dir=tmp_path, ready_timeout_s=90.0,
                        decode_timeout_s=45.0).launch({})
    assert waited == [90.0]
    assert engine.decode_timeout_s == 45.0


def test_the_timeout_error_is_the_one_the_apply_path_catches():
    from gitm.engines import interface
    from gitm.optimizer import apply

    assert apply.EngineTimeout is interface.EngineTimeout


@dataclass
class DyingKind(SGLangKind):
    def launch_argv(self, config, port):
        return [sys.executable, "-c", "import sys; print('out of memory on rank 0'); sys.exit(3)"]


def test_a_server_that_dies_at_startup_is_reported_as_sglang_with_its_log(tmp_path):
    with pytest.raises(LaunchError) as raised:
        DyingKind(model="Qwen/Qwen3-8B", log_dir=tmp_path, ready_timeout_s=30.0).launch({})
    message = str(raised.value)
    assert message.startswith("SGLang did not start: the server exited with 3 ")
    assert "vllm" not in message.lower()
    assert "out of memory on rank 0" in message


def test_request_records_need_the_token_count_too():
    untimed = {"request_received_ts": 100.0, "first_token_latency": 0.25, "e2e_latency": 2.0}
    assert request_records([untimed]) == []


WITH_PRIORITIES = """\
sglang:num_running_reqs{engine_type="unified",model_name="Qwen/Qwen3.8-27B",moe_ep_rank="0",pp_rank="0",priority="",tp_rank="0"} 38.0
sglang:num_running_reqs{engine_type="unified",model_name="Qwen/Qwen3.8-27B",moe_ep_rank="0",pp_rank="0",priority="-9223372036854775808",tp_rank="0"} 38.0
sglang:num_queue_reqs{engine_type="unified",model_name="Qwen/Qwen3.8-27B",moe_ep_rank="0",pp_rank="0",priority="",tp_rank="0"} 122.0
sglang:num_queue_reqs{engine_type="unified",model_name="Qwen/Qwen3.8-27B",moe_ep_rank="0",pp_rank="0",priority="-9223372036854775808",tp_rank="0"} 122.0
sglang:token_usage{engine_type="unified",model_name="Qwen/Qwen3.8-27B",moe_ep_rank="0",pp_rank="0",priority="",tp_rank="0"} 0.79
"""


def test_requests_count_once_when_the_server_also_reports_them_per_priority():
    sample = sample_from_metrics(WITH_PRIORITIES, t_ns=1)
    assert (sample.num_running, sample.num_waiting, sample.gpu_cache_usage) == (38, 122, 0.79)


@pytest.mark.parametrize(("asked", "effective", "expected"), [(64, 38, 38), (None, 44, 44), (32, 44, 32), (64, None, 64)])
def test_max_num_seqs_is_the_limit_the_server_runs_not_the_one_it_was_asked_for(monkeypatch, asked, effective,
                                                                                expected):
    info = {"max_running_requests": asked,
            "internal_states": [{"max_running_requests": asked, "effective_max_running_requests_per_dp": effective}]}
    monkeypatch.setattr(sglang, "_get_json", lambda url, timeout=15.0: info)
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={})
    assert engine.knob_value("max_num_seqs") == expected


def test_only_max_num_seqs_reads_the_running_request_limit(monkeypatch):
    info = {"chunked_prefill_size": 8192, "internal_states": [{"effective_max_running_requests_per_dp": 38}]}
    monkeypatch.setattr(sglang, "_get_json", lambda url, timeout=15.0: info)
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={})
    assert engine.knob_value("max_num_batched_tokens") == 8192


class Exited:
    returncode = -9

    def poll(self):
        return self.returncode


class Alive:
    returncode = None

    def poll(self):
        return None


def refuse(url, body=None, *, timeout):
    raise sglang.urllib.error.URLError(ConnectionRefusedError("refused"))


@pytest.mark.parametrize("call", [lambda engine: engine.reset_prefix_cache(),
                                  lambda engine: engine.run(Batch(prompts=["hello"], output_tokens=[4]))])
def test_a_call_to_a_server_that_has_exited_says_the_engine_is_lost(monkeypatch, call):
    from gitm.engines.interface import EngineLost, EngineTimeout

    monkeypatch.setattr(sglang, "_post", refuse)
    engine = SGLangEngine(process=Exited(), base_url="http://127.0.0.1:1", config={})
    with pytest.raises(EngineLost, match="exited with -9") as raised:
        call(engine)
    assert not isinstance(raised.value, EngineTimeout)


@pytest.mark.parametrize("call", [lambda engine: engine.reset_prefix_cache(),
                                  lambda engine: engine.run(Batch(prompts=["hello"], output_tokens=[4]))])
def test_a_failed_call_to_a_server_that_is_still_up_is_not_a_lost_engine(monkeypatch, call):
    monkeypatch.setattr(sglang, "_post", refuse)
    monkeypatch.setattr(sglang, "EXIT_GRACE_S", 0.0)
    engine = SGLangEngine(process=Alive(), base_url="http://127.0.0.1:1", config={})
    with pytest.raises(sglang.urllib.error.URLError):
        call(engine)


class Dying:
    returncode = None

    def __init__(self):
        self.polls = 0

    def poll(self):
        self.polls += 1
        if self.polls >= 3:
            self.returncode = -9
        return self.returncode


@pytest.mark.parametrize("error", [sglang.http.client.RemoteDisconnected("closed without response"),
                                   ConnectionResetError("reset by peer"),
                                   sglang.http.client.IncompleteRead(b"partial")])
@pytest.mark.parametrize("call", [lambda engine: engine.reset_prefix_cache(),
                                  lambda engine: engine.run(Batch(prompts=["hello"], output_tokens=[4]))])
def test_a_server_that_dies_mid_request_is_a_lost_engine(monkeypatch, call, error):
    from gitm.engines.interface import EngineLost

    def drop(*args, **kwargs):
        raise error

    monkeypatch.setattr(sglang, "_post", drop)
    engine = SGLangEngine(process=Dying(), base_url="http://127.0.0.1:1", config={})
    with pytest.raises(EngineLost, match="exited with -9"):
        call(engine)


def test_a_dropped_request_to_a_server_that_is_still_up_is_not_a_lost_engine(monkeypatch):
    def drop(*args, **kwargs):
        raise sglang.http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(sglang, "_post", drop)
    monkeypatch.setattr(sglang, "EXIT_GRACE_S", 0.0)
    engine = SGLangEngine(process=Alive(), base_url="http://127.0.0.1:1", config={})
    with pytest.raises(sglang.http.client.IncompleteRead):
        engine.run(Batch(prompts=["hello"], output_tokens=[4]))


STATE_CACHE_LOG = (
    "[2026-11-29 03:32:11] max_running_requests is capped to 43 by the mamba state cache "
    "(max_mamba_cache_size=219, 5 state slots per request). To raise it: increase --mamba-full-memory-ratio\n"
    "[2026-11-29 03:32:11] Mamba Cache is allocated. max_mamba_cache_size: 219, conv_state size: 0.60GB, "
    "ssm_state size: 30.94GB \n"
    "[2026-11-29 03:32:12] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 574685, K size: 17.54 GB, "
    "V size: 17.54 GB\n")


def test_the_state_cache_is_read_from_the_server_log():
    state = sglang.state_cache_from_log(STATE_CACHE_LOG)
    assert (state.slots, state.slots_per_request, state.running_cap) == (219, 5, 43)
    assert state.gb == pytest.approx(31.54)
    assert state.gb_per_slot == pytest.approx(31.54 / 220)
    uncapped = sglang.state_cache_from_log(STATE_CACHE_LOG.split("\n", 1)[1])
    assert (uncapped.slots, uncapped.slots_per_request) == (219, None)
    assert sglang.state_cache_from_log("KV Cache is allocated. #tokens: 574685") is None


def test_launch_learns_the_state_slots_per_request_from_the_server_log(tmp_path, spawned, monkeypatch):
    monkeypatch.setattr(sglang, "wait_healthy", lambda url, process, timeout, log: log.write_text(STATE_CACHE_LOG))
    kind = SGLangKind(model="Qwen/Qwen3.8-27B", log_dir=tmp_path)
    assert kind.state_slots_per_request is None
    engine = kind.launch({})
    assert engine.state_cache.slots == 219
    assert kind.state_slots_per_request == 5
    assert "--max-mamba-cache-size" not in spawned[-1][0]


def test_a_model_without_a_state_cache_leaves_the_kind_alone(tmp_path, spawned):
    kind = SGLangKind(model="Qwen/Qwen3-8B", log_dir=tmp_path)
    engine = kind.launch({"max_num_seqs": 128})
    assert engine.state_cache is None
    assert kind.state_slots_per_request is None
    assert "--max-mamba-cache-size" not in spawned[-1][0]


def test_max_num_seqs_sizes_the_state_cache_once_the_slots_per_request_are_known():
    kind = SGLangKind(model="Qwen/Qwen3.8-27B", state_slots_per_request=5)
    argv = kind.launch_argv({"max_num_seqs": 86}, 30000)
    assert argv[argv.index("--max-running-requests") + 1] == "86"
    assert argv[argv.index("--max-mamba-cache-size") + 1] == "430"
    assert "--max-mamba-cache-size" not in kind.launch_argv({}, 30000)
    assert "--max-mamba-cache-size" not in kind.launch_argv({"max_num_batched_tokens": 4096,
                                                             "gpu_memory_utilization": 0.85}, 30000)


@pytest.mark.parametrize("extra", [("--max-mamba-cache-size", "192"), ("--max-mamba-cache-size=192",)])
def test_the_lever_replaces_a_state_cache_size_from_extra_args(extra):
    kind = SGLangKind(model="Qwen/Qwen3.8-27B", state_slots_per_request=5,
                      extra_args=("--attention-backend", "fa3", *extra))
    argv = kind.launch_argv({"max_num_seqs": 64}, 30000)
    assert argv.count("--max-mamba-cache-size") == 1
    assert argv[argv.index("--max-mamba-cache-size") + 1] == "320"
    assert "192" not in argv and "--max-mamba-cache-size=192" not in argv
    assert argv[argv.index("--attention-backend") + 1] == "fa3"
    untouched = kind.launch_argv({}, 30000)
    assert "192" in " ".join(untouched)


@pytest.mark.parametrize(("asked", "refused"), [(86, False), (172, True), (22, False)])
def test_a_state_cache_that_cannot_fit_is_refused_before_anything_launches(monkeypatch, asked, refused):
    info = {"internal_states": [{"memory_usage": {"kvcache": 35.08}}]}
    monkeypatch.setattr(sglang, "_get_json", lambda url, timeout=15.0: info)
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={},
                          state_cache=sglang.state_cache_from_log(STATE_CACHE_LOG))
    kind = SGLangKind(model="Qwen/Qwen3.8-27B", state_slots_per_request=5)
    reason = kind.rejects(engine, {"max_num_seqs": asked})
    assert (reason is not None) == refused
    if refused:
        assert "860 state cache slots" in reason and "66.6 GB" in reason


def test_no_state_cache_means_no_state_cache_refusal():
    engine = SGLangEngine(process=None, base_url="http://127.0.0.1:30000", config={})
    assert SGLangKind(model="Qwen/Qwen3-8B").rejects(engine, {"max_num_seqs": 4096}) is None
    assert SGLangKind(model="Qwen/Qwen3-8B", state_slots_per_request=5).rejects(engine, {"max_num_seqs": 4096}) is None


def test_a_baseline_the_state_cache_capped_is_recorded_at_the_cap(tmp_path, spawned, monkeypatch):
    log = STATE_CACHE_LOG.replace("capped to 43", "capped to 38").replace("=219", "=192").replace(": 219", ": 192")
    monkeypatch.setattr(sglang, "wait_healthy", lambda url, process, timeout, log_path: log_path.write_text(log))
    kind = SGLangKind(model="Qwen/Qwen3.8-27B", log_dir=tmp_path, extra_args=["--max-mamba-cache-size", "192"])
    engine = kind.launch({"max_num_seqs": 64})
    assert spawned[-1][0][-2:] == ["--max-mamba-cache-size", "192"]
    assert engine.config["max_num_seqs"] == 38
    kind.launch(kind.merge(engine.config, {}))
    assert spawned[-1][0][-2:] == ["--max-mamba-cache-size", "192"]
    kind.launch(kind.merge(engine.config, {"max_num_seqs": 76}))
    assert spawned[-1][0][-2:] == ["--max-mamba-cache-size", "380"]


UNCAPPED_LOG = STATE_CACHE_LOG.split("\n", 1)[1]


def write_logs(monkeypatch, logs):
    remaining = list(logs)
    monkeypatch.setattr(sglang, "wait_healthy",
                        lambda url, process, timeout, log_path: log_path.write_text(remaining.pop(0)))
    return remaining


def test_a_rollback_to_a_baseline_under_the_cap_keeps_the_pool_sglang_chose(tmp_path, spawned, monkeypatch):
    write_logs(monkeypatch, [UNCAPPED_LOG, UNCAPPED_LOG])
    kind = SGLangKind(model="Qwen/Qwen3.8-27B", log_dir=tmp_path)
    baseline = kind.launch({"max_num_seqs": 32})
    assert kind.state_baseline_slots == 219
    assert "--max-mamba-cache-size" not in spawned[-1][0]
    kind.state_slots_per_request = 5
    kind.launch(kind.merge(baseline.config, {}))
    assert "--max-mamba-cache-size" not in spawned[-1][0]
    argv = kind.launch_argv({"max_num_seqs": 64}, 30000)
    assert argv[-2:] == ["--max-mamba-cache-size", "320"]


def test_a_candidate_under_the_baseline_pool_is_still_sized_when_the_memory_setting_differs(tmp_path, spawned, monkeypatch):
    smaller = STATE_CACHE_LOG.replace("capped to 43", "capped to 39").replace("=219", "=195").replace(": 219", ": 195")
    write_logs(monkeypatch, [STATE_CACHE_LOG, smaller, smaller])
    info = {"version": "0.5.23", "internal_states": [{"memory_usage": {"kvcache": 35.08}}]}
    monkeypatch.setattr(sglang, "_get_json", lambda url, timeout=15.0: info)
    kind = SGLangKind(model="Qwen/Qwen3.8-27B", log_dir=tmp_path)
    baseline = kind.launch({"gpu_memory_utilization": 0.84})
    assert (kind.state_baseline_slots, kind.state_baseline_memory) == (219, 0.84)
    lower = kind.launch(kind.merge(baseline.config, {"gpu_memory_utilization": 0.8}))
    assert "--max-mamba-cache-size" not in spawned[-1][0]
    kind.launch(kind.merge(lower.config, {"max_num_seqs": 42}))
    assert spawned[-1][0][-2:] == ["--max-mamba-cache-size", "210"]
    assert kind.launch_argv({"gpu_memory_utilization": 0.84, "max_num_seqs": 42}, 30000).count("--max-mamba-cache-size") == 0
    assert kind.state_cache_slots({"gpu_memory_utilization": 0.8, "max_num_seqs": 42}) == 210
    assert kind.state_cache_refusal(lower, {"max_num_seqs": 42}) is None


def test_the_first_candidate_over_the_cap_is_relaunched_with_a_state_cache_that_fits_it(tmp_path, spawned, monkeypatch):
    sized = STATE_CACHE_LOG.split("\n", 1)[1].replace(": 219", ": 320")
    remaining = write_logs(monkeypatch, [UNCAPPED_LOG, STATE_CACHE_LOG, sized])
    info = {"version": "0.5.23", "internal_states": [{"memory_usage": {"kvcache": 35.08}}]}
    monkeypatch.setattr(sglang, "_get_json", lambda url, timeout=15.0: info)
    stopped = []
    monkeypatch.setattr(sglang, "stop_server", stopped.append)
    kind = SGLangKind(model="Qwen/Qwen3.8-27B", log_dir=tmp_path)
    kind.launch({"max_num_seqs": 32})
    assert kind.state_slots_per_request is None
    before = len(spawned)
    engine = kind.launch({"max_num_seqs": 64})
    assert len(spawned) == before + 2
    assert stopped == ["process"]
    assert "--max-mamba-cache-size" not in spawned[-2][0]
    assert spawned[-1][0][-2:] == ["--max-mamba-cache-size", "320"]
    assert engine.config["max_num_seqs"] == 64
    assert engine.state_cache.slots == 320
    assert remaining == []


def test_a_first_candidate_too_large_for_memory_stays_at_the_cap(tmp_path, spawned, monkeypatch):
    remaining = write_logs(monkeypatch, [UNCAPPED_LOG, STATE_CACHE_LOG])
    info = {"version": "0.5.23", "internal_states": [{"memory_usage": {"kvcache": 35.08}}]}
    monkeypatch.setattr(sglang, "_get_json", lambda url, timeout=15.0: info)
    kind = SGLangKind(model="Qwen/Qwen3.8-27B", log_dir=tmp_path)
    kind.launch({"max_num_seqs": 32})
    before = len(spawned)
    engine = kind.launch({"max_num_seqs": 172})
    assert len(spawned) == before + 1
    assert engine.config["max_num_seqs"] == 43
    assert remaining == []

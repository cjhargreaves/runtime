"""vLLM engine layer over the decode workload's build, with a fake vllm and no GPU."""

from __future__ import annotations

import dataclasses
import os
import sys
import types

import pytest

from gitm.engines import vllm as vllm_engine
from gitm.engines.contract import check_kind
from gitm.engines.interface import Batch, LaunchError, SleepableEngine
from gitm.tracer import injection

BATCH = Batch(prompts=[[1, 2, 3], [4, 5]], output_tokens=[8, 4], ignore_eos=True)


class FakeOutput:
    def __init__(self, length):
        self.outputs = [types.SimpleNamespace(token_ids=list(range(length)))]


class FakeSamplingParams:
    def __init__(self, max_tokens=0, temperature=0.0, ignore_eos=False):
        self.max_tokens = max_tokens
        self.ignore_eos = ignore_eos


class FakeLLM:
    built: list = []

    def __init__(self, model, **kwargs):
        if kwargs.get("kv_cache_dtype") == "broken":
            raise RuntimeError("no such dtype")
        self.model = model
        self.kwargs = kwargs
        self.max_num_seqs = kwargs.get("max_num_seqs", 256)
        self.env = {name: os.environ.get(name) for name in (injection.ENV_LIB, "VLLM_PORT")}
        self.generated = []
        self.shutdowns = 0
        self.naps = []
        FakeLLM.built.append(self)

    def get_tokenizer(self):
        return types.SimpleNamespace(vocab_size=32000)

    def generate(self, prompts, params):
        self.generated.append((prompts, params))
        many = params if isinstance(params, list) else [params] * len(prompts)
        return [FakeOutput(param.max_tokens) for param in many]

    def shutdown(self):
        self.shutdowns += 1

    def sleep(self, level):
        self.naps.append(("sleep", level))

    def wake_up(self):
        self.naps.append("wake")


@pytest.fixture
def kind(monkeypatch, tmp_path):
    from gitm.scheduler.loop import LoopConfig
    from gitm.workloads import get_factory

    fake = types.ModuleType("vllm")
    fake.LLM, fake.SamplingParams = FakeLLM, FakeSamplingParams
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setattr(vllm_engine, "installed_version", lambda: "0.30.0")
    monkeypatch.setenv(injection.ENV_LIB, "/x/libgitm_inject.so")
    monkeypatch.setenv(injection.ENV_OUT, str(tmp_path / "trace.jsonl"))
    monkeypatch.setenv("GITM_VLLM_PROMPTS", "2")
    monkeypatch.setenv("GITM_VLLM_MAX_TOKENS", "3")
    monkeypatch.setenv("GITM_VLLM_GPU_MEM", "0.45")
    for name in ("GITM_VLLM_SYNTHETIC", "GITM_VLLM_TRAFFIC", "GITM_VLLM_EXTRA_JSON",
                 "GITM_VLLM_ENFORCE_EAGER", "GITM_RESTART_MODE", "GITM_VLLM_NVTX", "VLLM_PORT"):
        monkeypatch.delenv(name, raising=False)
    FakeLLM.built = []
    return get_factory("vllm-decode")(LoopConfig(workload="vllm-decode")).kind


def test_the_adapter_passes_the_engine_contract(kind):
    passed = check_kind(kind, BATCH, "max_num_seqs", 128)
    assert len(passed) == 27


def test_base_config_is_what_the_workload_was_asked_for(kind):
    assert kind.base_config() == {"disable_log_stats": False, "gpu_memory_utilization": 0.45}


def test_an_untraced_launch_carries_no_tracer_and_its_own_port(kind):
    engine = kind.launch(kind.base_config())
    assert engine.llm.env[injection.ENV_LIB] is None
    assert engine.llm.env["VLLM_PORT"] is not None
    assert "enforce_eager" not in engine.llm.kwargs
    assert not engine.traced and not engine.labelled


def test_a_traced_launch_is_eager_and_labelled_but_keeps_the_asked_config(kind):
    engine = kind.launch(kind.base_config(), traced=True)
    assert engine.llm.env[injection.ENV_LIB] == "/x/libgitm_inject.so"
    assert engine.llm.kwargs["enforce_eager"] is True
    assert engine.llm.kwargs["enable_layerwise_nvtx_tracing"] is True
    assert engine.traced and engine.labelled
    assert engine.config == kind.base_config()
    assert kind.launch(engine.config).llm.kwargs == kind.base_config()


def test_labels_off_traces_without_layer_names(kind):
    engine = kind.launch(kind.base_config(), traced=True, labels=False)
    assert engine.traced and not engine.labelled
    assert engine.llm.kwargs["enable_layerwise_nvtx_tracing"] is False
    assert kind.launch(kind.base_config(), traced=True).labelled


def test_a_build_that_fails_is_a_launch_error(kind):
    with pytest.raises(LaunchError, match="no such dtype"):
        kind.launch(kind.merge(kind.base_config(), {"kv_cache_dtype": "broken"}))


def test_merge_nests_the_speculative_knob_and_refuses_unknown_ones(kind):
    merged = kind.merge(kind.base_config(), {"num_speculative_tokens": 4})
    assert merged["speculative_config"] == {"method": "ngram", "num_speculative_tokens": 4}
    with pytest.raises(ValueError, match="not_a_vllm_knob"):
        kind.merge(kind.base_config(), {"not_a_vllm_knob": 1})


def test_rejects_a_knob_whose_prerequisite_is_off(kind):
    engine = kind.launch(kind.base_config())
    assert "enable_chunked_prefill" in kind.rejects(engine, {"long_prefill_token_threshold": 512})
    assert kind.rejects(engine, {"max_num_seqs": 64}) is None


def test_run_sends_each_request_its_own_length(kind):
    engine = kind.launch(kind.base_config())
    result = engine.run(BATCH)
    prompts, params = engine.llm.generated[-1]
    assert prompts == [{"prompt_token_ids": [1, 2, 3]}, {"prompt_token_ids": [4, 5]}]
    assert [param.max_tokens for param in params] == [8, 4]
    assert all(param.ignore_eos for param in params)
    assert result.tokens == 12
    assert [record.n_output_tokens for record in result.requests] == [8, 4]


def test_text_prompts_go_through_as_text(kind):
    engine = kind.launch(kind.base_config())
    engine.run(Batch(prompts=["hello"], output_tokens=[3]))
    assert engine.llm.generated[-1][0] == ["hello"]


def test_stop_shuts_the_engine_down_once(kind):
    engine = kind.launch(kind.base_config())
    engine.stop()
    engine.stop()
    assert engine.llm.shutdowns == 1


def test_sleep_and_wake_reach_the_engine(kind):
    engine = kind.launch({**kind.base_config(), "enable_sleep_mode": True})
    assert isinstance(engine, SleepableEngine)
    engine.sleep()
    engine.wake()
    assert engine.llm.naps == [("sleep", 1), "wake"]


def test_an_engine_built_without_sleep_mode_refuses_to_sleep(kind):
    with pytest.raises(ValueError, match="enable_sleep_mode"):
        kind.launch(kind.base_config()).sleep()
    traced = kind.launch({**kind.base_config(), "enable_sleep_mode": True}, traced=True)
    assert "enable_sleep_mode" not in traced.llm.kwargs
    with pytest.raises(ValueError, match="traced"):
        traced.sleep()


def test_the_module_imports_without_vllm(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    assert vllm_engine.engine_arg_names() == frozenset()
    assert vllm_engine.VLLMKind(base={}, build=None, stop_llm=None, sampling_params=None).knob("block_size")


def test_the_engine_does_not_pass_unknown_attributes_to_vllm(kind):
    engine = kind.launch(kind.base_config())
    assert engine.llm.max_num_seqs == 256
    assert not hasattr(engine, "max_num_seqs")


def test_rejects_lets_a_change_turn_on_its_own_prerequisite(kind):
    engine = kind.launch(kind.base_config())
    assert kind.rejects(engine, {"long_prefill_token_threshold": 512,
                                 "enable_chunked_prefill": True}) is None


def test_another_vllm_version_is_refused_before_anything_is_built(kind):
    pinned = dataclasses.replace(kind, required_version=vllm_engine.VLLM_VERSION)
    built = len(FakeLLM.built)
    with pytest.raises(LaunchError, match="installed vLLM is 0.30.0, the loop is pinned to 0.31.0"):
        pinned.launch(pinned.base_config())
    assert len(FakeLLM.built) == built


def test_a_vllm_with_no_version_is_refused(kind, monkeypatch):
    monkeypatch.setattr(vllm_engine, "installed_version", lambda: "")
    pinned = dataclasses.replace(kind, required_version=vllm_engine.VLLM_VERSION)
    with pytest.raises(LaunchError, match="an unknown version"):
        pinned.launch(pinned.base_config())


def test_the_pinned_vllm_version_launches(kind, monkeypatch):
    monkeypatch.setattr(vllm_engine, "installed_version", lambda: vllm_engine.VLLM_VERSION)
    pinned = dataclasses.replace(kind, required_version=vllm_engine.VLLM_VERSION)
    assert pinned.launch(pinned.base_config()).version == "0.31.0"


@pytest.mark.parametrize(("setting", "installed", "required"), [(None, "0.31.0", "0.31.0"), ("0.30.0", "0.30.0", "0.30.0"),
                                                               ("", "9.9.9", None)])
def test_the_vllm_workload_reads_the_required_version(kind, monkeypatch, setting, installed, required):
    from gitm.scheduler.loop import LoopConfig
    from gitm.workloads import get_factory

    monkeypatch.setattr(vllm_engine, "installed_version", lambda: installed)
    if setting is None:
        monkeypatch.delenv("GITM_VLLM_VERSION")
    else:
        monkeypatch.setenv("GITM_VLLM_VERSION", setting)
    runner = get_factory("vllm-decode")(LoopConfig(workload="vllm-decode"))
    assert runner.kind.required_version == required
    assert runner.engine.version == installed


def test_the_vllm_workload_refuses_another_version_by_default(kind, monkeypatch):
    from gitm.scheduler.loop import LoopConfig
    from gitm.workloads import get_factory

    monkeypatch.delenv("GITM_VLLM_VERSION")
    with pytest.raises(LaunchError, match="pinned to 0.31.0"):
        get_factory("vllm-decode")(LoopConfig(workload="vllm-decode"))


def test_the_vllm_pin_matches_the_version_the_knob_table_was_read_from():
    from pathlib import Path

    import yaml

    import gitm.optimizer.knob_table as knob_table
    table = yaml.safe_load((Path(knob_table.__file__).parent / "knob_table.yaml").read_text())
    assert str(table["version"]["vllm"]) == vllm_engine.VLLM_VERSION

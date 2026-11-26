"""The engine contract, run on a fake engine, and shown to catch engines that break it."""

from __future__ import annotations

import ast
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from gitm.engines.contract import SCHEDULER_METRICS, check_kind
from gitm.engines.interface import Batch, Knob, RunResult, SleepableEngine
from gitm.tracer.vllm_stats import SchedulerSample

DEFAULTS = {"max_num_seqs": 256, "gpu_memory_utilization": 0.9}
BATCH = Batch(prompts=[[1, 2, 3], [4, 5]], output_tokens=[8, 4], ignore_eos=True)


class RestartOnly:
    def live_range(self, knob: str) -> None:
        return None

    def set_live(self, values: Mapping[str, Any]) -> Mapping[str, Any]:
        if values:
            raise ValueError(f"nothing changes live: {sorted(values)}")
        return {}

    def stop(self) -> None:
        pass


@dataclass
class FakeEngine:
    config: Mapping[str, Any]
    name: str = "fake"
    version: str = "1.0"
    traced: bool = False
    labelled: bool = False
    instance_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    stopped: int = 0

    def model_config(self) -> dict:
        return {"vocab_size": 32000}

    def knob_value(self, name: str) -> Any:
        return {**DEFAULTS, **self.config}[name]

    def scheduler_stats(self) -> SchedulerSample:
        return SchedulerSample(t_ns=0, num_running=0, num_waiting=0)

    def live_range(self, knob: str) -> tuple[Any, Any] | None:
        return None

    def set_live(self, values: Mapping[str, Any]) -> Mapping[str, Any]:
        if values:
            raise ValueError(f"fake changes nothing live: {sorted(values)}")
        return {}

    def run(self, batch: Batch) -> RunResult:
        return RunResult(tokens=sum(batch.output_tokens), wall_s=0.5)

    def reset_prefix_cache(self) -> None:
        pass

    def stop(self) -> None:
        self.stopped += 1


@dataclass
class FakeKind:
    name: str = "fake"
    metric_keys: Mapping[str, str] = field(
        default_factory=lambda: {name: f"fake:{name}" for name in SCHEDULER_METRICS})
    engine: type = FakeEngine
    launched: list = field(default_factory=list)

    def base_config(self) -> Mapping[str, Any]:
        return {}

    def knob(self, name: str) -> Knob | None:
        return Knob(name, DEFAULTS[name]) if name in DEFAULTS else None

    def merge(self, config: Mapping[str, Any], knobs: Mapping[str, Any]) -> Mapping[str, Any]:
        unknown = sorted(set(knobs) - set(DEFAULTS))
        if unknown:
            raise ValueError(f"no fake knob {unknown}")
        return {**config, **knobs}

    def rejects(self, engine: Any, knobs: Mapping[str, Any]) -> str | None:
        return None

    def launch(self, config: Mapping[str, Any], *, traced: bool = False,
               labels: bool = True) -> FakeEngine:
        engine = self.engine(config=dict(config), traced=traced, labelled=traced and labels)
        self.launched.append(engine)
        return engine


def test_a_conforming_engine_passes_every_check():
    kind = FakeKind()
    passed = check_kind(kind, BATCH, "max_num_seqs", 128)
    assert len(passed) == 27
    assert [engine.stopped for engine in kind.launched] == [2, 1]
    assert kind.launched[1].config == {"max_num_seqs": 128}


class WrappedConfig(FakeEngine):
    def model_config(self) -> dict:
        return {"architectures": ["KimiForConditionalGeneration"], "text_config": {"vocab_size": 163840}}


def test_a_config_with_its_shapes_under_text_config_passes():
    passed = check_kind(FakeKind(engine=WrappedConfig), BATCH, "max_num_seqs", 128)
    assert len(passed) == 27


class NoVocabSize(FakeEngine):
    def model_config(self) -> dict:
        return {"architectures": ["KimiForConditionalGeneration"], "text_config": {"hidden_size": 7168}}


def test_a_config_with_no_vocab_size_anywhere_fails():
    with pytest.raises(AssertionError, match="model_config has vocab_size"):
        check_kind(FakeKind(engine=NoVocabSize), BATCH, "max_num_seqs", 128)


def test_a_kind_with_its_own_metric_labels_fails_before_launch():
    kind = FakeKind(metric_keys={"num_running": "fake:running", "kv_cache_usage": "fake:kv"})
    with pytest.raises(AssertionError, match="metric_keys names every scheduler metric"):
        check_kind(kind, BATCH, "max_num_seqs", 128)
    assert kind.launched == []


class DropsTokens(FakeEngine):
    def run(self, batch: Batch) -> RunResult:
        return RunResult(tokens=sum(batch.output_tokens) - 1, wall_s=0.5)


class ReportsBuiltConfig(FakeEngine):
    def __init__(self, **fields: Any) -> None:
        super().__init__(**fields)
        self.config = {**self.config, "enforce_eager": True}


class NoneForUnknownKnob(FakeEngine):
    def knob_value(self, name: str) -> Any:
        return {**DEFAULTS, **self.config}.get(name)


class IgnoresLaunchedValue(FakeEngine):
    def knob_value(self, name: str) -> Any:
        return DEFAULTS[name]


class SilentSetLive(FakeEngine):
    def set_live(self, values: Mapping[str, Any]) -> Mapping[str, Any]:
        return {}


class SameInstance(FakeEngine):
    def __init__(self, **fields: Any) -> None:
        super().__init__(**fields)
        self.instance_id = "always-the-same"


class StopRaisesTwice(FakeEngine):
    def stop(self) -> None:
        if self.stopped:
            raise RuntimeError("already stopped")
        self.stopped += 1


@pytest.mark.parametrize(("broken", "message"), [
    (DropsTokens, "run generates every asked token"),
    (ReportsBuiltConfig, "config is what was launched"),
    (NoneForUnknownKnob, "knob_value refuses an unknown knob"),
    (IgnoresLaunchedValue, "knob_value reads the launched value"),
    (SilentSetLive, "a restart knob refuses set_live"),
    (SameInstance, "a new launch is a new instance"),
])
def test_the_contract_catches_a_broken_engine(broken, message):
    with pytest.raises(AssertionError, match=message):
        check_kind(FakeKind(engine=broken), BATCH, "max_num_seqs", 128)


def test_the_contract_catches_a_stop_that_is_not_safe_twice():
    with pytest.raises(RuntimeError, match="already stopped"):
        check_kind(FakeKind(engine=StopRaisesTwice), BATCH, "max_num_seqs", 128)


def test_the_contract_stops_the_engine_when_a_check_fails():
    kind = FakeKind(engine=DropsTokens)
    with pytest.raises(AssertionError):
        check_kind(kind, BATCH, "max_num_seqs", 128)
    assert kind.launched[0].stopped >= 1


def test_a_batch_needs_one_output_length_per_prompt():
    with pytest.raises(ValueError, match="2 prompts but 1 output lengths"):
        Batch(prompts=[[1], [2]], output_tokens=[4])


def test_sleep_is_optional_and_detected():
    class Sleeper(FakeEngine):
        def sleep(self) -> None:
            pass

        def wake(self) -> None:
            pass

        def sleep_host_room(self) -> None:
            return None

        def free_gpu_fraction(self, knobs: Mapping[str, Any]) -> None:
            return None

    assert isinstance(Sleeper(config={}), SleepableEngine)
    assert not isinstance(FakeEngine(config={}), SleepableEngine)


def test_the_loops_readers_ask_the_engine():
    from gitm.optimizer.vllm_knobs import get_knob, unmet_prerequisite
    from gitm.scheduler.loop import _hf_config_dict, _hf_config_from_engine
    from gitm.tracer.vllm_stats import read_scheduler_stats

    engine = FakeEngine(config={"max_num_seqs": 64})
    assert get_knob(engine, "max_num_seqs") == 64
    with pytest.raises(AttributeError):
        get_knob(engine, "enable_chunked_prefill")
    assert "unknown on this engine" in unmet_prerequisite(engine, "long_prefill_token_threshold")
    sample = read_scheduler_stats(engine, t_ns=7)
    assert (sample.t_ns, sample.num_running, sample.num_waiting) == (7, 0, 0)
    assert _hf_config_dict(_hf_config_from_engine(engine)) == {"vocab_size": 32000}


def test_an_engine_with_no_scheduler_reading_gives_no_sample():
    from gitm.tracer.vllm_stats import read_scheduler_stats

    class Blind(FakeEngine):
        def scheduler_stats(self) -> SchedulerSample:
            return SchedulerSample(t_ns=0)

    assert read_scheduler_stats(Blind(config={}), t_ns=7) is None


LOOP_PACKAGES = ("gitm.scheduler", "gitm.optimizer", "gitm.workloads", "gitm.planner", "gitm.agents")
ENGINES = Path(__file__).resolve().parents[2] / "gitm" / "engines"


def imported_modules(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return found


def loop_imports(path: Path, packages: tuple[str, ...]) -> list[str]:
    return sorted(module for module in imported_modules(path)
                  if any(module == package or module.startswith(f"{package}.") for package in packages))


@pytest.mark.parametrize("module", ["interface.py", "contract.py", "sglang.py"])
def test_the_interface_imports_nothing_from_the_loop(module):
    assert loop_imports(ENGINES / module, LOOP_PACKAGES) == []


def test_no_engine_module_imports_the_loop_that_drives_it():
    for path in sorted(ENGINES.glob("*.py")):
        assert loop_imports(path, ("gitm.scheduler",)) == [], path.name

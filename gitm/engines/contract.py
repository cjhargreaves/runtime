"""Checks every EngineKind must pass, on a fake in CI and on the real engine on a GPU node."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from gitm.engines.interface import Batch, EngineKind, RunResult
from gitm.tracer.vllm_stats import SchedulerSample

MISSING_KNOB = "gitm_contract_no_such_knob"
#: SchedulerSample fields read from an engine's metrics. metric_keys names each one.
SCHEDULER_METRICS = ("num_running", "num_waiting", "preemptions_cumulative", "gpu_cache_usage")


def check_kind(kind: EngineKind, batch: Batch, knob: str, value: Any) -> list[str]:
    passed: list[str] = []

    def ok(name: str, condition: bool, detail: Any = "") -> None:
        if not condition:
            raise AssertionError(f"{kind.name}: {name}: {detail}")
        passed.append(name)

    def raises(name: str, error: type[Exception], call: Any) -> None:
        try:
            call()
        except error:
            passed.append(name)
            return
        raise AssertionError(f"{kind.name}: {name}: did not raise {error.__name__}")

    missing = sorted(set(SCHEDULER_METRICS) - set(kind.metric_keys))
    ok("metric_keys names every scheduler metric", not missing, missing)
    base = kind.base_config()
    ok("base_config is a mapping", isinstance(base, Mapping), type(base))
    ok("the test knob exists", kind.knob(knob) is not None, knob)
    ok("an unknown knob is None", kind.knob(MISSING_KNOB) is None)
    raises("merge refuses an unknown knob", ValueError, lambda: kind.merge(base, {MISSING_KNOB: 1}))

    before = dict(base)
    changed = kind.merge(base, {knob: value})
    ok("merge leaves its input alone", dict(base) == before, dict(base))
    ok("merge returns a mapping", isinstance(changed, Mapping), type(changed))

    first = kind.launch(base)
    try:
        ok("engine name is the kind's", first.name == kind.name, first.name)
        ok("engine has a version", isinstance(first.version, str) and first.version != "", first.version)
        ok("engine has an instance id", isinstance(first.instance_id, str) and first.instance_id != "")
        ok("config is what was launched", dict(first.config) == dict(base), dict(first.config))
        ok("an untraced launch is untraced", first.traced is False and first.labelled is False)
        model_config = first.model_config()
        text_config = model_config.get("text_config")
        shapes = text_config if isinstance(text_config, Mapping) else model_config
        vocab_size = shapes.get("vocab_size")
        ok("model_config has vocab_size", isinstance(vocab_size, int), vocab_size)
        ok("scheduler_stats is a SchedulerSample", isinstance(first.scheduler_stats(), SchedulerSample))
        raises("knob_value refuses an unknown knob", KeyError, lambda: first.knob_value(MISSING_KNOB))
        ok("rejects nothing for no change", kind.rejects(first, {}) is None)
        ok("set_live of nothing changes nothing", dict(first.set_live({})) == {})
        if first.live_range(knob) is None:
            raises("a restart knob refuses set_live", ValueError, lambda: first.set_live({knob: value}))

        first.reset_prefix_cache()
        result = first.run(batch)
        ok("run returns a RunResult", isinstance(result, RunResult), type(result))
        wanted = sum(batch.output_tokens)
        if batch.ignore_eos:
            ok("run generates every asked token", result.tokens == wanted, f"{result.tokens} != {wanted}")
        else:
            ok("run generates tokens", 0 < result.tokens <= wanted, result.tokens)
        ok("run is timed", result.wall_s > 0, result.wall_s)
        ok("request records are all or none", len(result.requests) in (0, len(batch.prompts)),
           len(result.requests))
    finally:
        first.stop()
    first.stop()
    passed.append("stop twice is safe")
    ok("config is readable after stop", dict(first.config) == dict(base))

    second = kind.launch(changed)
    try:
        ok("a new launch is a new instance", second.instance_id != first.instance_id)
        ok("config is the merged one", dict(second.config) == dict(changed), dict(second.config))
        ok("knob_value reads the launched value", second.knob_value(knob) == value, second.knob_value(knob))
    finally:
        second.stop()
    return passed

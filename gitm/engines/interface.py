"""The engine interface the loop talks to, launch-only (docs/engine_interface.md)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from gitm.tracer.vllm_stats import RequestRecord, SchedulerSample


class EngineError(RuntimeError):
    pass


class LaunchError(EngineError):
    pass


class EngineLost(EngineError):
    pass


class EngineTimeout(EngineLost):
    """An engine call ran past its deadline and the engine's processes were killed.

    The engine it was raised for is gone: a candidate that timed out is a failed
    candidate, and a baseline that timed out leaves nothing to measure against.
    """


@dataclass(frozen=True)
class Knob:
    name: str
    default: Any


@dataclass(frozen=True)
class Batch:
    prompts: Sequence[str] | Sequence[Sequence[int]]
    output_tokens: Sequence[int]
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if len(self.prompts) != len(self.output_tokens):
            raise ValueError(f"{len(self.prompts)} prompts but {len(self.output_tokens)} output lengths")


@dataclass(frozen=True)
class RunResult:
    tokens: int
    wall_s: float
    requests: Sequence[RequestRecord] = ()


class Engine(Protocol):
    name: str
    version: str
    instance_id: str
    config: Mapping[str, Any]

    def model_config(self) -> dict: ...

    def knob_value(self, name: str) -> Any: ...

    def scheduler_stats(self) -> SchedulerSample: ...

    def live_range(self, knob: str) -> tuple[Any, Any] | None: ...

    def set_live(self, values: Mapping[str, Any]) -> Mapping[str, Any]: ...


class OwnedEngine(Engine, Protocol):
    traced: bool
    labelled: bool

    def run(self, batch: Batch) -> RunResult: ...

    def reset_prefix_cache(self) -> None: ...

    def stop(self) -> None: ...


@runtime_checkable
class SleepableEngine(Protocol):
    def sleep(self) -> None: ...

    def wake(self) -> None: ...

    def sleep_host_room(self) -> tuple[int, int] | None: ...

    def free_gpu_fraction(self, knobs: Mapping[str, Any]) -> float | None: ...


class EngineKind(Protocol):
    name: str
    metric_keys: Mapping[str, str]

    def base_config(self) -> Mapping[str, Any]: ...

    def knob(self, name: str) -> Knob | None: ...

    def merge(self, config: Mapping[str, Any], knobs: Mapping[str, Any]) -> Mapping[str, Any]: ...

    def rejects(self, engine: Engine, knobs: Mapping[str, Any]) -> str | None: ...

    def launch(self, config: Mapping[str, Any], *, traced: bool = False,
               labels: bool = True) -> OwnedEngine: ...

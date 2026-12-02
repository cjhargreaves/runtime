"""vLLM behind the engine interface: the in-process LLM the decode workload builds."""

from __future__ import annotations

import dataclasses
import importlib.metadata
import os
import time
import uuid
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from gitm import workloads
from gitm.engines.interface import Batch, Engine, Knob, LaunchError, RunResult
from gitm.optimizer import vllm_knobs
from gitm.tracer.vllm_stats import (
    _METRIC_FIELDS,
    SchedulerSample,
    read_scheduler_stats,
    request_records_from_outputs,
)

VLLM_METRIC_KEYS: dict[str, str] = {sample_field: metric for metric, sample_field in _METRIC_FIELDS.items()}

HF_CONFIG_PATHS = (
    "llm_engine.model_config.hf_config",
    "llm_engine.vllm_config.model_config.hf_config",
    "model_config.hf_config",
)


VLLM_VERSION = "0.31.0"


def installed_version() -> str:
    try:
        return importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return ""


def engine_arg_names() -> frozenset[str]:
    try:
        from vllm.engine.arg_utils import EngineArgs
    except ImportError:
        return frozenset()
    return frozenset(arg.name for arg in dataclasses.fields(EngineArgs))


def hf_config(llm: Any) -> Any:
    for path in HF_CONFIG_PATHS:
        found = llm
        for attr in path.split("."):
            found = getattr(found, attr, None)
            if found is None:
                break
        if found is not None:
            return found
    return None


def spawn_hint(error: Exception) -> str:
    text = str(error)
    if "<stdin>" not in text and "spawn" not in text.lower() and "run_path" not in text:
        return ""
    return (". The entrypoint is not spawn-safe: run gitm from an importable script guarded by "
            "`if __name__ == \"__main__\":` (not `python -c` or a stdin heredoc), "
            "or avoid initializing CUDA in the parent process")


def plain(config: Any) -> dict:
    return config.to_dict() if hasattr(config, "to_dict") else dict(vars(config))


@dataclass
class VLLMEngine:
    llm: Any
    config: Mapping[str, Any] | None
    sampling_params: Callable[..., Any]
    stop_llm: Callable[[Any], None]
    name: str = "vllm"
    version: str = ""
    instance_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    stopped: bool = False

    @property
    def traced(self) -> bool:
        return bool(getattr(self.llm, "gitm_traced", False))

    @property
    def labelled(self) -> bool:
        return bool(getattr(self.llm, "gitm_labelled", False))

    def worker_pids(self) -> set[int]:
        return set(getattr(self.llm, "gitm_worker_pids", ()) or ())

    def watched(self, call: Callable[[], Any], what: str, timeout_var: str, default_s: float) -> Any:
        return workloads._with_watchdog(call, what=what,
                                        timeout_s=workloads._timeout_s(timeout_var, default_s),
                                        pids=self.worker_pids)

    def model_config(self) -> dict:
        config = hf_config(self.llm)
        if config is None:
            return {"vocab_size": workloads._vocab_size(self.llm)}
        raw = plain(config)
        for nested in ("quantization_config", "text_config"):
            if raw.get(nested) is not None and not isinstance(raw[nested], dict):
                raw[nested] = plain(raw[nested])
        return raw

    def knob_value(self, name: str) -> Any:
        try:
            return vllm_knobs.get_knob(self.llm, name)
        except AttributeError as error:
            raise KeyError(name) from error

    def scheduler_stats(self) -> SchedulerSample:
        t_ns = time.monotonic_ns()
        return read_scheduler_stats(self.llm, t_ns=t_ns) or SchedulerSample(t_ns=t_ns)

    def live_range(self, knob: str) -> tuple[Any, Any] | None:
        return None

    def set_live(self, values: Mapping[str, Any]) -> Mapping[str, Any]:
        if values:
            raise ValueError(f"the in-process vLLM engine changes no knob without a restart: {sorted(values)}")
        return {}

    def run(self, batch: Batch) -> RunResult:
        prompts = [prompt if isinstance(prompt, str) else {"prompt_token_ids": list(prompt)}
                   for prompt in batch.prompts]
        params = [self.sampling_params(max_tokens=length, temperature=0.0, ignore_eos=batch.ignore_eos)
                  for length in batch.output_tokens]
        started = time.perf_counter()
        outputs = self.watched(lambda: self.llm.generate(prompts, params), "decode",
                               "GITM_DECODE_TIMEOUT_S", 1800.0)
        tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
        workloads.sync_device()
        wall_s = time.perf_counter() - started
        return RunResult(tokens=tokens, wall_s=wall_s, requests=request_records_from_outputs(outputs))

    def reset_prefix_cache(self) -> None:
        workloads._cold_prefix_cache(self.llm)

    def stop(self) -> None:
        if self.stopped:
            return
        self.stopped = True
        try:
            self.stop_llm(self.llm)
        except Exception as error:
            warnings.warn(f"gitm: vLLM engine did not stop cleanly: {error}", RuntimeWarning, stacklevel=2)

    def sleep(self) -> None:
        if self.traced:
            raise ValueError("a traced engine is built without sleep mode")
        if not (self.config or {}).get("enable_sleep_mode"):
            raise ValueError("the engine was not built with enable_sleep_mode=True")
        self.watched(lambda: self.llm.sleep(level=1), "engine sleep", "GITM_SLEEP_TIMEOUT_S", 900.0)

    def wake(self) -> None:
        self.watched(self.llm.wake_up, "engine wake-up", "GITM_SLEEP_TIMEOUT_S", 900.0)

    def sleep_host_room(self) -> tuple[int, int] | None:
        headroom = workloads._host_headroom_bytes()
        infos = workloads._nvml_memory_infos(dict(self.config))
        if headroom is None or not infos:
            return None
        return headroom, sum(info.used for info in infos)

    def free_gpu_fraction(self, knobs: Mapping[str, Any]) -> float | None:
        config = {**self.config, **vllm_knobs.engine_kwargs(dict(knobs), self.config)}
        infos = workloads._nvml_memory_infos(config)
        if not infos:
            return None
        return min(info.free / info.total for info in infos)


def attached(llm: Any) -> VLLMEngine:
    return VLLMEngine(llm=llm, config=None, sampling_params=None, stop_llm=lambda llm: None,
                      version=installed_version())


@dataclass
class VLLMKind:
    base: Mapping[str, Any]
    build: Callable[..., Any]
    stop_llm: Callable[[Any], None]
    sampling_params: Callable[..., Any]
    tracing: bool = False
    required_version: str | None = VLLM_VERSION
    name: str = "vllm"
    metric_keys: Mapping[str, str] = field(default_factory=lambda: dict(VLLM_METRIC_KEYS))

    def base_config(self) -> Mapping[str, Any]:
        return dict(self.base)

    def knob(self, name: str) -> Knob | None:
        known = (vllm_knobs.resolve_knob(name) is not None or name in vllm_knobs._NESTED_KNOBS
                 or name in engine_arg_names())
        return Knob(name=name, default=None) if known else None

    def merge(self, config: Mapping[str, Any], knobs: Mapping[str, Any]) -> Mapping[str, Any]:
        unknown = sorted(name for name in knobs if self.knob(name) is None)
        if unknown:
            raise ValueError(f"no vLLM knob {unknown}")
        return {**config, **vllm_knobs.engine_kwargs(dict(knobs), config)}

    def rejects(self, engine: Engine, knobs: Mapping[str, Any]) -> str | None:
        llm = getattr(engine, "llm", None)
        for name in knobs:
            reason = vllm_knobs.unmet_prerequisite(llm, name)
            turned_on_here = any(needle in name.lower() and prerequisite in knobs
                                 for needle, prerequisite in vllm_knobs.KNOB_PREREQUISITES)
            if reason and not turned_on_here:
                return reason
        for name, value in knobs.items():
            reason = vllm_knobs.active_conflict(llm, name, value)
            if reason:
                return reason
        return None

    def launch(self, config: Mapping[str, Any], *, traced: bool = False,
               labels: bool = True) -> VLLMEngine:
        version = installed_version()
        if self.required_version and version != self.required_version:
            raise LaunchError(f"the installed vLLM is {version or 'an unknown version'}, "
                              f"the loop is pinned to {self.required_version}")
        requested = dict(config)
        eager = traced and self.tracing
        os.environ["VLLM_PORT"] = str(workloads._free_port())
        try:
            llm = self.build({**requested, "enforce_eager": True} if eager else dict(requested),
                             traced=traced, labels=labels)
        except Exception as error:
            raise LaunchError(f"vLLM did not start: {error}{spawn_hint(error)}") from error
        return VLLMEngine(llm=llm, config=requested, sampling_params=self.sampling_params,
                          stop_llm=self.stop_llm, version=version)

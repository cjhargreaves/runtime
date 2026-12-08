"""SGLang behind the engine interface: knobs, metric keys, launch and the owned server."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gitm.engines.interface import (
    Batch,
    Engine,
    EngineLost,
    EngineTimeout,
    Knob,
    LaunchError,
    RunResult,
)
from gitm.serve.metrics import parse_prometheus
from gitm.serve.model_config import resolve_config_path
from gitm.serve.vllm import shutdown
from gitm.tracer import injection
from gitm.tracer.vllm_stats import RequestRecord, SchedulerSample

SGLANG_FLAGS: dict[str, str] = {
    "max_num_seqs": "--max-running-requests",
    "max_num_batched_tokens": "--chunked-prefill-size",
    "gpu_memory_utilization": "--mem-fraction-static",
}

SGLANG_METRIC_KEYS: dict[str, str] = {
    "num_running": "sglang:num_running_reqs",
    "num_waiting": "sglang:num_queue_reqs",
    "gpu_cache_usage": "sglang:token_usage",
    "preemptions_cumulative": "sglang:num_retracted_requests_total",
    "time_to_first_token": "sglang:time_to_first_token_seconds",
    "time_per_output_token": "sglang:request_time_per_output_token_seconds",
}

RETRACTED_NOW = "sglang:num_retracted_reqs"

STATE_CACHE_FLAG = "--max-mamba-cache-size"
STATE_CAP_LINE = re.compile(r"capped to (\d+) by the mamba state cache "
                            r"\(max_mamba_cache_size=\d+, (\d+) state slots per request\)")
STATE_POOL_LINE = re.compile(r"Mamba Cache is allocated\. max_mamba_cache_size: (\d+), "
                             r"conv_state size: ([\d.]+)GB, ssm_state size: ([\d.]+)GB")


@dataclass(frozen=True)
class StateCache:
    slots: int
    gb: float
    slots_per_request: int | None = None
    running_cap: int | None = None

    @property
    def gb_per_slot(self) -> float:
        return self.gb / (self.slots + 1)


def state_cache_from_log(text: str) -> StateCache | None:
    pools = STATE_POOL_LINE.findall(text)
    if not pools:
        return None
    slots, conv_gb, ssm_gb = pools[-1]
    cap = STATE_CAP_LINE.search(text)
    return StateCache(slots=int(slots), gb=float(conv_gb) + float(ssm_gb),
                      slots_per_request=int(cap.group(2)) if cap else None,
                      running_cap=int(cap.group(1)) if cap else None)


def without_flag(args: Sequence[str], flag: str) -> list[str]:
    kept: list[str] = []
    skip = False
    for arg in args:
        if skip:
            skip = False
        elif arg == flag:
            skip = True
        elif not arg.startswith(f"{flag}="):
            kept.append(arg)
    return kept


GROUP_EXIT_TIMEOUT_S = 30.0


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("", 0))
        return int(listener.getsockname()[1])


def wait_healthy(base_url: str, process: subprocess.Popen, timeout_s: float, log_path: Path) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = log_path.read_text(errors="replace")[-2000:] if log_path.exists() else ""
            raise RuntimeError(f"the server exited with {process.returncode} before it was healthy. "
                               f"Last log lines:\n{tail}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2.0)
    raise RuntimeError(f"the server was not healthy after {timeout_s:.0f}s, see {log_path}")


def stop_server(process: subprocess.Popen) -> None:
    group = process.pid
    shutdown(process)
    with contextlib.suppress(OSError):
        os.killpg(group, signal.SIGKILL)
    deadline = time.monotonic() + GROUP_EXIT_TIMEOUT_S
    while time.monotonic() < deadline:
        process.poll()
        try:
            os.killpg(group, 0)
        except OSError:
            return
        time.sleep(0.1)


EXIT_GRACE_S = 5.0
CALL_ERRORS = (OSError, http.client.HTTPException)


def server_exited(process: Any, grace_s: float = 0.0) -> bool:
    poll = getattr(process, "poll", None)
    if poll is None:
        return False
    deadline = time.monotonic() + grace_s
    while poll() is None:
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def rank0_lines(text: str) -> str:
    return "\n".join(line for line in text.splitlines()
                     if ("tp_rank=" not in line or 'tp_rank="0"' in line)
                     and ("priority=" not in line or 'priority=""' in line))


def sample_from_metrics(text: str, t_ns: int) -> SchedulerSample:
    families = parse_prometheus(rank0_lines(text))

    def read(key: str) -> float | None:
        return families.get(SGLANG_METRIC_KEYS[key])

    running, waiting = read("num_running"), read("num_waiting")
    preemptions = read("preemptions_cumulative")
    if preemptions is None and RETRACTED_NOW in families:
        preemptions = 0.0
    return SchedulerSample(
        t_ns=t_ns,
        num_running=None if running is None else int(running),
        num_waiting=None if waiting is None else int(waiting),
        preemptions_cumulative=None if preemptions is None else int(preemptions),
        gpu_cache_usage=read("gpu_cache_usage"),
    )


def request_records(metas: Sequence[Mapping[str, Any]]) -> list[RequestRecord]:
    timing = ("request_received_ts", "first_token_latency", "e2e_latency", "completion_tokens")
    if not all(key in meta for meta in metas for key in timing):
        return []
    return [RequestRecord(arrival_wall_s=meta["request_received_ts"],
                          first_token_wall_s=meta["request_received_ts"] + meta["first_token_latency"],
                          finished_wall_s=meta["request_received_ts"] + meta["e2e_latency"],
                          n_output_tokens=meta["completion_tokens"]) for meta in metas]


def _get_json(url: str, timeout: float = 15.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def _post(url: str, body: Mapping[str, Any] | None = None, *, timeout: float | None) -> bytes:
    data = json.dumps(body or {}).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


@dataclass
class SGLangEngine:
    process: subprocess.Popen
    base_url: str
    config: Mapping[str, Any]
    revision: str = "main"
    decode_timeout_s: float | None = None
    name: str = "sglang"
    version: str = ""
    traced: bool = False
    labelled: bool = False
    instance_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    stopped: bool = False
    state_cache: StateCache | None = None

    def kv_cache_gb(self) -> float | None:
        states = _get_json(f"{self.base_url}/get_server_info").get("internal_states") or [{}]
        value = (states[0].get("memory_usage") or {}).get("kvcache")
        return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None

    def knob_value(self, name: str) -> Any:
        server_arg = SGLANG_FLAGS[name].lstrip("-").replace("-", "_")
        info = _get_json(f"{self.base_url}/get_server_info")
        value = info[server_arg]
        if name == "max_num_seqs":
            states = info.get("internal_states") or [{}]
            effective = states[0].get("effective_max_running_requests_per_dp")
            if isinstance(effective, int) and effective > 0 and (value is None or effective < value):
                value = effective
        if value is None:
            raise KeyError(name)
        return value

    def model_config(self) -> dict:
        model_path = _get_json(f"{self.base_url}/get_model_info")["model_path"]
        config_path = resolve_config_path(model_path, dict(os.environ), revision=self.revision)
        if config_path is None:
            raise FileNotFoundError(f"no config.json found for {model_path}")
        return json.loads(config_path.read_text())

    def scheduler_stats(self) -> SchedulerSample:
        with urllib.request.urlopen(f"{self.base_url}/metrics", timeout=15.0) as response:
            text = response.read().decode("utf-8", "replace")
        return sample_from_metrics(text, time.monotonic_ns())

    def live_range(self, knob: str) -> tuple[Any, Any] | None:
        return None

    def set_live(self, values: Mapping[str, Any]) -> Mapping[str, Any]:
        if values:
            raise ValueError(f"SGLang changes no lever without a restart: {sorted(values)}")
        return {}

    def run(self, batch: Batch) -> RunResult:
        prompts = [prompt if isinstance(prompt, str) else list(prompt) for prompt in batch.prompts]
        prompt_field = "text" if prompts and isinstance(prompts[0], str) else "input_ids"
        body = {
            prompt_field: prompts,
            "sampling_params": [{"max_new_tokens": length, "temperature": 0.0,
                                 "ignore_eos": batch.ignore_eos} for length in batch.output_tokens],
        }
        timeout = self.decode_timeout_s
        started = time.monotonic()
        try:
            outputs = json.loads(_post(f"{self.base_url}/generate", body, timeout=timeout))
        except CALL_ERRORS as error:
            if not isinstance(getattr(error, "reason", error), TimeoutError):
                if server_exited(self.process, EXIT_GRACE_S):
                    raise EngineLost(f"the SGLang server exited with {self.process.returncode} "
                                     "during a decode") from error
                raise
            self.stop()
            raise EngineTimeout(f"decode ran past {timeout:g}s, the SGLang server was stopped") from error
        wall_s = time.monotonic() - started
        metas = [output["meta_info"] for output in outputs]
        return RunResult(tokens=sum(meta["completion_tokens"] for meta in metas), wall_s=wall_s,
                         requests=request_records(metas))

    def reset_prefix_cache(self) -> None:
        try:
            _post(f"{self.base_url}/flush_cache", timeout=60.0)
        except CALL_ERRORS as error:
            if server_exited(self.process, EXIT_GRACE_S):
                raise EngineLost(f"the SGLang server exited with {self.process.returncode}") from error
            raise

    def stop(self) -> None:
        if self.stopped:
            return
        self.stopped = True
        stop_server(self.process)


@dataclass
class SGLangKind:
    model: str
    revision: str = "main"
    tp: int = 1
    mem_fraction_static: float | None = None
    extra_args: Sequence[str] = ()
    trust_remote_code: bool = False
    ready_timeout_s: float = 3600.0
    decode_timeout_s: float | None = None
    log_dir: Path = Path(".")
    state_slots_per_request: int | None = None
    state_baseline_slots: int | None = None
    state_baseline_memory: float | None = None
    name: str = "sglang"
    metric_keys: Mapping[str, str] = field(default_factory=lambda: dict(SGLANG_METRIC_KEYS))
    #: The deployment's own lever values, by knob name: the baseline every candidate
    #: changes one thing on top of (as VLLMKind.base).
    base: Mapping[str, Any] = field(default_factory=dict)

    def base_config(self) -> Mapping[str, Any]:
        return dict(self.base)

    def knob(self, name: str) -> Knob | None:
        return Knob(name=name, default=None) if name in SGLANG_FLAGS else None

    def refusal(self, config: Mapping[str, Any]) -> str | None:
        unknown = sorted(set(config) - set(SGLANG_FLAGS))
        if unknown:
            return f"no SGLang lever for {unknown}"
        if ("max_num_batched_tokens" in config and "gpu_memory_utilization" not in config
                and self.mem_fraction_static is None):
            return ("changing max_num_batched_tokens needs mem_fraction_static pinned, "
                    "or SGLang shrinks the KV cache on its own")
        return None

    def merge(self, config: Mapping[str, Any], knobs: Mapping[str, Any]) -> Mapping[str, Any]:
        unknown = sorted(set(knobs) - set(SGLANG_FLAGS))
        if unknown:
            raise ValueError(f"no SGLang lever for {unknown}")
        return {**config, **knobs}

    def rejects(self, engine: Engine, knobs: Mapping[str, Any]) -> str | None:
        return self.refusal({**engine.config, **knobs}) or self.state_cache_refusal(engine, knobs)

    def state_cache_slots(self, config: Mapping[str, Any]) -> int | None:
        if "max_num_seqs" not in config or not self.state_slots_per_request:
            return None
        slots = int(config["max_num_seqs"]) * self.state_slots_per_request
        if (self.state_baseline_slots is not None and slots <= self.state_baseline_slots
                and self.memory_fraction(config) == self.state_baseline_memory):
            return None
        return slots

    def memory_fraction(self, config: Mapping[str, Any]) -> float | None:
        return config.get("gpu_memory_utilization", self.mem_fraction_static)

    def state_cache_refusal(self, engine: Engine, knobs: Mapping[str, Any]) -> str | None:
        slots = self.state_cache_slots({**getattr(engine, "config", {}), **knobs})
        now = getattr(engine, "state_cache", None)
        if slots is None or now is None or slots <= now.slots:
            return None
        kv_gb = engine.kv_cache_gb()
        if kv_gb is None:
            return None
        needed, room = slots * now.gb_per_slot, now.gb + kv_gb
        if needed < room:
            return None
        return (f"max_num_seqs {knobs['max_num_seqs']} needs {slots} state cache slots, about "
                f"{needed:.1f} GB, and the state cache and KV cache together have {room:.1f} GB")

    def launch_argv(self, config: Mapping[str, Any], port: int) -> list[str]:
        if any(arg == "--revision" or arg.startswith("--revision=") for arg in self.extra_args):
            raise ValueError("set the model revision with SGLangKind.revision, not extra_args, "
                             "so model_config() reads the same checkpoint the server loads")
        owned = sorted(flag for flag in SGLANG_FLAGS.values()
                       if any(arg == flag or arg.startswith(f"{flag}=") for arg in self.extra_args))
        if owned:
            raise ValueError(f"{owned} are levers the loop sets, pass them in the launch config, "
                             "not extra_args, so engine.config names what the server runs")
        refusal = self.refusal(config)
        if refusal:
            raise ValueError(refusal)
        values = dict(config)
        if "gpu_memory_utilization" not in values and self.mem_fraction_static is not None:
            values["gpu_memory_utilization"] = self.mem_fraction_static
        argv = [sys.executable, "-m", "sglang.launch_server", "--model-path", self.model,
                "--revision", self.revision,
                "--tp", str(self.tp), "--port", str(port), "--enable-metrics"]
        if self.trust_remote_code:
            argv.append("--trust-remote-code")
        for knob_name, value in values.items():
            argv += [SGLANG_FLAGS[knob_name], str(value)]
        slots = self.state_cache_slots(values)
        if slots is None:
            return argv + list(self.extra_args)
        return argv + without_flag(self.extra_args, STATE_CACHE_FLAG) + [STATE_CACHE_FLAG, str(slots)]

    def launch(self, config: Mapping[str, Any], *, traced: bool = False,
               labels: bool = True) -> SGLangEngine:
        traced = traced and injection.active()
        port = free_port()
        base_url = f"http://127.0.0.1:{port}"
        log_path = Path(self.log_dir) / f"sglang_{port}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            argv = self.launch_argv(config, port)
        except ValueError as error:
            raise LaunchError(str(error)) from error
        if traced:
            argv.append("--disable-cuda-graph")
        with (open(log_path, "w") as log_file,
              contextlib.nullcontext() if traced else injection.untraced_env()):
            process = subprocess.Popen(argv, stdout=log_file, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        engine = SGLangEngine(process=process, base_url=base_url, config=dict(config),
                              revision=self.revision, traced=traced,
                              decode_timeout_s=self.decode_timeout_s)
        resize = False
        try:
            wait_healthy(base_url, process, self.ready_timeout_s, log_path)
            engine.version = str(_get_json(f"{base_url}/get_server_info").get("version", ""))
            engine.state_cache = state_cache_from_log(log_path.read_text(errors="replace"))
            resize = self.learn_state_cache(engine)
        except Exception as error:
            engine.stop()
            raise LaunchError(f"SGLang did not start: {error}") from error
        except BaseException:
            engine.stop()
            raise
        if resize:
            engine.stop()
            return self.launch(config, traced=traced, labels=labels)
        return engine

    def learn_state_cache(self, engine: SGLangEngine) -> bool:
        state = engine.state_cache
        if state is None:
            return False
        baseline = self.state_baseline_slots is None
        if baseline:
            self.state_baseline_slots = state.slots
            self.state_baseline_memory = self.memory_fraction(engine.config)
        if not state.slots_per_request:
            return False
        unsized = self.state_slots_per_request is None
        self.state_slots_per_request = state.slots_per_request
        asked = engine.config.get("max_num_seqs", 0)
        if not state.running_cap or asked <= state.running_cap:
            return False
        if unsized and not baseline and self.state_cache_refusal(engine, {"max_num_seqs": asked}) is None:
            return True
        engine.config["max_num_seqs"] = state.running_cap
        return False

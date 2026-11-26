# Engine interface

The smallest set of methods and fields that both vLLM and SGLang can provide. The loop only talks to the engine through these, so it never has to know which engine it is running.

Derived from the vLLM-assumption list (ENG-68), getting SGLang through the loop (ENG-67), and Sebastian's review on this PR.

## Scope

GitM launches and owns the server. Attaching to a server someone else started is out of scope for the MVP.

## The interface

The code is `gitm/engines/interface.py`.

```python
@dataclass(frozen=True)
class Knob:
    name: str
    default: Any


@dataclass(frozen=True)
class Batch:
    prompts: Sequence[str] | Sequence[Sequence[int]]
    output_tokens: Sequence[int]
    ignore_eos: bool = False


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
```

| Piece | What the loop gets |
|---|---|
| `EngineKind` | One per engine. Its knobs, its metric names, and a way to launch it |
| `EngineKind.base_config` | The config the first engine of a run launches with |
| `EngineKind.knob` | The engine's own default for a catalogue lever, or `None` if the engine has no such lever |
| `EngineKind.merge` | A config with catalogue knob values applied. Raises `ValueError` for a knob the engine lacks. Does not change its input |
| `EngineKind.rejects` | Why these knob values cannot go on this engine, or `None`. Asked before anything is stopped or launched |
| `EngineKind.metric_keys` | The engine's name for each metric the loop reads |
| `EngineKind.launch` | Start an engine with a config and get back an `OwnedEngine`. Raises `LaunchError` when the config does not start, or is not ready within `GITM_BUILD_TIMEOUT_S` (3600 s, 0 turns it off), with nothing left running |
| `Engine.config` | The config that was asked for at launch, unchanged. Still readable after `stop`. `kind.launch(engine.config)` builds the same engine again |
| `Engine.knob_value` | The value the running engine resolved for a knob, defaults included. Raises `KeyError` when it cannot say, never returns a guess |
| `Engine.model_config` | The model's `config.json`. A multimodal checkpoint keeps its shapes under `text_config`, and the loop reads them there. An engine without a `config.json` returns the keys the loop reads, `vocab_size` at least |
| `Engine.scheduler_stats` | Running and queued requests, KV usage, preemptions. A field is `None` where the engine lacks it |
| `Engine.live_range` | The range a knob can move to without a restart, or `None` if it needs a restart |
| `Engine.set_live` | Change knobs on the running server. An empty mapping reverts them. Raises `ValueError` for a knob that needs a restart |
| `OwnedEngine.traced` | The kernel tracer is attached to this engine |
| `OwnedEngine.labelled` | The trace also names the layer each kernel ran in. The loop asks for `labels=False` after a labelled run fails |
| `OwnedEngine.run` | Send every prompt at once and wait for all of them. `tokens` is output tokens, `wall_s` covers the generation only. Raises if any request fails. Raises `EngineTimeout` when the decode runs past `GITM_DECODE_TIMEOUT_S` (1800 s, 0 turns it off), and the engine is stopped by then |
| `OwnedEngine.reset_prefix_cache` | After it, the next `run` reuses nothing from earlier runs |
| `OwnedEngine.stop` | Shut the engine down and free its GPUs. Never raises, safe to call twice |
| `SleepableEngine` | Optional. An engine that can give up its GPU memory and take it back without a rebuild. `sleep` raises when this engine cannot sleep |
| `SleepableEngine.sleep_host_room` | Host memory still free and what one sleeping engine takes, in bytes, or `None` when it cannot be read |
| `SleepableEngine.free_gpu_fraction` | The free fraction of the GPUs an engine with these knobs would use, or `None` when it cannot be read |

## How the loop uses it

| The loop needs | It calls |
|---|---|
| The opening engine, traced | `kind.launch(kind.base_config(), traced=True)` |
| The same engine without layer names, after a labelled run fails | `kind.launch(engine.config, traced=True, labels=False)` |
| An untraced baseline for the A/B | `kind.launch(engine.config)` |
| A candidate | `kind.launch(kind.merge(engine.config, knobs))` |
| A measurement | `engine.reset_prefix_cache()`, then `engine.run(batch)`, then `tokens / wall_s` |
| A knob change with no restart | `engine.set_live(knobs)` when every knob has a `live_range`. To undo it the loop sets the values `engine.knob_value` read before the change |
| To let an engine go | `engine.stop()` |

A workload that builds an engine hands the loop three things on its runner: `engine`, `kind` and `batch`. `gitm/workloads.py` does this for `vllm-decode`.

## Adding an engine

1. Write `gitm/engines/<name>.py` with a kind and an engine that have the members above.
2. Run `gitm.engines.contract.check_kind(kind, batch, knob, value)` on it. It launches the engine twice and checks each promise in the table. `tests/loop/test_engine_contract.py` shows it on a fake engine, `tests/loop/test_vllm_engine.py` on vLLM, `tests/loop/test_sglang_engine.py` on SGLang.
3. Run the same check on a GPU node against the real engine.

## Which loop takes which type

| Loop | Takes | Why |
|---|---|---|
| Online | `Engine` | It tunes a server that is already serving traffic. It may read stats and change knobs live, but never run batches, flush the cache or stop the server |
| Offline | `OwnedEngine` | It runs its own batches, so it needs `run`, `reset_prefix_cache` and `stop` |

- `EngineKind.launch()` is the only way to start an engine. Nothing else builds an `Engine` or `OwnedEngine`.
- With `attach()` gone, this split is the only reason there are two protocols.
- The online loop never calls `launch()`. The shared entry point (ENG-73) launches the server and passes it to the online loop typed as `Engine`. The entry point keeps the `OwnedEngine` and is the one that stops it.

## How each engine fills it in

| Method or field | vLLM | SGLang |
|---|---|---|
| `knob` | `vllm_knobs.py` and vLLM's `EngineArgs` | `max_num_seqs` → `--max-running-requests`, `max_num_batched_tokens` → `--chunked-prefill-size`, `gpu_memory_utilization` → `--mem-fraction-static` |
| `metric_keys` | `vllm:` names | `sglang:` names (ENG-127, ENG-233) |
| `live_range` | `None` for every lever on the in-process engine. vLLM reads them when the engine is built | `None` for every lever. Stock SGLang 0.5.23 changes none of them without a restart |
| `reset_prefix_cache` | vLLM's reset call | `/flush_cache` |
| `launch` | an in-process `vllm.LLM`, built by the `vllm-decode` workload | `sglang.launch_server` |
| `SleepableEngine` | yes, when built with `enable_sleep_mode` | no |

## Stays engine-specific

Each engine keeps its own:

- Launch flags
- Metric names
- Where each knob lives
- Environment variables (`VLLM_*`)
- CUDA build checks
- Side effects of a knob. Raising SGLang's `--chunked-prefill-size` lowers `--mem-fraction-static` on its own unless the launch pins it

## TensorRT-LLM

TensorRT-LLM would be a third `EngineKind`. `launch` runs `trtllm-serve`, which serves the same OpenAI API. `metric_keys` maps its `trtllm_` metric names, which it serves at `/prometheus/metrics`. Settings such as max batch size are set at launch, so `live_range` returns `None` for them and the loop changes them by launching again, the same way it does for SGLang.

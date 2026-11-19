# Engine interface

The smallest set of methods and fields that both vLLM and SGLang can provide. The loop only talks to the engine through these, so it never has to know which engine it is running.

Derived from the vLLM-assumption list (ENG-68), getting SGLang through the loop (ENG-67), and Sebastian's review on this PR.

## Scope

GitM launches and owns the server. Attaching to a server someone else started is out of scope for the MVP.

## The interface

```python
@dataclass(frozen=True)
class Knob:
    name: str
    default: Any


class Engine(Protocol):
    name: str
    version: str
    instance_id: str
    config: Mapping[str, Any]

    def model_config(self) -> dict: ...
    def scheduler_stats(self) -> SchedulerSample: ...
    def live_range(self, knob: str) -> tuple[Any, Any] | None: ...
    def set_live(self, values: Mapping[str, Any]) -> Mapping[str, Any]: ...


class OwnedEngine(Engine, Protocol):
    def run(self, batch: Batch) -> RunResult: ...
    def reset_prefix_cache(self) -> None: ...
    def stop(self) -> None: ...


class EngineKind(Protocol):
    name: str
    metric_keys: Mapping[str, str]

    def knob(self, name: str) -> Knob | None: ...
    def launch(self, config: Mapping[str, Any], *, traced: bool = False) -> OwnedEngine: ...
```

| Piece | What the loop gets |
|---|---|
| `EngineKind` | One per engine. Its knobs, its metric names, and a way to launch it |
| `EngineKind.knob` | The engine's own default for a catalogue lever, or `None` if the engine has no such lever |
| `EngineKind.metric_keys` | The engine's name for each metric the loop reads |
| `EngineKind.launch` | Start the server with a config and get back an `OwnedEngine` |
| `Engine.config` | The catalogue knob values the server was launched with |
| `Engine.scheduler_stats` | Running and queued requests, KV usage, preemptions. A field is `None` where the engine lacks it |
| `Engine.live_range` | The range a knob can move to without a restart, or `None` if it needs a restart |
| `Engine.set_live` | Change knobs on the running server. An empty mapping reverts them |
| `OwnedEngine.run` | Run a batch and get back tokens, wall time and request records |
| `OwnedEngine.reset_prefix_cache` | Empty the prefix cache between measurements |
| `OwnedEngine.stop` | Shut the server down |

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
| `knob` | `vllm_knobs.py` | `max_num_seqs` → `--max-running-requests`, `max_num_batched_tokens` → `--chunked-prefill-size`, `gpu_memory_utilization` → `--mem-fraction-static` |
| `metric_keys` | `vllm:` names | `sglang:` names (ENG-127, ENG-233) |
| `live_range` | the levers from ENG-94 (#227), down from the launch value only | `None` for every lever. Stock SGLang 0.5.23 changes none of them without a restart |
| `reset_prefix_cache` | vLLM's reset call | `/flush_cache` |
| `launch` | `vllm serve` | `sglang.launch_server` |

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

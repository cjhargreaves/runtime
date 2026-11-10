# vLLM assumptions in the loop

| # | File | Function / line | Assumption | Engine-specific or common loop |
|---|---|---|---|---|
| 1 | `gitm/serve/discover.py` | `is_vllm_server` (77), `find_vllm_pids` (210) | A server to attach to is a `vllm serve` process; SGLang servers are never found | Engine-specific |
| 2 | `gitm/scheduler/loop.py` | `_run_loop` workload checks (1163, 1171) | Every accepted workload takes the catalogue path built for `vllm-decode`. The curated labels in `_REMOVED_WORKLOADS` are rejected, and without a caller-supplied runner the workload must be in `gitm.workloads.registered()`; both fail before the health check | Common loop |
| 3 | `gitm/scheduler/loop.py` | `_run_loop` (1153) | With no workload given, the workload is `vllm-decode` | Common loop |
| 4 | `gitm/kernels/spec.py` | `Applicability.workloads` (18) | A lever with no `workloads` set applies to `vllm-decode` only | Common loop |
| 5 | `gitm/kernels/library.yaml` | every lever's `applicability.workloads` | Levers are gated to `vllm-decode` | Common loop |
| 6 | `gitm/optimizer/vllm_knobs.py` | `get_knob` (178), `set_knob` (199) | Knob names map to vLLM config paths on a live `LLM` object, e.g. `scheduler_config.max_num_seqs` | Engine-specific |
| 7 | `gitm/tracer/vllm_stats.py` | `_metrics_scheduler_stats` (344), imported by `loop.py` (116) | Scheduler state is read in-process through vLLM's `LLM.get_metrics()` | Engine-specific, called from common loop |
| 8 | `gitm/workloads.py` | `_vllm_decode_factory` (817) | The engine is a vLLM `LLM` built inside the loop's own process | Engine-specific |
| 9 | `gitm/scheduler/loop.py` | `_engine_arg_default` (236) | A knob's baseline default comes from vLLM's `EngineArgs` | Engine-specific, called from common loop |
| 10 | `gitm/scheduler/loop.py` | `_hf_config_from_engine` (552) | The model config is read off vLLM engine paths like `llm_engine.model_config.hf_config` | Engine-specific, called from common loop |
| 11 | `gitm/scheduler/loop.py` | report summary (2597) | The run report labels every library run "vLLM decode" | Common loop |
| 12 | `gitm/scheduler/loop.py` | no-trace diagnostic (3165) | The fix it suggests is raising `GITM_VLLM_PROMPTS` / `GITM_VLLM_MAX_TOKENS` | Common loop |
| 13 | `gitm/optimizer/apply.py` | imports `get_knob`, `set_knob` (36) | Live apply and rollback read and set knobs through `vllm_knobs` | Engine-specific, called from common loop |
| 14 | `gitm/serve/metrics.py` | metric name table (33-35) | Prometheus names are vLLM's (`vllm:prompt_tokens_total`, `vllm:request_success_total`, ...) | Engine-specific |
| 15 | `gitm/serve/vllm.py` | whole module | Launching and driving a server means `vllm serve` | Engine-specific |
| 16 | `gitm/serve/attach.py` | `attach_checks` (100), `_port_from_cmdline` (77) | Attach targets a vLLM server and reads its port off a `vllm serve` command line | Engine-specific |
| 17 | `gitm/traffic/replay.py`, `gitm/traffic/runner.py` | `VLLM_MIN_VERSION` (replay 52) | Traffic replay runs `vllm bench serve` and needs vLLM >= 0.23.0 for its `timed_trace` dataset | Engine-specific |
| 18 | `gitm/cli.py` | `_run_propose` (515) | `gitm propose` loads levers for `vllm-decode` only | Common loop |
| 19 | `gitm/cuda_env.py` | `vllm_cuda_major` (170) | The CUDA build check reads vLLM's compiled extension | Engine-specific |
| 20 | `gitm/tracer/injection.py` | `AMD_PROCESS_ENV` (68) | Worker start method is set with vLLM's `VLLM_WORKER_MULTIPROC_METHOD` | Engine-specific |

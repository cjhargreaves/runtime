# Data tables

Two kinds of table decide what the collector reads: the **alias tables** (engine metric names) and the **DCGM field table** (GPU fields). Both are JSON files in `data/`, found beside the binary unless `--aliases` or `--gpu-fields` names another. They are read once at startup, so an edit takes effect on the next start and needs no rebuild.

## Alias tables (`vllm_aliases.json`, `sglang_aliases.json`)

An alias table maps the names an engine exposes to the keys the collector stores, and says how to read each one.

```json
{
  "engine": "vllm",
  "prefixes": ["vllm:", "vllm_"],
  "entries": [
    {"core_key": "vllm.num_requests_running", "shape": "gauge", "cadence": "1hz",
     "spellings": ["num_requests_running"]},
    {"core_key": "gen_ai.client.token.usage", "shape": "counter", "cadence": "per_window_delta",
     "spellings": [
       {"name": "prompt_tokens_total", "attributes": {"token_type": "prompt"}},
       {"name": "generation_tokens_total", "attributes": {"token_type": "generation"}}
     ]}
  ]
}
```

| Field | Meaning |
| -- | -- |
| `engine` | `vllm` or `sglang`; must equal the engine detected at attach, or the collector exits 2 |
| `prefixes` | spellings of the family prefix; every spelling is matched under every prefix (so the `vllm:` and older `vllm_` forms both work) |
| `core_key` | the key stored in `metrics.key` |
| `shape` | `gauge`, `counter`, `histogram`, `histogram_sum_count` or `info`; this alone decides how rows are produced (see windows-and-rows.md) |
| `cadence` | required, but descriptive only: no code reads it |
| `spellings` | the bare family names, without prefix. A string, or `{name, attributes}` to add fixed attributes to the rows of that spelling. Several spellings may map to one key (older and newer names, or `token_type` variants) |

Matching rules:

- A sample name is looked up exactly: `prefix + spelling`. For `histogram` and `histogram_sum_count` entries the loader registers `_bucket`, `_sum` and `_count` of every spelling.
- Two entries claiming the same full name is a load error.
- `model_name` is dropped from attributes; every other label is kept.
- A name with no entry is "unmapped": for vLLM it is recorded once per start as `vllm.unmapped.<name>`; for SGLang it is ignored.

### vLLM entries (20; `data/vllm_aliases.json`)

| Core key | Shape | Spellings |
| -- | -- | -- |
| `vllm.num_requests_running` | gauge | `num_requests_running` |
| `vllm.num_requests_waiting` | gauge | `num_requests_waiting` |
| `vllm.num_requests_waiting_by_reason` | gauge | `num_requests_waiting_by_reason` |
| `vllm.kv_cache_usage_perc` | gauge | `kv_cache_usage_perc`, `gpu_cache_usage_perc` |
| `gen_ai.client.token.usage` | counter | `prompt_tokens_total` (`token_type=prompt`), `generation_tokens_total` (`token_type=generation`) |
| `vllm.prompt_tokens_by_source` | counter | `prompt_tokens_by_source_total` |
| `vllm.prefix_cache_queries` | counter | `prefix_cache_queries_total`, `prefix_cache_queries` |
| `vllm.prefix_cache_hits` | counter | `prefix_cache_hits_total`, `prefix_cache_hits` |
| `vllm.num_preemptions` | counter | `num_preemptions_total` |
| `gen_ai.server.request.count` | counter | `request_success_total` |
| `gen_ai.server.time_to_first_token` | histogram | `time_to_first_token_seconds` |
| `vllm.inter_token_latency` | histogram | `inter_token_latency_seconds` |
| `vllm.request_queue_time` | histogram | `request_queue_time_seconds` |
| `vllm.request_prompt_tokens` | histogram | `request_prompt_tokens` |
| `vllm.request_generation_tokens` | histogram | `request_generation_tokens` |
| `vllm.request_prefill_time` | histogram_sum_count | `request_prefill_time_seconds` |
| `gen_ai.server.time_per_output_token` | histogram_sum_count | `request_time_per_output_token_seconds`, `time_per_output_token_seconds` |
| `vllm.e2e_request_latency` | histogram_sum_count | `e2e_request_latency_seconds` |
| `vllm.request_prefill_kv_computed_tokens` | histogram_sum_count | `request_prefill_kv_computed_tokens` |
| `vllm.cache_config_info` | info | `cache_config_info` |

### SGLang entries (12; `data/sglang_aliases.json`)

| Core key | Shape | Spellings |
| -- | -- | -- |
| `sglang.num_running_reqs` | gauge | `num_running_reqs` |
| `sglang.num_queue_reqs` | gauge | `num_queue_reqs` |
| `sglang.radix_cache_hit_rate` | gauge | `cache_hit_rate` |
| `sglang.request_count` | counter | `num_requests_total` |
| `sglang.token_usage` | counter | `prompt_tokens_total` (`token_type=prompt`), `generation_tokens_total` (`token_type=generation`) |
| `sglang.cached_tokens` | counter | `cached_tokens_total` |
| `sglang.time_to_first_token` | histogram | `time_to_first_token_seconds` |
| `sglang.inter_token_latency` | histogram | `inter_token_latency_seconds` |
| `sglang.e2e_request_latency` | histogram | `e2e_request_latency_seconds` |
| `sglang.queue_time` | histogram | `queue_time_seconds` |
| `sglang.request_prompt_tokens` | histogram | `prompt_tokens_histogram` |
| `sglang.request_generation_tokens` | histogram | `generation_tokens_histogram` |

SGLang must run with `--enable-metrics` for `/metrics` to exist. Its names carry extra labels (`engine_type`, `tp_rank`, `pp_rank`, `moe_ep_rank`, `is_streaming`); they are kept as attributes.

### Adding or fixing a name

1. Find the missing name: for vLLM, `select key from metrics where host_name = '<label>' and key like 'vllm.unmapped.%'`. For SGLang read the engine's `/metrics` directly.
2. Add the bare name to an existing entry's `spellings`, or add an entry with a `core_key`, a `shape` and a `cadence`. Choose the shape from the Prometheus type: gauge, counter, or histogram (use `histogram_sum_count` to keep sum and count only and drop the buckets).
3. Copy the file next to the binary and restart the collector.

## DCGM field table (`dcgm_fields.json`)

```json
{"fields": [
  {"id": 1002, "core_key": "nvidia.sm_active", "shape": "gauge", "meaning": "..."},
  {"id": 1420, "core_key": "nvidia.throttle_time", "shape": "counter", "attributes": {"reason": "sw_power_cap"}, "meaning": "..."}
]}
```

| Field | Meaning |
| -- | -- |
| `id` | the DCGM field id; listing one id twice is a load error |
| `core_key` | the key stored in `metrics.key` |
| `shape` | `gauge` (stored as read) or `counter` (stored as a per-window delta) |
| `entity` | optional: `gpu` (default; one value per GPU) or `link` (one value per NVLink of each GPU) |
| `every` | optional, default 1: a gauge is stored on every Nth tick; ignored for counters |
| `attributes` | optional fixed attributes added to every row of this field |
| `meaning` | free text; not read by the collector |

### Current fields (19; none is a `link` field)

| DCGM id | Core key | Shape | Notes |
| -- | -- | -- | -- |
| 100 | `nvidia.sm_clock` | gauge | SM clock, MHz |
| 112 | `nvidia.throttle_reasons` | gauge | throttle bitmask, un-normalised |
| 203 | `hw.gpu.utilization` | gauge | a kernel was running, percent; not a saturation measure |
| 155 | `hw.gpu.power` | gauge | watts |
| 150 | `hw.gpu.temperature` | gauge | die, degrees C |
| 140 | `nvidia.hbm_temperature` | gauge | HBM, degrees C |
| 1001 | `nvidia.gr_engine_active` | gauge | profiling: graphics engine active fraction |
| 1002 | `nvidia.sm_active` | gauge | profiling: fraction of time an SM had a warp resident |
| 1004 | `nvidia.tensor_pipe_active` | gauge | profiling: tensor pipe active fraction |
| 1005 | `nvidia.dram_active` | gauge | profiling: DRAM interface active fraction |
| 1011 | `nvidia.nvlink.tx_bytes_per_s` | gauge | profiling: total over all of the GPU's links, bytes per second |
| 1012 | `nvidia.nvlink.rx_bytes_per_s` | gauge | same, receive |
| 310 | `nvidia.ecc_volatile_sbe` | counter | single-bit ECC errors |
| 311 | `nvidia.ecc_volatile_dbe` | counter | double-bit ECC errors |
| 1420 to 1424 | `nvidia.throttle_time` | counter | nanoseconds throttled, one id per reason: `sw_power_cap`, `sync_boost`, `sw_thermal_slowdown`, `hw_thermal_slowdown`, `hw_power_brake_slowdown` (attribute `reason`) |

The profiling fields (1001 to 1012) read DCGM's profiling counters. A DCGM profiling watch and a CUPTI profiling session can contend for the same hardware; the collector never pauses or resumes DCGM profiling (that is not built).

### How the DCGM source works (`dcgm_gpu_source.cpp`)

- It connects to an **existing** `nv-hostengine` (`--dcgm-host`, default `localhost`; the usual port is 5555) and never starts or stops one.
- It enumerates the GPUs DCGM supports. If the table has `link` fields it also enumerates NVLinks that are up or down; with none, startup logs `0 NVLink entities`.
- It creates a GPU group and a field group named `gitm-gpu-<pid>` / `gitm-gpu-fields-<pid>` (and `gitm-link-...` when needed), and watches them at one update per tick, keeping 30 s or 4 samples of cache. These are destroyed on exit.
- Every tick it reads the latest cached value of every field for every GPU in one call. A value with a non-OK status, or DCGM's "blank" marker (not supported, not permitted, or not sampled yet; the first sample of a profiling field is always blank), is skipped. If the call itself fails, the tick has no GPU data and `gpu_read_failures` is incremented.
- The DCGM client library must match the host engine's version (4.7.1 on the H200 nodes).

### Adding a DCGM field

Add an entry with the field's id (check it against `dcgm_fields.h` for the DCGM version on the node), a `core_key`, and a `shape`; copy the file next to the binary and restart. A field the GPU does not support simply yields no rows.

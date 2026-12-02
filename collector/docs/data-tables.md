# Data tables

Four kinds of table decide what the collector reads and stores: the **alias tables** (engine metric names), **signal names** (the stored keys), the **engine-log tables** (log lines, with `--engine-log`) and the **DCGM field table** (GPU fields). All are JSON files in `data/`, found beside the binary; only the alias and DCGM tables can be replaced by a flag (`--aliases`, `--gpu-fields`). They are read once at startup, so an edit takes effect on the next start and needs no rebuild.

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
| `core_key` | the engine's key; `signal_names.json` maps it to the key stored in `metrics.key` (without that file it is stored as is) |
| `shape` | `gauge`, `gauge_on_change`, `counter`, `histogram`, `histogram_sum_count` or `info`; this alone decides how rows are produced (see windows-and-rows.md) |
| `unprefixed` | optional, default false: the spellings are full names the engine exposes without its prefix (`process_start_time_seconds`, `http_requests_total`) |
| `cadence` | required, but descriptive only: no code reads it |
| `spellings` | the bare family names, without prefix. A string, or `{name, attributes}` to add fixed attributes to the rows of that spelling. Several spellings may map to one key (older and newer names, or `token_type` variants) |

Matching rules:

- A sample name is looked up exactly: `prefix + spelling`, or the spelling alone for an `unprefixed` entry. For `histogram` and `histogram_sum_count` entries the loader registers `_bucket`, `_sum` and `_count` of every spelling.
- Two entries claiming the same full name is a load error.
- `model_name` is dropped from attributes; every other label is kept, then reshaped by the signal's ops and renamed or dropped per `signal_names.json` `attributes`.
- A name with no entry is "unmapped": it is recorded once per start as `<engine>.unmapped.<name>` (`vllm.unmapped.` or `sglang.unmapped.`).

### vLLM entries (34; `data/vllm_aliases.json`)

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
| `vllm.prompt_tokens_cached` | counter | `prompt_tokens_cached_total` |
| `vllm.estimated_flops_per_gpu` | counter | `estimated_flops_per_gpu_total` |
| `vllm.estimated_read_bytes_per_gpu` | counter | `estimated_read_bytes_per_gpu_total` |
| `vllm.estimated_write_bytes_per_gpu` | counter | `estimated_write_bytes_per_gpu_total` |
| `gen_ai.server.request.count` | counter | `request_success_total` |
| `gen_ai.server.time_to_first_token` | histogram | `time_to_first_token_seconds` |
| `vllm.inter_token_latency` | histogram | `inter_token_latency_seconds` |
| `vllm.request_queue_time` | histogram | `request_queue_time_seconds` |
| `vllm.request_prompt_tokens` | histogram | `request_prompt_tokens` |
| `vllm.request_generation_tokens` | histogram | `request_generation_tokens` |
| `vllm.request_num_preemptions` | histogram | `request_num_preemptions` |
| `vllm.iteration_tokens` | histogram | `iteration_tokens_total` |
| `vllm.request_prefill_time` | histogram_sum_count | `request_prefill_time_seconds` |
| `vllm.request_decode_time` | histogram_sum_count | `request_decode_time_seconds` |
| `vllm.request_inference_time` | histogram_sum_count | `request_inference_time_seconds` |
| `vllm.kv_block_lifetime` | histogram | `kv_block_lifetime_seconds` (with `--kv-cache-metrics`; sampled) |
| `vllm.kv_block_idle_before_evict` | histogram | `kv_block_idle_before_evict_seconds` (same) |
| `vllm.kv_block_reuse_gap` | histogram | `kv_block_reuse_gap_seconds` (same) |
| `gen_ai.server.time_per_output_token` | histogram | `request_time_per_output_token_seconds`, `time_per_output_token_seconds` |
| `vllm.e2e_request_latency` | histogram | `e2e_request_latency_seconds` |
| `vllm.request_prefill_kv_computed_tokens` | histogram_sum_count | `request_prefill_kv_computed_tokens` |
| `vllm.cache_config_info` | info | `cache_config_info` |
| `vllm.process_start_time` | gauge_on_change | `process_start_time_seconds` (unprefixed): the API server's start time, so a new value marks an engine restart |
| `vllm.http_requests` | counter | `http_requests_total` (unprefixed; labels `handler`, `method`, `status`) |
| `vllm.process_cpu_seconds` | counter | `process_cpu_seconds_total` (unprefixed; the API server process) |

### SGLang entries (38; `data/sglang_aliases.json`)

| Core key | Shape | Spellings |
| -- | -- | -- |
| `sglang.num_running_reqs` | gauge | `num_running_reqs` |
| `sglang.num_queue_reqs` | gauge | `num_queue_reqs` |
| `sglang.radix_cache_hit_rate` | gauge | `cache_hit_rate` |
| `sglang.kv_token_usage` | gauge | `token_usage` (KV-cache fullness, 0 to 1; not the token counters below) |
| `sglang.kv_used_tokens` | gauge | `kv_used_tokens` |
| `sglang.kv_available_tokens` | gauge | `kv_available_tokens` |
| `sglang.kv_evictable_tokens` | gauge | `kv_evictable_tokens` |
| `sglang.num_retracted_reqs` | gauge | `num_retracted_reqs` |
| `sglang.kv_cache_memory_gb`, `sglang.weight_memory_gb`, `sglang.graph_memory_gb` | gauge_on_change | `kv_cache_memory_usage_gb`, `weight_memory_usage_gb`, `graph_memory_usage_gb` (by `phase`); per TP rank |
| `sglang.max_total_num_tokens` | gauge_on_change | `max_total_num_tokens` (KV-cache capacity in tokens) |
| `sglang.context_len` | gauge_on_change | `context_len` (the resolved max context; `context_length` in server args is `null` unless set) |
| `sglang.request_count` | counter | `num_requests_total` |
| `sglang.token_usage` | counter | `prompt_tokens_total` (`token_type=prompt`), `generation_tokens_total` (`token_type=generation`) |
| `sglang.cached_tokens` | counter | `cached_tokens_total` |
| `sglang.http_requests` | counter | `http_requests_total` (label `endpoint`) |
| `sglang.http_responses` | counter | `http_responses_total` (labels `endpoint`, `status_code`) |
| `sglang.scheduler_process_cpu_seconds` | counter | `scheduler_process_cpu_seconds_total` (per TP rank) |
| `sglang.process_cpu_seconds` | counter | `process_cpu_seconds_total` (label `component`) |
| `sglang.estimated_flops_per_gpu` | counter | `estimated_flops_per_gpu_total` (with `--enable-mfu-metrics`) |
| `sglang.estimated_read_bytes_per_gpu` | counter | `estimated_read_bytes_per_gpu_total` (same) |
| `sglang.estimated_write_bytes_per_gpu` | counter | `estimated_write_bytes_per_gpu_total` (same) |
| `sglang.cuda_graph_passes` | counter | `cuda_graph_passes_total` (label `mode`) |
| `sglang.realtime_tokens` | counter | `realtime_tokens_total` (label `mode`: `prefill_compute`, `prefill_cache`, `decode`) |
| `sglang.scheduler_stage_seconds` | counter | `scheduler_stage_seconds_total` (label `category`) |
| `sglang.scheduler_idle_seconds` | counter | `scheduler_idle_seconds_total` |
| `sglang.evicted_tokens` | counter | `evicted_tokens_total` |
| `sglang.prefill_effective_tokens` | counter | `prefill_effective_tokens_total` (by `mode`: `input`, `device_hit`, `host_hit`, `storage_hit`) |
| `sglang.time_to_first_token` | histogram | `time_to_first_token_seconds` |
| `sglang.inter_token_latency` | histogram | `inter_token_latency_seconds` |
| `sglang.e2e_request_latency` | histogram | `e2e_request_latency_seconds` |
| `sglang.queue_time` | histogram | `queue_time_seconds` |
| `sglang.time_per_output_token` | histogram | `request_time_per_output_token_seconds` |
| `sglang.per_stage_req_latency` | histogram_sum_count | `per_stage_req_latency_seconds` (label `stage`) |
| `sglang.eviction_duration` | histogram_sum_count | `eviction_duration_seconds` |
| `sglang.request_prompt_tokens` | histogram | `prompt_tokens_histogram` |
| `sglang.request_generation_tokens` | histogram | `generation_tokens_histogram` |

SGLang must run with `--enable-metrics` for `/metrics` to exist. All names were checked against SGLang 0.5.23's live page (job 809, `--enable-mfu-metrics`). Its memory gauges and `context_len` are constant after startup and repeated per TP rank, so they are `gauge_on_change`. Its names carry extra labels (`engine_type`, `tp_rank`, `pp_rank`, `moe_ep_rank`, `is_streaming`); they are stored renamed (`gen_ai.server.tp_rank`, …, `gen_ai.request.stream`), and `engine_type` is dropped (Signal names, Attribute names).

### Adding or fixing a name

1. Find the missing name: `select key from metrics where host_name = '<label>' and key like '<engine>.unmapped.%'` (`vllm` or `sglang`).
2. Add the bare name to an existing entry's `spellings`, or add an entry with a `core_key`, a `shape` and a `cadence`. Choose the shape from the Prometheus type: gauge, counter, or histogram (use `histogram_sum_count` to keep sum and count only and drop the buckets).
3. Give a new `vllm.`/`sglang.` core key an entry in `signal_names.json`, or the collector exits 1 at startup.
4. Copy the files next to the binary and restart the collector.

## Signal names (`signal_names.json`)

The key every engine signal is stored under, so no engine-specific name reaches the store and one query reads a signal from vLLM or SGLang. A signal both engines expose has one key with both sides; a signal one engine exposes has an OTel-style key with one side. The alias tables are not involved: they still map an engine's own metric names onto its core keys, and this table then maps those core keys (and the engine-log row keys) onto shared ones.

```json
{"signals": [
  {"key": "gen_ai.server.requests.running", "shape": "gauge", "unit": "requests",
   "vllm": "vllm.num_requests_running", "sglang": "sglang.num_running_reqs"},
  {"key": "gen_ai.server.kv_cache.capacity", "shape": "gauge_on_change", "unit": "tokens",
   "vllm": {"info": "vllm.cache_config_info", "label": "kv_cache_size_tokens"}, "sglang": "sglang.max_total_num_tokens"}
],
"args": [
  {"name": "parallel.tensor_parallel_size", "vllm": "vllm.parallel.tensor_parallel_size", "sglang": "tp_size"}
]}
```

An entry of shape `log` renames an engine-log row key: `{"log": <row key>, "labels": {<attribute>: <name>}}` (labels optional). An engine side is a core key (stored under the shared key instead), `{"info": <info core key>, "label": <label>}` (a value row from that info row's label, stored when the label set is first seen), or `{"arg": <server-args attribute>}` (a value row from the server args, stored with them). An `args` side is an attribute name or an `{"info", "label"}`.

When the engines expose a signal in different shapes, a side can reshape it so both store the same shape:

| Form | Does | Example |
| -- | -- | -- |
| `{"core": <core key>, "drop_buckets": true}` | a histogram stored as sum/count (entry shape `histogram_sum_count`) | `"drop_buckets": true` |
| `{"core": ..., "scale": <n>}` | multiplies gauges, counter deltas, histogram sums and bucket bounds (`le`); bucket counts are unchanged | GB → bytes: `1e9` |
| `{"core": ..., "keep": {<label>: [<value>, ...]}}` | only series whose label (the engine's name) has a listed value are stored; the rest are dropped | SGLang generation routes |
| `{"core": ..., "values": {<label>: {<engine value>: <value>}}}` | label values mapped; values not listed are kept | SGLang `input` → `computed` |
| `{"core": ..., "coarsen": {<label>: "status_class"}}` | label values coarsened (only `status_class`: `200` → `2xx`) | HTTP status |
| `{"core": ..., "sum_over": [<label>]}` | the label dropped and the rows that then match added up | per-rank series → one |
| `{"core": ..., "labels": {<label>: <name>}}` | labels renamed | `endpoint` → `http.route` |
| `{"rows": <engine-log row key>, "value": <field>}` | that log row's field (or `"value"`, the row's own value; `"count"`, 1 per row) summed per window, at close: a counter, or a sum/count (sum, and the row count as `sample_count`); with `"buckets": [<le>, ..., "+Inf"]` and shape `histogram`, also bucket rows (`le` as given, counts cumulative, as Prometheus's); 0 in later windows once a row was seen | SGLang `num_retractions` |

Ops apply in this order: keep, values and coarsen, sum over, rename, scale. Detail can only be dropped, not made: a sampled gauge can't become a counter, and sum/count can't become buckets.

Names are OTel's where OTel defines one (`gen_ai.server.time_to_first_token`, `gen_ai.server.time_per_output_token`, `gen_ai.server.request.duration`, `gen_ai.client.token.usage`), otherwise `gen_ai.server.*` in the same style (not in the OTel spec). Attributes keep the engine's names unless the `attributes` map renames them (e.g. `tp_rank` → `gen_ai.server.tp_rank`; SGLang's `cache_source` is kept), and bucket bounds stay each engine's unless a side's ops change them.

**Bucket edges of shared histograms.** Each engine keeps its own edges, so a shared histogram key has different `le` values per engine. SGLang 0.5.23's were checked identical in jobs 809, 869 and 931 (its defaults: every `bucket_*` server arg unset); vLLM's are from job 933 (0.31.0). The collector stores the edges it receives without checking them, so a new version or a `--bucket-*` launch flag can change them; read them from the stored `le` values when it matters. A threshold query meant to read the same on both engines must use a common edge:

| Shared key | SGLang edges | vLLM edges | Common finite edges |
| -- | -- | -- | -- |
| `gen_ai.server.time_to_first_token` | 19 | 23 | 0.1, 1, 10, 20, 40, 80 s |
| `gen_ai.server.time_per_output_token` | 24 | 20 | 0.01, 0.025, 0.1, 0.2, 0.4, 1 s |
| `gen_ai.server.inter_token_latency` | 24 | 20 | 0.01, 0.025, 0.1, 0.2, 0.4, 1 s |
| `gen_ai.server.request.duration` | 23 | 22 | 0.8, 1, 2, 10, 20, 40, 60 s |
| `gen_ai.server.request.queue_time` | 41 | 22 | 0.5, 1, 2, 5, 10, 15, 20, 30, 40, 50, 60 s |
| `gen_ai.server.request.prompt_tokens` | 36 | 18 | 100, 500, 1000, 2000, 5000, 10000, 20000, 100000, 200000 |
| `gen_ai.server.request.generation_tokens` | 36 | 18 | same as prompt tokens |

SGLang's prompt and generation length edges (both): 100, 300, 500, 700, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 12500, 15000, 17500, 20000, 22500, 25000, 27500, 30000, 35000, 40000, 60000, 80000, 100000, 200000, 300000, 400000, 600000, 800000, 1000000, 1100000, +Inf.

Loading it (at startup, against the engine's alias table, and with `--engine-log` its engine-log table) fails, and the collector exits 1, when an entry's engine key is not in the alias table, its shape differs from the alias entry's, an `info` side names no info entry, an op doesn't fit the shape (`drop_buckets` on a non-histogram, `sum_over` or `coarsen` on an info or on-change key, `scale` on an info key, `rows` into anything but a counter, a sum/count, or a histogram whose rising `buckets` end at `+Inf`), a coarsening is unknown, a `rows` or `log` side names a row key the log table doesn't produce (or a field its row lacks), or a key or `args` name is listed twice. It also exits 1 when an engine key that can be stored (an alias core key, or with `--engine-log` a log row key, under `vllm.`/`sglang.`) has no entry. Without `--engine-log` the log sides are not checked: no log rows are stored. Unlisted server-args attributes lose their `vllm.` prefix. The one exception: a `vllm:*` name the alias table misses keeps the engine name, as `vllm.unmapped.<name>`, so the key alone identifies it. With no file, every signal is stored under its engine key, and no server args are stored (there is no allowlist).

| Key | Shape | Unit | vLLM core key | SGLang core key |
| -- | -- | -- | -- | -- |
| `gen_ai.server.requests.running` | gauge | requests | `vllm.num_requests_running` | `sglang.num_running_reqs` |
| `gen_ai.server.requests.waiting` | gauge | requests | `vllm.num_requests_waiting` | `sglang.num_queue_reqs` |
| `gen_ai.server.kv_cache.usage` | gauge | fraction | `vllm.kv_cache_usage_perc` | `sglang.kv_token_usage` |
| `gen_ai.client.token.usage` | counter | tokens | `gen_ai.client.token.usage` | `sglang.token_usage` |
| `gen_ai.server.request.count` | counter | requests | `gen_ai.server.request.count` | `sglang.request_count` |
| `gen_ai.server.time_to_first_token` | histogram | s | `gen_ai.server.time_to_first_token` | `sglang.time_to_first_token` |
| `gen_ai.server.time_per_output_token` | histogram | s | `gen_ai.server.time_per_output_token` | `sglang.time_per_output_token` |
| `gen_ai.server.request.duration` | histogram | s | `vllm.e2e_request_latency` | `sglang.e2e_request_latency` |
| `gen_ai.server.inter_token_latency` | histogram | s | `vllm.inter_token_latency` | `sglang.inter_token_latency` |
| `gen_ai.server.request.queue_time` | histogram | s | `vllm.request_queue_time` | `sglang.queue_time` |
| `gen_ai.server.request.prompt_tokens` | histogram | tokens | `vllm.request_prompt_tokens` | `sglang.request_prompt_tokens` |
| `gen_ai.server.request.generation_tokens` | histogram | tokens | `vllm.request_generation_tokens` | `sglang.request_generation_tokens` |
| `gen_ai.server.prompt_tokens.cached` | counter | tokens | `vllm.prompt_tokens_cached` | `sglang.cached_tokens` |
| `gen_ai.server.estimated_flops_per_gpu` | counter | flop | `vllm.estimated_flops_per_gpu` | `sglang.estimated_flops_per_gpu` |
| `gen_ai.server.estimated_read_bytes_per_gpu` | counter | bytes | `vllm.estimated_read_bytes_per_gpu` | `sglang.estimated_read_bytes_per_gpu` |
| `gen_ai.server.estimated_write_bytes_per_gpu` | counter | bytes | `vllm.estimated_write_bytes_per_gpu` | `sglang.estimated_write_bytes_per_gpu` |
| `gen_ai.server.kv_cache.capacity` | gauge_on_change | tokens | label `kv_cache_size_tokens` of `vllm.cache_config_info` | `sglang.max_total_num_tokens` |
| `gen_ai.server.context_length` | gauge_on_change | tokens | server arg `vllm.model.max_model_len` | `sglang.context_len` |
| `process.cpu.time` | counter | s | `vllm.process_cpu_seconds` | `sglang.process_cpu_seconds` |
| `http.server.response.count` | counter | requests | `vllm.http_requests` (labels) | `sglang.http_responses` (coarsen, labels) |
| `gen_ai.server.step.prefill`, `gen_ai.server.step.decode` | log | ms | log rows `vllm.step.prefill` / `.decode` (value = step time; attributes renamed to `gen_ai.server.step.tokens`, `.requests`, `.index`, `.mixed`, `gen_ai.server.kv_cache.usage`) | log rows `sglang.step.prefill` / `.decode` (value NaN; `gen_ai.server.step.tokens`, `.requests`, `gen_ai.server.kv_cache.usage`) |

| `gen_ai.server.prompt_tokens.by_source` | counter | tokens | `vllm.prompt_tokens_by_source`, `source` → `gen_ai.token.source`: `local_compute` → `computed`, `local_cache_hit` → `device_cache_hit`, `external_kv_transfer` | `sglang.prefill_effective_tokens` summed over ranks, `mode` → `gen_ai.token.source`: `input` → `computed`, `device_hit` → `device_cache_hit`, `host_hit` → `host_cache_hit`, `storage_hit` → `storage_cache_hit` |
| `gen_ai.server.request.prefill_time` | histogram_sum_count | s | `vllm.request_prefill_time` | log row `sglang.request` field `prefill_time` (prefill finished − forward entry) |
| `gen_ai.server.request.decode_time` | histogram_sum_count | s | `vllm.request_decode_time` | log row `sglang.request` field `decode_time` (finished − prefill finished) |
| `gen_ai.server.request.inference_time` | histogram_sum_count | s | `vllm.request_inference_time` | log row `sglang.request` field `inference_time` (finished − forward entry) |
| `gen_ai.server.request.preemptions` | histogram | preemptions | `vllm.request_num_preemptions` | log row `sglang.request` field `num_retractions`, counted into vLLM's buckets (1, 2, 3, 4, 5, 10, 20, +Inf) |
| `gen_ai.server.request.arrivals` | counter | requests | log row `vllm.request_received` counted (`--engine-log`, `--enable-log-requests`) | `sglang.http_requests` (keep `/v1/chat/completions`, `/v1/completions`, `/generate`; sum over `endpoint`, `method`) |

Step rows are per phase: a vLLM mixed step is a prefill and a decode row, each with the whole step time, so summing time over both double-counts it (see windows-and-rows.md, the warning on step rows).

**One engine only** (OTel style, one side):

| Key | Shape | Unit | vLLM | SGLang |
| -- | -- | -- | -- | -- |
| `gen_ai.server.requests.waiting.by_reason` | gauge | requests | `vllm.num_requests_waiting_by_reason` | — |
| `gen_ai.server.prefix_cache.queries` | counter | tokens | `vllm.prefix_cache_queries` | — |
| `gen_ai.server.prefix_cache.hits` | counter | tokens | `vllm.prefix_cache_hits` | — |
| `gen_ai.server.preemptions` | counter | preemptions | `vllm.num_preemptions` | — |
| `gen_ai.server.iteration.tokens` | histogram | tokens | `vllm.iteration_tokens` | — |
| `gen_ai.server.request.prefill_kv_computed_tokens` | histogram_sum_count | tokens | `vllm.request_prefill_kv_computed_tokens` | — |
| `gen_ai.server.kv_cache.block.lifetime` | histogram | s | `vllm.kv_block_lifetime` | — |
| `gen_ai.server.kv_cache.block.idle_before_evict` | histogram | s | `vllm.kv_block_idle_before_evict` | — |
| `gen_ai.server.kv_cache.block.reuse_gap` | histogram | s | `vllm.kv_block_reuse_gap` | — |
| `gen_ai.server.cache_config` | info | 1 | `vllm.cache_config_info` | — |
| `process.creation.time` | gauge_on_change | s | `vllm.process_start_time` | — |
| `gen_ai.server.prefix_cache.hit_rate` | gauge | fraction | — | `sglang.radix_cache_hit_rate` |
| `gen_ai.server.kv_cache.used_tokens` | gauge | tokens | — | `sglang.kv_used_tokens` |
| `gen_ai.server.kv_cache.available_tokens` | gauge | tokens | — | `sglang.kv_available_tokens` |
| `gen_ai.server.kv_cache.evictable_tokens` | gauge | tokens | — | `sglang.kv_evictable_tokens` |
| `gen_ai.server.requests.retracted` | gauge | requests | — | `sglang.num_retracted_reqs` |
| `gen_ai.server.memory.kv_cache` | gauge_on_change | GB | — | `sglang.kv_cache_memory_gb` |
| `gen_ai.server.memory.weights` | gauge_on_change | GB | — | `sglang.weight_memory_gb` |
| `gen_ai.server.memory.cuda_graph` | gauge_on_change | GB | — | `sglang.graph_memory_gb` |
| `gen_ai.server.scheduler.cpu.time` | counter | s | — | `sglang.scheduler_process_cpu_seconds` |
| `gen_ai.server.cuda_graph.passes` | counter | passes | — | `sglang.cuda_graph_passes` |
| `gen_ai.server.realtime_tokens` | counter | tokens | — | `sglang.realtime_tokens` |
| `gen_ai.server.scheduler.stage_time` | counter | s | — | `sglang.scheduler_stage_seconds` |
| `gen_ai.server.scheduler.idle_time` | counter | s | — | `sglang.scheduler_idle_seconds` |
| `gen_ai.server.kv_cache.evicted_tokens` | counter | tokens | — | `sglang.evicted_tokens` |
| `gen_ai.server.kv_cache.eviction_duration` | histogram_sum_count | s | — | `sglang.eviction_duration` |
| `gen_ai.server.request.stage_time` | histogram_sum_count | s | — | `sglang.per_stage_req_latency` |
| `gen_ai.server.mfu.tflops_per_device` | log | TFLOP/s | log row `vllm.mfu.tflops_per_device` | — |
| `gen_ai.server.mfu.gbytes_per_device` | log | GB/s | log row `vllm.mfu.gbytes_per_device` | — |
| `gen_ai.server.cuda_graph.dispatch` | log | dispatches | log row `vllm.cudagraph_dispatch` | — |
| `gen_ai.server.request.received` | log | tokens | log row `vllm.request_received` | — |
| `gen_ai.server.request.finished` | log | s | — | log row `sglang.request` |

**Allowed server args** (`allowed_args`): per engine, the only server-args settings that are stored, by the engine's name (exact, or a prefix ending in `.*`, e.g. `cuda_graph_config.*`, `vllm.static_config.*`). Everything else from SGLang's `/get_server_info` or an `--engine-config` file is dropped before storage, so credentials (`api_key`, `admin_api_key`, `ssl_keyfile_password`, `hf_token`, ...) never reach the store. The list covers the 15 shared settings and the run, collective, scheduler and cache settings ENG-239 names; a setting not on it is not stored until it is added. Loading fails if a shared (`args`) or value-row (`{"arg"}`) setting is not allowed. Without `signal_names.json` no server args are stored.

**Attribute names** (`attributes`): per engine, the attribute names renamed on every row it stores (after each entry's own ops, which use the engine's names), `null` to drop. Others keep the engine's name.

| Engine attribute | Stored as |
| -- | -- |
| vLLM `engine`; SGLang `dp_rank` | `gen_ai.server.dp_rank` |
| SGLang `tp_rank`, `rank` (batch lines), `pp_rank`, `moe_ep_rank` | `gen_ai.server.tp_rank`, `gen_ai.server.tp_rank`, `gen_ai.server.pp_rank`, `gen_ai.server.ep_rank` |
| vLLM `finished_reason`; SGLang `finish_reason` | `gen_ai.response.finish_reasons` (OTel) |
| vLLM `request_id`; SGLang `rid` | `gen_ai.response.id` (OTel) |
| SGLang `prompt_tokens`, `completion_tokens` | `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` (OTel) |
| SGLang `is_streaming` | `gen_ai.request.stream` |
| SGLang `engine_type`, `pid` | dropped (constant per server) |

**Server-args names** (`args`): both engines' server args are one row, `gen_ai.server.args`, per engine start. These attributes have shared names (PR 261's `<group>.<name>` without the `vllm.` prefix); the rest keep the engine's setting name, without the `vllm.` prefix. Values are as each engine reports them (e.g. the attention backend is `FLASH_ATTN_MLA` on vLLM, `fa3` on SGLang).

| Shared attribute | vLLM | SGLang |
| -- | -- | -- |
| `parallel.tensor_parallel_size` | `vllm.parallel.tensor_parallel_size` | `tp_size` |
| `parallel.data_parallel_size` | `vllm.parallel.data_parallel_size` | `dp_size` |
| `parallel.pipeline_parallel_size` | `vllm.parallel.pipeline_parallel_size` | `pp_size` |
| `parallel.world_size` | `vllm.parallel.world_size` | `internal.world_size` |
| `parallel.disable_custom_all_reduce` | `vllm.parallel.disable_custom_all_reduce` | `disable_custom_all_reduce` |
| `model.enforce_eager` | `vllm.model.enforce_eager` | `disable_cuda_graph` |
| `attention.backend` | `vllm.attention.backend` | `attention_backend` |
| `model.dtype` | `vllm.model.dtype` | `dtype` |
| `cache.cache_dtype` | label `cache_dtype` of `vllm.cache_config_info` | `kv_cache_dtype` |
| `model.quantization` | `vllm.model.quantization` | `quantization` |
| `model.model` | `vllm.model.model` | `model_path` |
| `model.revision` | `vllm.model.revision` | `revision` |
| `cache.block_size` | label `block_size` of `vllm.cache_config_info` | `page_size` |
| `scheduler.max_num_seqs` | `vllm.scheduler.max_num_seqs` | `internal.effective_max_running_requests_per_dp` |
| `scheduler.policy` | `vllm.scheduler.policy` | `schedule_policy` |

Shared keys whose shapes differ are reshaped by ops (HTTP responses: SGLang status coarsened to class, labels renamed to OTel's `http.route`, `http.request.method`, `http.response.status_code`). Equivalent signals still on separate keys, to be decided per engine step: per-step rows (vLLM iteration vs SGLang batch lines). GPU keys (`hw.*`, from `dcgm_fields.json`) and `windows` columns are not engine keys.

**Open items.** None of the equivalent signals is on separate keys any more. Attribute names other than those in the `attributes` table stay the engine's.

## Engine-log line tables (`vllm_engine_log.json`, `sglang_engine_log.json`)

With `--engine-log`, the collector reads the engine's log and turns the lines this table names into rows. There is no flag to name another file: it is `data/<engine>_engine_log.json` beside the binary, and an engine with none has its `--engine-log` ignored with a note.

```json
{"engine": "vllm", "lines": [
  {"name": "iteration", "contains": "Iteration(", "count_unmatched": true, "sequence": "iteration",
   "regex": "Engine (\\d+): Iteration\\((\\d+)\\): (\\d+) context requests, ...",
   "fields": ["engine", "iteration", "context_requests", ...],
   "rows": [{"key": "vllm.step.prefill", "value": "elapsed_ms", "when": "context_tokens", "attributes": ["engine", "iteration", ...]}, ...]}
]}
```

| Field | Meaning |
| -- | -- |
| `contains` | a plain substring checked first, so only candidate lines pay for the regex |
| `regex` | ECMAScript regex; group N fills `fields[N-1]`. The group count must equal the number of fields, or the load fails |
| `rows` | each row takes its `value` from one field (must be a number; `null` stores NaN, for a line with no number for it) and its attributes from others; with `when`, the row is made only when that field is above 0 (vLLM's step line makes a prefill row and a decode row this way). A line with both `context_tokens` and `generation_tokens` has a `mixed` field (`true` when both are above 0) its rows may name |
| `count_unmatched` | a line with `contains` that the regex misses counts as unparsed (`log_lines_unparsed`); leave it off for a `contains` that also matches other lines |
| `derive` | `[{"name", "from", "minus"}]` or `[{"name", "from", "scale"}]`: a field computed after the match as `from` − `minus`, or `from` × `scale` (both numbers), which rows may name like a regex field (e.g. SGLang's prefill time = `prefill_finished_time` − `forward_entry_time`; vLLM's KV usage percent × 0.01) |
| `sequence` | a field that rises by one line to line (per `engine`); a jump counts the skipped values in `log_lines_missed`; a drop is an engine restart |

The shipped vLLM table (checked on vLLM 0.31.0, jobs 791 and 811) reads the per-step `Iteration(N)` line, the CUDA-graph stats table rows, the MFU line and, with `--enable-log-requests`, each `Received request` line. The SGLang table (checked on SGLang 0.5.23, jobs 420, 468 and 809) reads the `Prefill batch` and `Decode batch` lines and, with `--log-requests --log-requests-level 0 --log-requests-format json`, each `request.finished` line (health checks skipped). That JSON line is long: about 0.3 ms to parse on a laptop, against about 0.01 ms for a batch line. windows-and-rows.md lists the rows. A changed log format is a regex edit and a restart.

## DCGM field table (`dcgm_fields.json`)

```json
{"fields": [
  {"id": 1002, "core_key": "hw.gpu.sm.active", "shape": "gauge", "meaning": "..."},
  {"id": 1420, "core_key": "hw.gpu.throttle.time", "shape": "counter", "attributes": {"hw.gpu.throttle.reason": "sw_power_cap"}, "meaning": "..."}
]}
```

| Field | Meaning |
| -- | -- |
| `id` | the DCGM field id; listing one id twice is a load error |
| `core_key` | the engine's key; `signal_names.json` maps it to the key stored in `metrics.key` (without that file it is stored as is) |
| `shape` | `gauge` (stored as read) or `counter` (stored as a per-window delta) |
| `entity` | optional: `gpu` (default; one value per GPU) or `link` (one value per NVLink of each GPU) |
| `every` | optional, default 1: a gauge is stored on every Nth tick; ignored for counters |
| `attributes` | optional fixed attributes added to every row of this field |
| `scale` | optional, default 1: multiplies every stored value (gauge or delta), to store OTel's unit |
| `meaning` | free text; not read by the collector |

### Current fields (29; none is a `link` field)

| DCGM id | Core key | Shape | Notes |
| -- | -- | -- | -- |
| 100 | `hw.gpu.clock.sm` | gauge | SM clock, MHz |
| 112 | `hw.gpu.throttle.reasons` | gauge | throttle bitmask, un-normalised |
| 203 | `hw.gpu.utilization` | gauge | a kernel was running, fraction 0–1 (DCGM's percent, `scale` 0.01); not a saturation measure |
| 155 | `hw.power` | gauge | watts |
| 150 | `hw.temperature` (`hw.sensor_location=die`) | gauge | die, degrees C |
| 140 | `hw.temperature` (`hw.sensor_location=memory`) | gauge | HBM, degrees C |
| 252 | `hw.gpu.memory.usage` | gauge | GPU memory (frame buffer) used, bytes (DCGM's MiB, `scale` 1048576); deprecated upstream for `DCGM_FI_DEV_FB_USED_BYTES`, still in DCGM 4.7 |
| 1001 | `hw.gpu.graphics_engine.active` | gauge | profiling: graphics engine active fraction |
| 1002 | `hw.gpu.sm.active` | gauge | profiling: fraction of time an SM had a warp resident |
| 1004 | `hw.gpu.tensor_pipe.active` | gauge | profiling: tensor pipe active fraction |
| 1005 | `hw.gpu.dram.active` | gauge | profiling: DRAM interface active fraction |
| 1011 | `hw.gpu.nvlink.throughput` (`network.io.direction=transmit`) | gauge | profiling: total over all of the GPU's links, bytes per second |
| 1012 | `hw.gpu.nvlink.throughput` (`network.io.direction=receive`) | gauge | same, receive |
| 310 | `hw.errors` (`error.type=ecc_volatile_sbe`) | counter | single-bit ECC errors |
| 311 | `hw.errors` (`error.type=ecc_volatile_dbe`) | counter | double-bit ECC errors |
| 230 | `hw.gpu.xid.last` | gauge, every 30th tick | the last XID error code, not a count |
| 393, 394 | `hw.gpu.memory.row_remap` (`type=uncorrectable`), `hw.gpu.memory.row_remap` (`type=correctable`) | counter | HBM rows remapped |
| 395, 396 | `hw.gpu.memory.row_remap.failed`, `hw.gpu.memory.row_remap.pending` | gauge, every 30th tick | 1 if a remap failed (needs service) / waits for a GPU reset |
| 497 | `hw.errors` (`error.type=nvlink_crc`) | counter | NVLink CRC errors summed over the GPU's links, attribute `error.type` = `nvlink_crc`. The H200 leaves the other NVLink error totals (409, 419, 429, 439, 1209, 1219, 1220, 1525-1528) blank (job 820) |
| 1204 | `hw.errors` (`error.type=nvlink_rx_malformed`) | counter | NVLink 5+ (Blackwell) only: malformed packets received, summed over the GPU's links. Blank on NVLink 4 (H200); never read on hardware |
| 1214 | `hw.errors` (`error.type=nvlink_rx_symbol`) | counter | NVLink 5+ only: received symbol errors, summed over the GPU's links. Blank on NVLink 4; never read on hardware |
| 1219 | `hw.errors` (`error.type=nvlink_effective`) | counter | NVLink 5+ only: errors summed over each NVLink packet, over the GPU's links. Blank on NVLink 4 (job 820: N/A); never read on hardware |
| 1420 to 1424 | `hw.gpu.throttle.time` | counter | nanoseconds throttled, one id per reason: `sw_power_cap`, `sync_boost`, `sw_thermal_slowdown`, `hw_thermal_slowdown`, `hw_power_brake_slowdown` (attribute `hw.gpu.throttle.reason`) |

**Generation gaps.** NVLink 5 (Blackwell) has no CRC total, so 497 is Hopper only; 1204, 1214 and 1219 are Blackwell's link-error totals, not a 1:1 substitute (read all `nvlink_*` error types for link integrity). The three are declared by DCGM 4.7.1 but unverified on hardware, as is row remap (393–396) on Blackwell; `gitm/telemetry/counter_map.py` marks each field's generations.

The profiling fields (1001 to 1012) read DCGM's profiling counters. A DCGM profiling watch and a CUPTI profiling session can contend for the same hardware; the collector never pauses or resumes DCGM profiling (that is not built).

### How the DCGM source works (`dcgm_gpu_source.cpp`)

- It connects to an **existing** `nv-hostengine` (`--dcgm-host`, default `localhost`; the usual port is 5555) and never starts or stops one.
- It enumerates the GPUs DCGM supports. If the table has `link` fields it also enumerates NVLinks that are up or down; with none, startup logs `0 NVLink entities`.
- It creates a GPU group and a field group named `gitm-gpu-<pid>` / `gitm-gpu-fields-<pid>` (and `gitm-link-...` when needed), and watches them at one update per tick, keeping 30 s or 4 samples of cache. These are destroyed on exit.
- Every tick it reads the latest cached value of every field for every GPU in one call. A value with a non-OK status, or DCGM's "blank" marker (not supported, not permitted, or not sampled yet; the first sample of a profiling field is always blank), is skipped. If the call itself fails, the tick has no GPU data and `gpu_read_failures` is incremented.
- The DCGM client library must match the host engine's version (4.7.1 on the H200 nodes).

### Adding a DCGM field

Add an entry with the field's id (check it against `dcgm_fields.h` for the DCGM version on the node), a `core_key`, and a `shape`; copy the file next to the binary and restart. A field the GPU does not support simply yields no rows.

# Windows and rows

All of this is implemented in `WindowAggregator` (`aggregator.cpp`), which is pure logic driven by the caller's clock: no threads, sockets or sleeping.

## Vocabulary

| Term | Meaning |
| -- | -- |
| tick | one pass of the scrape loop, every `--tick-ms` (1 s) |
| sample | one parsed line of the engine's page: name, labels, value |
| reading | one DCGM value for one GPU (and one NVLink, for link fields) and one field |
| series | one name plus one label set |
| window | a span of `--window-ms` or `--window-s` (1 s) that the aggregator groups rows into; one `windows` row |
| batch | the rows destined for one window, passed from the scrape thread to the writer |

## Window lifecycle

- The first window opens at the first **successful** scrape (200 with at least one sample). Failures and skipped ticks before it belong to no window.
- In `--mode gpu-only` a successful GPU read stands in for the scrape everywhere in this section: it opens, extends and ends windows, and a failed read is a scrape failure. Its windows carry only GPU rows, and their `model_name`, `engine_name` and `engine_version` are NULL.
- It has a planned end of start + window length. It ends on the first successful scrape **at or after** that time, and the next window starts at that same instant. Windows are contiguous, so no counter increment falls between two of them.
- A window can end early in three cases: the engine or a GPU restarted (a **reset**: a counter went down or a `gauge_on_change` value such as vLLM's start time changed), the machine paused or its clock stepped (a **pause**), or the collector was stopped. A reset or a pause closes it one tick after its last good scrape, with the deltas up to that scrape. A stop uses a final scrape if the endpoint answers, and closes without delta rows if it does not.
- After a reset or a pause the next window opens at the first good scrape afterwards. The time in between is real time that belongs to no window, and it shows as the gap between two consecutive windows.
- The `windows` row is created by the writer when the first batch of the window arrives, with `window_end` set to the **planned** end. It is updated when the window closes (actual end plus coverage). A row with NULL coverage is a window that was never closed cleanly.

## Rows produced

A row (`MetricRow`) has: `window_id`, `host_name`, `run_id` (always NULL; the collector knows nothing of runs), `sample_ts`, `key`, `device_id` and `link_id` (GPU rows only, otherwise NULL), `value`, `sample_count` (histogram sum/count rows only) and `attributes` (JSON). The attributes of an engine row are the sample's labels **minus `model_name`** (constant per server and stored on the window), plus any fixed attributes from the alias entry (for example `token_type`), then reshaped by the signal's ops and renamed or dropped per `signal_names.json` `attributes` (data-tables.md).

### On every successful scrape

| Alias shape | Row |
| -- | -- |
| `gauge` | one row per series: `key` = the entry's core key (or its engine-agnostic key from `signal_names.json`, which applies to every shape), `value` = the sample's value, `sample_ts` = the scrape time |
| `info` | one row the first time a label set is seen, then never again while the collector runs |
| `gauge_on_change` | one row the first time a series is seen after a collector start, then one each time its value changes; a reader takes the latest row at or before the time it wants |
| `counter`, `histogram`, `histogram_sum_count` | nothing now; these are stored at window close |
| no alias entry | the engine's own names only: one `<engine>.unmapped.<name>` row (`vllm.unmapped.` or `sglang.unmapped.`; the one engine-named key, so the key alone identifies the metric) the first time the name is seen after a start, with that sample's value and labels. `*_created` lines are never recorded. |

GPU gauges (`--gpu-source`): one row per device (and per link for link fields) for every field whose shape is `gauge`, on every Nth tick where N is the field's `every` (30 for XID and row-remap failed/pending, 1 for the rest). Blank DCGM values are skipped, so a field with no value that tick has no row.

**Engine log** (`--engine-log`): keys and attribute names as stored with `signal_names.json` (without it, the engine's: `vllm.step.prefill`, `sglang.request`, ...). Every line matching `data/<engine>_engine_log.json` becomes rows, in a batch of their own for the open window, with `sample_ts` = when the collector read the line (vLLM's own log timestamps are whole seconds). They are read on good ticks only; on a failed scrape the lines wait in the file. vLLM's lines:

| Key | Value | Attributes | One row per |
| -- | -- | -- | -- |
| `gen_ai.server.step.prefill`, `gen_ai.server.step.decode` | the step's elapsed time, ms (vLLM measures CPU time, not GPU time); a mixed step is one row per phase, both with the whole step time | `gen_ai.server.dp_rank`, `gen_ai.server.step.index` (restarts at 0 per engine start), `gen_ai.server.step.requests`, `gen_ai.server.step.tokens` (that phase's), `gen_ai.server.kv_cache.usage` (fraction), `gen_ai.server.step.mixed` (`true` when the step had both phases) | engine step with that phase (`--enable-logging-iteration-details`); an idle step makes no row |
| `gen_ai.server.cuda_graph.dispatch` | how many steps ran with this padding and mode | `unpadded_tokens`, `padded_tokens`, `num_paddings`, `runtime_mode` (`FULL`, `PIECEWISE`, ...) | table row per vLLM logging interval (`--cudagraph-metrics`) |
| `gen_ai.server.request.received` | the request's `max_tokens` | `gen_ai.response.id`, `n` | request received (`--enable-log-requests`); count rows per window for arrivals |
| `gen_ai.server.mfu.tflops_per_device`, `gen_ai.server.mfu.gbytes_per_device` | vLLM's estimate, rounded to 0.1 | `gen_ai.server.dp_rank` | vLLM logging interval (`--enable-mfu-metrics`) |

> [!WARNING]
> **Step rows are stored per phase, not per step.** A vLLM step with both phases (a mixed step, `gen_ai.server.step.mixed = true`) is two rows, `gen_ai.server.step.prefill` and `gen_ai.server.step.decode`, and **both carry the whole step time**: the time can't be split by phase. So summing `value` over both keys counts every mixed step twice. For total step time, sum the decode rows plus only the prefill rows with `gen_ai.server.step.mixed = 'false'` (or count each `gen_ai.server.step.index` once). SGLang's step rows have no time (`value` is NaN), so filter `value <> 'NaN'` before summing; summing NaN returns NaN.

SGLang's lines, on the same per-phase keys (only TP0 logs the batch lines; neither has a step time or a step index, so `value` is NaN: filter it out, `value <> 'NaN'`, before summing time):

| Key | Value | Attributes | One row per |
| -- | -- | -- | -- |
| `gen_ai.server.step.prefill` | NaN (SGLang logs no step time) | `gen_ai.server.tp_rank`, `gen_ai.server.step.tokens` (`#new-token`), `gen_ai.server.step.requests` (`#new-seq`), `gen_ai.server.kv_cache.usage`, `cached_token`, `running_req`, `queue_req`, `pending_token`, `cuda_graph`, `input_throughput` (per logging interval) | prefill batch (every one is logged) |
| `gen_ai.server.step.decode` | NaN | `gen_ai.server.tp_rank`, `gen_ai.server.step.requests` (`#running-req`), `gen_ai.server.step.tokens` (= requests, one token each without speculative decoding), `gen_ai.server.kv_cache.usage`, `token` (tokens held in the KV cache), `cuda_graph`, `gen_throughput`, `queue_req` | decode step, but only every `--decode-log-interval` steps (default 40; use 1) |
| `gen_ai.server.request.finished` | the request's end-to-end latency, s (`e2e_latency`) | `gen_ai.response.id`, `gen_ai.response.finish_reasons`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `cached_tokens`, `num_retractions`, `queue_time` (s), `first_token_latency` (TTFT, s), `request_received_ts` (Unix s), `prefill_time`, `decode_time`, `inference_time` (s, derived from SGLang's timestamps; summed into the shared per-request time keys) | finished request (`--log-requests --log-requests-level 0 --log-requests-format json`); SGLang's `HEALTH_CHECK_*` requests are skipped. TPOT = (`e2e_latency` − `first_token_latency`) / (`gen_ai.usage.output_tokens` − 1) |

A gap in `iteration` (steps that were never logged) is counted in `log_lines_missed` on the stats line, and a step line that does not match in `log_lines_unparsed`.

### At window close

| Alias shape | Rows |
| -- | -- |
| `counter` | one delta row per series, `sample_ts` = the close time |
| `histogram` | one delta row per bucket (attribute `le` kept), plus one row per series with `value` = the sum's delta and `sample_count` = the count's delta |
| `histogram_sum_count` | only the sum/count row; the buckets are recognised (so they are not "unmapped") and dropped |
| GPU `counter` fields | one delta row per device (ECC and NVLink CRC errors, row remaps, throttle time per reason) |

**Delta rule:** `value_at_close - value_at_open`, where the baseline is captured when the window opens. A series born mid-window has baseline 0. If the value went down, the delta is the current value (the counter restarted from zero). A GPU series with no baseline (its reading was blank or the poll failed when the window opened) gets no delta rather than one measured from zero, and a failed poll at window open leaves the whole window without GPU deltas.

## Reset detection

On every successful scrape the aggregator compares each watched counter with the **previous scrape**: all plain counters and the `_count` of every histogram family, and for GPUs every counter field. It also compares every `gauge_on_change` value (vLLM's `process_start_time_seconds`, SGLang's memory gauges and context length), which catches a restart whose counters already passed the old ones by the first good scrape. If any counter went down or such a value changed, the engine or driver restarted. This check (`check_restart`) runs **before** the scrape's values or log lines are assigned to a window. The open window is closed one tick after its last good scrape, **with the deltas up to that scrape** (all one lifetime of the counters) and its coverage, `counter_resets_detected` is incremented, `collector: the engine or a GPU restarted ...` is logged, the loop reads the engine's version and config again, and only then a new window opens with this scrape as its baseline, so it carries the new engine's version. A `gauge_on_change` value that changes without a restart would close a window early; in our runs these values were constant after startup. What the counters did between the last good scrape and the restart is not recorded. A window that spans a restart would otherwise report a small, plausible but wrong delta. A reset seen only by the final scrape at stop closes the window the same way, and the engine-log lines read at that moment are dropped: they belong to the new engine, which has no window (at most one tick's worth).

## Pause and clock-step detection

Before each tick the loop compares how far the wall clock and the loop's own steady clock moved. If they differ by more than the threshold (the larger of 5 s and 5 ticks) the machine was suspended or its clock stepped. The open window is closed at one tick after its last good scrape, with its coverage and the deltas up to that scrape; `pauses_detected` is incremented and the line `the wall clock moved N s against the loop's clock ...` is logged. The next window's baseline is the first scrape after the pause, so what the counters grew by during it is not recorded. The check repeats after the fetch and the GPU read, so a step that lands inside the request is also caught before that scrape's values enter the window.

## Coverage

Set on the closing batch and stored on the window row, so a window with few gauge rows can be told apart from an idle engine.

| Column | Counted as |
| -- | -- |
| `ticks_expected` | `round((window end - window start) / tick)` |
| `ticks_taken` | successful scrapes whose gauge rows landed in the window |
| `ticks_skipped` | ticks skipped because an earlier tick ran past their deadline |
| `scrape_failures` | failed scrapes (transport error, non-200, over-size body, or a 200 with no samples) |
| `batches_dropped` | batches of this window that never reached the table: shed because the queue was full, or lost because a database write failed |

`ticks_expected - ticks_taken` is the gap; the other three say why. Skips, failures and drops are counted toward the window open when they are noticed (a stall at a boundary can land in the next window), with one exception: a batch lost to a failed database write is counted toward the window the batch belongs to. Coverage is stored even when the window's last scrape failed.

## Source of a window

`model_name`, `engine_name` and `engine_version` are written when the window row is created and are not updated.

- `model_name`: the `model_name` label of the first sample that carries one, from the scrape that opened the window.
- `engine_name`: the alias table's `engine` field (`vllm` or `sglang`).
- `engine_version`: from the engine's version endpoint, read at startup, after a failed scrape recovers, and when an engine restart is detected, so a restarted server with a new version is picked up by the next window; a window keeps the version it opened with. vLLM is asked at `/version`. For SGLang the endpoint is not verified: `/get_server_info` is tried first and `/server_info` second, reading a top-level `version` string from the JSON. An empty field is stored as NULL.

Every batch of a window carries its source, so the row gets one even if the first batch is lost.

**Server args.** Stored as `gen_ai.server.args` for both engines, **only the settings `signal_names.json` lists in `allowed_args`** (per engine; anything else from the engine's reply or `--engine-config` is dropped, so credentials such as SGLang's `api_key`, `admin_api_key`, `ssl_keyfile_password` or a vLLM `hf_token` never reach the store; without `signal_names.json` no server args are stored): the settings both engines have are under shared names (its `args` list, e.g. `parallel.tensor_parallel_size` for vLLM's `vllm.parallel.tensor_parallel_size` and SGLang's `tp_size`; values as each engine reports them), the rest under the engine's own setting names (vLLM's without the `vllm.` prefix). On vLLM, block size and KV dtype come from `vllm.cache_config_info`, so the row exists even without `--engine-config`. KV capacity and max context are also value rows, `gen_ai.server.kv_cache.capacity` and `gen_ai.server.context_length`. The same `/get_server_info` reply carries SGLang's server args. Each time the version is read (startup, after a failed scrape recovers, and when the engine restarts: an engine counter goes down or a `gauge_on_change` value such as vLLM's `process_start_time_seconds` changes, so a restart that fails no scrape is caught), every allowed top-level scalar arg is stored once in the `gen_ai.server.args` row in `metrics` (`value` 1, the args as `attributes`, e.g. `tp_size`, `attention_backend`, `disable_custom_all_reduce`). Two nested objects hold config SGLang resolves at startup and are kept: from `internal_states[0]`, each scalar missing at the top level or different from it, as `internal.<name>` (e.g. `internal.effective_max_running_requests_per_dp` = 2048 while the top-level `max_running_requests` is `null`; `last_*` runtime stats are skipped), and `cuda_graph_config`, flattened to `cuda_graph_config.<phase>.<key>` (`backend`, `max_bs`, and the captured sizes as JSON text). Other nested objects are skipped. vLLM has no such endpoint: its launcher passes the args in a JSON file with `--engine-config`, stored the same way, in `gen_ai.server.args` (nested values as JSON text). Its keys are `vllm.<group>.<name>` (groups `parallel`, `cache`, `scheduler`, `attention`, `model`, `compilation`, `kernel`, `static_config`, e.g. `vllm.scheduler.max_num_seqs`), or `gitm.*` for gitm-only values such as `gitm.calibration_run_id`; SGLang's args keep their raw names. The collector stores the file's allowed keys, and reads the file again on every one of those occasions, so a launcher that rewrites it before restarting the engine has its new values stored; a file that becomes unreadable keeps the last good copy. For SGLang a file's keys are added, and the engine's own answer wins on a clash. The row rides in a gauge batch, so a database outage at that moment loses it until the next recovery.

**vLLM server-args gap.** vLLM exposes its run config only in its start log, its process command line, or `/server_info` behind `VLLM_SERVER_DEV_MODE=1` (not for production: dev mode also enables engine-changing endpoints such as `/sleep` and `/collective_rpc`). Always on, it exposes only `vllm:cache_config_info`, `/version` and `/v1/models`. So without `--engine-config`, vLLM's `gen_ai.server.args` row holds only `cache.block_size` and `cache.cache_dtype` (from `cache_config_info`); parallel sizes, scheduler limits, compilation and CUDA-graph settings, the attention, MoE and all-reduce backends, model shape and the calibration id are not stored. A guaranteed source is still to be designed.

## Tick scheduling

Ticks run on absolute deadlines: a slow tick does not push every later tick back. If a tick runs past the next deadline, the missed ticks are skipped and counted (`tick_overruns`, and `ticks_skipped` on the window), and the next tick runs one full period after the slow one finished; the loop never bursts to catch up.

## Worked example (120 s window, 1 s tick, healthy engine and 8 GPUs, no NVLink link fields)

Per tick: the gauge series of the engine (a few to a few dozen) plus 8 x (number of GPU gauge fields) GPU rows. At window close: one delta row per counter series, one row per histogram bucket and one sum/count row per histogram series, 8 rows per GPU counter field, and the closing `windows` update. Measured on the H200 node (8 GPUs, the full field table, SGLang 0.5.23): 76,292 rows in 732 s, about 12,500 rows per 120 s window. The vLLM run before its engine died wrote about 12,300 per 120 s.

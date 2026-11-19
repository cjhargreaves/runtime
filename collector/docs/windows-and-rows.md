# Windows and rows

All of this is implemented in `WindowAggregator` (`aggregator.cpp`), which is pure logic driven by the caller's clock: no threads, sockets or sleeping.

## Vocabulary

| Term | Meaning |
| -- | -- |
| tick | one pass of the scrape loop, every `--tick-ms` (1 s) |
| sample | one parsed line of the engine's page: name, labels, value |
| reading | one DCGM value for one GPU (and one NVLink, for link fields) and one field |
| series | one name plus one label set |
| window | a span of `--window-ms` or `--window-s` (120 s) that the aggregator groups rows into; one `windows` row |
| batch | the rows destined for one window, passed from the scrape thread to the writer |

## Window lifecycle

- The first window opens at the first **successful** scrape (200 with at least one sample). Failures and skipped ticks before it belong to no window.
- In `--mode gpu-only` a successful GPU read stands in for the scrape everywhere in this section: it opens, extends and ends windows, and a failed read is a scrape failure. Its windows carry only GPU rows, and their `model_name`, `engine_name` and `engine_version` are NULL.
- It has a planned end of start + window length. It ends on the first successful scrape **at or after** that time, and the next window starts at that same instant. Windows are contiguous, so no counter increment falls between two of them.
- A window can end early in three cases: a counter went down (a **reset**), the machine paused or its clock stepped (a **pause**), or the collector was stopped. A reset or a pause closes it one tick after its last good scrape, with the deltas up to that scrape. A stop uses a final scrape if the endpoint answers, and closes without delta rows if it does not.
- After a reset or a pause the next window opens at the first good scrape afterwards. The time in between is real time that belongs to no window, and it shows as the gap between two consecutive windows.
- The `windows` row is created by the writer when the first batch of the window arrives, with `window_end` set to the **planned** end. It is updated when the window closes (actual end plus coverage). A row with NULL coverage is a window that was never closed cleanly.

## Rows produced

A row (`MetricRow`) has: `window_id`, `host_name`, `run_id` (always NULL; the collector knows nothing of runs), `sample_ts`, `key`, `device_id` and `link_id` (GPU rows only, otherwise NULL), `value`, `sample_count` (histogram sum/count rows only) and `attributes` (JSON). The attributes of an engine row are the sample's labels **minus `model_name`** (constant per server and stored on the window), plus any fixed attributes from the alias entry (for example `token_type`).

### On every successful scrape

| Alias shape | Row |
| -- | -- |
| `gauge` | one row per series: `key` = the entry's core key, `value` = the sample's value, `sample_ts` = the scrape time |
| `info` | one row the first time a label set is seen, then never again while the collector runs |
| `counter`, `histogram`, `histogram_sum_count` | nothing now; these are stored at window close |
| no alias entry | `vllm:*` names only: one `vllm.unmapped.<name>` row the first time the name is seen after a start, with that sample's value and labels. `*_created` lines are never recorded. SGLang names a table misses are not recorded |

GPU gauges (`--gpu-source`): one row per device (and per link for link fields) for every field whose shape is `gauge`, on every Nth tick where N is the field's `every` (1 for all current fields). Blank DCGM values are skipped, so a field with no value that tick has no row.

### At window close

| Alias shape | Rows |
| -- | -- |
| `counter` | one delta row per series, `sample_ts` = the close time |
| `histogram` | one delta row per bucket (attribute `le` kept), plus one row per series with `value` = the sum's delta and `sample_count` = the count's delta |
| `histogram_sum_count` | only the sum/count row; the buckets are recognised (so they are not "unmapped") and dropped |
| GPU `counter` fields | one delta row per device (ECC errors, throttle time per reason) |

**Delta rule:** `value_at_close - value_at_open`, where the baseline is captured when the window opens. A series born mid-window has baseline 0. If the value went down, the delta is the current value (the counter restarted from zero). A GPU series with no baseline (its reading was blank or the poll failed when the window opened) gets no delta rather than one measured from zero, and a failed poll at window open leaves the whole window without GPU deltas.

## Reset detection

On every successful scrape the aggregator compares each watched counter with the **previous scrape**: all plain counters and the `_count` of every histogram family, and for GPUs every counter field. If any went down, the engine or driver restarted. The open window is closed one tick after its last good scrape, **with the deltas up to that scrape** (all one lifetime of the counters) and its coverage, `counter_resets_detected` is incremented, `collector: a counter went down ...` is logged, and a new window opens with this scrape as its baseline. What the counters did between the last good scrape and the restart is not recorded. A window that spans a restart would otherwise report a small, plausible but wrong delta. A reset seen only by the final scrape at stop closes the window the same way.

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
- `engine_version`: from the engine's version endpoint, read at startup and again whenever a failed scrape recovers, so a restarted server with a new version is picked up by the next window; a window keeps the version it opened with. vLLM is asked at `/version`. For SGLang the endpoint is not verified: `/get_server_info` is tried first and `/server_info` second, reading a top-level `version` string from the JSON. An empty field is stored as NULL.

Every batch of a window carries its source, so the row gets one even if the first batch is lost.

## Tick scheduling

Ticks run on absolute deadlines: a slow tick does not push every later tick back. If a tick runs past the next deadline, the missed ticks are skipped and counted (`tick_overruns`, and `ticks_skipped` on the window), and the next tick runs one full period after the slow one finished; the loop never bursts to catch up.

## Worked example (120 s window, 1 s tick, healthy engine and 8 GPUs, no NVLink link fields)

Per tick: the gauge series of the engine (a few to a few dozen) plus 8 x (number of GPU gauge fields) GPU rows. At window close: one delta row per counter series, one row per histogram bucket and one sum/count row per histogram series, 8 rows per GPU counter field, and the closing `windows` update. Measured on the H200 node (8 GPUs, the full field table, SGLang 0.5.23): 76,292 rows in 732 s, about 12,500 rows per 120 s window. The vLLM run before its engine died wrote about 12,300 per 120 s.

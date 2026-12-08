# Architecture

## Processes and threads

One process, four threads.

| Thread | Owns | Does |
| -- | -- | -- |
| main | signal flag, stats printing | starts the loop, sleeps in 100 ms steps, prints the periodic `stats` line, and on SIGINT or SIGTERM calls `stop()` |
| scrape | HTTP client, GPU source, `WindowAggregator`, self-cost meter | one tick per `--tick-ms`: fetch, parse, GPU read, aggregate, enqueue |
| writer | the Postgres connection, window ids, retry queue | takes batches off the queue and writes them; the only thread that writes rows |
| lock | `HostLock` and its own Postgres connection | checks the host lock about once a second; if another collector took the host, sets the stop flag and exit code 1. It never writes rows |

The scrape thread never waits on Postgres. A slow lock check does not hold up the stats either, but a shutdown waits for it. Between the two threads is a bounded queue of **batches** (`--max-queue`, default 1024).

## Data path

```
engine /metrics ──HTTP──► parse_exposition ─► Samples ─┐
DCGM host engine ─C API─► DcgmGpuSource ────► Readings ┼─► WindowAggregator ─► Batches ─► queue ─► writer ─► Postgres
                                                       ┘
```

A **batch** (`Batch` in `aggregator.h`) holds the rows for one window: a local `window_seq`, the window's start and planned end, optionally `closed_at` and `coverage` (set together on the batch that ends the window), the window's `source` (model, engine, version) and the `MetricRow`s. The scrape thread cannot know database ids, so rows carry only the sequence number; the writer opens the `windows` row on first sight of a sequence, receives the generated `window_id` and stamps it on the rows.

Per tick the aggregator can emit: the closing batch of the window that just ended (if any, or one closed at the last good scrape after a pause or reset), this scrape's gauge rows for the current window, and with `--engine-log` a batch of log rows.

## Startup sequence (`main.cpp`)

1. `default_connect_timeout()` sets `PGCONNECT_TIMEOUT=5` unless the environment already has one.
2. Parse options. An error prints the message and the usage and exits 2; `--help` prints usage and exits 0.
3. Connect once to the database. A failure prints the libpq error (and a note if the default connection string was used) and exits 1. This connection is kept as the lock connection: it takes the advisory lock for `--host` (retried for 3 s, since a killed predecessor's lock is freed a moment later). A refusal prints `another collector is already running for host "<label>"` and exits 1, before anything is probed or written. The writer makes its own connection.
4. Find the engine (`attach`): fetch `--url`, or probe `localhost:8000` then `localhost:30000`; a URL is a hit when it answers HTTP 200 and its page names exactly one of `vllm` or `sglang` (`# HELP`/`# TYPE` lines count). Probe timeout is the larger of 4 ticks and 10 s. No engine found: prints one line per URL tried and exits 2. `--mode gpu-only` skips this step and step 5, and uses an empty alias table.
5. Load the alias table: `--aliases`, else `data/vllm_aliases.json` or `data/sglang_aliases.json` beside the binary. A table whose `engine` differs from the detected engine exits 2; an unreadable or invalid table exits 1.
5b. With `--engine-log`, load `data/<engine>_engine_log.json` (invalid: exit 1). Then load `data/signal_names.json` (absent: engine keys are stored, with a note); it exits 1 if invalid, or if an engine core key (or with `--engine-log` a log row key) has no entry.
6. If `--gpu-source` is `fake` or `dcgm`, load the field table (`--gpu-fields`, else `data/dcgm_fields.json` beside the binary). For `dcgm`, connect to nv-hostengine, enumerate GPUs and set up the watch (see data-tables.md); a failure exits 1.
7. Install SIGINT and SIGTERM handlers (they set a flag; nothing else).
8. Probe the engine's version once and print what each endpoint said, then print the `mode ...` line and start the scrape, writer and lock threads. `--mode loop` then prints one JSON line on stdout (`host_name`, `engine`, `metrics_url`). `--mode gpu-only` probes no version.

Logging goes to stderr; there is no log file option (redirect it).

## One tick (`ScrapeLoop::scrape_thread`)

1. Compare the wall clock and the loop's own steady clock since the previous tick. If they differ by more than the pause threshold (the larger of 5 s and 5 ticks), close the open window at its last good tick, with the deltas up to its last good scrape (a suspend or a clock step).
2. Fetch the page. A transport error, a non-200, a body over 32 MiB, or a timeout counts as a **scrape failure** and logs `scrape failed: <reason>` once until it recovers (`scrape recovered`, which also refreshes the engine version). A 200 that parses to zero samples also counts as a failure.
3. Parse (fail-open: a malformed line is counted in `skipped_lines`, the rest still parse).
4. If a GPU source exists, read it. A failed read counts in `gpu_read_failures` and the tick carries on without GPU data. **The GPU read happens only after a successful, non-empty scrape**, so a dead engine also silences GPU rows. In `--mode gpu-only` there is no fetch: the GPU read takes steps 2 to 4, and a failed read also counts as the tick's scrape failure.
5. Check the clocks again (a step inside the request is caught here), then hand samples and readings to the aggregator, which returns batches. Enqueue each batch; if the queue refuses one it is counted (`batches_dropped`) and noted toward the window.
6. Record the tick's cost, then wait for the next absolute deadline. If the tick ran past it, the missed ticks are skipped and counted (`tick_overruns`, and `ticks_skipped` on the window); the loop does not burst to catch up.

## Writer behaviour (`ScrapeLoop::write_batch`)

For each batch: retry any waiting closing batches first; then connect if there is no connection; sweep stale windows if the connection is new; open the `windows` row if this sequence has none; insert the rows in one transaction; if the batch closes the window, fold in the batches it lost and write the actual end and the coverage. Failure handling and outage behaviour are in database-and-operations.md.

## Shutdown

If the lock thread saw the host taken over, the process aborts instead (no closing batch, so it does not write under a label it no longer owns) and exits 1. While our own old session still holds the lock, the lock thread waits and ends it after 30 s (database-and-operations.md). Otherwise `stop()` signals the scrape thread, which takes one last scrape and GPU read (if the endpoint still answers) and enqueues the closing batch of the open window; then the writer drains the queue and retries waiting closing batches once. The lock thread is joined before the final stats, so a shutdown waits for a lock check still in progress. The process then prints `final` totals and exits 0.

## Exit codes

| Code | When |
| -- | -- |
| 0 | `--help`, or a clean stop |
| 1 | cannot connect to Postgres at startup; another collector holds the lock for this host (at startup, or taken over later); alias, field, engine-log or signal-names table unreadable or invalid; an engine key with no signal-names entry; a bad `--engine-config` at startup; DCGM initialisation failed |
| 2 | bad option or missing value; no engine metrics found; the alias table is for a different engine |

## Source map (`src/`)

| File | Role |
| -- | -- |
| `main.cpp` | startup, signals, stats loop, lock thread |
| `options.{h,cpp}` | flags, defaults, `usage()`, executable-relative paths, connect-timeout default |
| `fetcher.{h,cpp}` | `HttpFetcher`: one reused libcurl handle, http/https only, no redirects, hard timeout, 32 MiB cap |
| `prometheus_parser.{h,cpp}` | text exposition to `Sample`s (name, labels, value) |
| `engine_detect.{h,cpp}` | engine identification, URL probing, version probe |
| `alias_table.{h,cpp}` | metric-name table loader and lookup |
| `signal_names.{h,cpp}` | the stored (OTel-style) keys, ops and attribute renames from `signal_names.json` |
| `engine_log.{h,cpp}`, `log_tail.{h,cpp}` | engine-log line table and parser; the log follower |
| `text.h` | small string helpers |
| `aggregator.{h,cpp}`, `window.h` | windows, deltas, coverage, resets (pure logic, no threads) |
| `gpu_fields.{h,cpp}`, `gpu_rows.{h,cpp}`, `gpu_source.{h,cpp}` | DCGM field table, GPU readings to rows, the fake source |
| `dcgm_gpu_source.{h,cpp}` | the DCGM C API source (built only with `-DGITM_WITH_DCGM=ON`) |
| `scrape_loop.{h,cpp}` | the two threads, the queue, the writer logic |
| `host_lock.{h,cpp}` | `HostLock`: take and poll the per-host advisory lock; tell our old session from a takeover |
| `db.{h,cpp}` | thin libpq wrapper: open/close window, insert rows, stale sweep, lock calls (`try_lock_host`, `lock_holder`, `terminate_backend`) |
| `self_cost.{h,cpp}` | the collector's own CPU, memory, timing meter, totalled per window and stored on its row at close |

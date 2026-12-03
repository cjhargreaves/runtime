# gitm collector

**v1** (ENG-83). A separate, attach-only C++ process. It scrapes a running vLLM or SGLang `/metrics` endpoint and DCGM GPU data once per tick and writes windowed rows to Postgres. It never starts, stops or changes the engine.

## What v1 contains

| Part | What it does |
| -- | -- |
| vLLM scrape | Parses Prometheus text; `data/vllm_aliases.json` maps 34 vLLM metric names to gitm keys (`data/sglang_aliases.json` 38 SGLang names). `data/signal_names.json` stores the signals both engines report under one engine-agnostic key (e.g. `gen_ai.server.requests.running`, `gen_ai.server.kv_cache.capacity`) and both engines' server args as one `gen_ai.server.args` row (only the settings on its `allowed_args` list, so credentials are never stored) with shared names for the settings they share, so one query reads either engine; a signal the engines expose in different shapes can be reshaped first (keep listed label values, map label values, drop buckets, scale, coarsen or sum over labels, rename labels, sum engine-log fields per window; docs/data-tables.md); code reading the engine keys for these must switch to the shared ones. Every engine key has an entry (the collector exits 1 otherwise), so no `vllm.*`/`sglang.*` key is stored: one-engine signals get OTel-style keys, log rows included. The one exception: unmapped `vllm:*` names are recorded once per start as `vllm.unmapped.*`, so the key alone identifies them. |
| GPU source | `--gpu-source dcgm` (DCGM 4.7 C API, 29 fields from `data/dcgm_fields.json` (3 NVLink 5 only), stored under OTel `hw.*` keys: power, temperature, utilization, clocks, throttle, ECC, XID, HBM row remap, NVLink errors (CRC on NVLink 4; malformed, symbol and effective on NVLink 5), memory used, profiling fractions, per-GPU NVLink totals), `fake` for tests, or `none`. |
| Windows | Gauges are stored every tick; counters and histograms as one delta per window; info rows once per label set, `gauge_on_change` rows (start time, memory sizes) when first seen and when they change, unmapped rows once per collector start, and the `gen_ai.server.args` row once per engine start. Each `windows` row records host, model, engine name and version, and tick coverage (expected, taken, skipped, scrape failures, dropped batches). |
| Writer | A separate thread writes to Postgres; the scrape thread never touches the DB. |
| Self-cost | Process CPU, memory, threads, tick and per-stage time, and writer backlog over each window's ticks, stored on its `windows` row when it closes (`self_*` columns). Not logged. |
| Recovery | Closes windows left open by a hard kill at the next start, handles pauses and clock jumps, and closes a window at its last good scrape, with the deltas up to it, when a counter goes down or a `gauge_on_change` value such as vLLM's start time changes (an engine or GPU restart), checked before the scrape is assigned to a window, so the next window carries the new engine's version. A Postgres outage loses no window: a closing batch that fails to write waits (up to 10 minutes of windows) and is retried before each new batch, so its deltas land after the database returns; only gauge batches written during the outage are lost, counted in the window's `batches_dropped` (the next tick reads gauges again). The stale-window sweep runs on every new connection and spares this process's open windows, so a window the collector gave up on is closed too. Each connect attempt is capped at 5 s (`PGCONNECT_TIMEOUT`, unless you set it, or `connect_timeout` in `--db`), and on shutdown with the database down gauge batches are skipped, so a Ctrl-C returns in about one timeout per closing batch. |

Not in v1: kernel traces, OTLP spans, per-link NVLink, the optimization loop (the `run_records` table exists but is empty).

GPU generation gaps (Blackwell, NVLink 5), unverified for lack of a Blackwell node:
- NVLink 5 has no CRC total: 497 (`error.type=nvlink_crc`) is NVLink 4 (Hopper) only. Blackwell splits link errors into malformed packets (1204), symbol errors (1214) and effective errors (1219), stored as `hw.errors` with `error.type` `nvlink_rx_malformed`, `nvlink_rx_symbol`, `nvlink_effective`. They are not a 1:1 substitute for CRC errors; read all `nvlink_*` error types for link integrity on either generation.
- The three NVLink 5 fields are in the table (DCGM 4.7.1's header: NVLink 5+ only, totals over all links) but have never been read on hardware. On the H200 they read blank and store no row (1219 showed N/A in job 820's `dcgmi dmon`).
- Row remap (393–396) is assumed to work on Blackwell; not checked.

Open normalisation items:
- Attribute names: only shared-key and OTel-defined ones are renamed; the rest stay the engine's.

Known gap, vLLM server args: vLLM exposes its run config only in its start log, its process command line, or `/server_info` behind `VLLM_SERVER_DEV_MODE=1` (not for production: dev mode also enables engine-changing endpoints such as `/sleep` and `/collective_rpc`). Always on, it exposes only `vllm:cache_config_info`, `/version` and `/v1/models`. So without `--engine-config`, vLLM's `gen_ai.server.args` row holds only `cache.block_size` and `cache.cache_dtype` (from `cache_config_info`); parallel sizes, scheduler limits, compilation and CUDA-graph settings, the attention, MoE and all-reduce backends, model shape and the calibration id are not stored. A guaranteed source is still to be designed. See docs/windows-and-rows.md.

## Build

Needs a C++20 compiler, CMake 3.24+, libcurl and libpq, and network on the first configure (CMake fetches Catch2 and nlohmann_json). Ubuntu: `apt install build-essential cmake libcurl4-openssl-dev libpq-dev`. macOS: `brew install cmake libpq`, and add `-DCMAKE_PREFIX_PATH=/opt/homebrew/opt/libpq`.

```
cmake -S . -B build            # add -DGITM_WITH_DCGM=ON for the DCGM source (Linux, needs datacenter-gpu-manager-4-dev)
cmake --build build
```

The DCGM source is Linux only. For a DCGM build on a Mac, `docker build -t gitm-collector .` (from this directory) builds the image, whose entrypoint is `gitm-collector`.

## Database

A local Postgres 18 with the schema, for running and testing:

```
docker compose -f ../deploy/collector/docker-compose.yml up -d
docker exec -i $(docker compose -f ../deploy/collector/docker-compose.yml ps -q db) psql -U gitm -d gitm < ../deploy/collector/schema.sql
```

Any Postgres 17+ works; apply `../deploy/collector/schema.sql` once. A database made before the unique key on `windows (host_name, window_start)` needs it added before this collector runs, because `open_window` relies on it: `create unique index if not exists windows_host_start_idx on windows (host_name, window_start)` (it fails while two windows share a host and start).

Retries do not duplicate a window or its rows: `open_window` returns the existing row for a host and start, and a closing batch whose insert may have committed before the connection was lost is counted in the table first and not inserted again. Known gaps: the row check is not a database constraint (two collectors under one `host_name` are refused, see below, but a lock lost in a database restart is only noticed within about a second); a gauge batch that committed before its reply was lost is counted as dropped; and shutdown with a frozen database still takes about one 10-second statement limit plus one 5-second connect timeout per window still waiting. Every statement is limited to 10 seconds, after which the connection is dropped (the statement may still be running), so a database that accepts the connection and then stops answering cannot block the writer for good.

The row check is a stopgap, not a guarantee. It only covers closing batches after a lost connection, it is not a database constraint, and it assumes one collector per node. That is enforced: at start the collector takes a Postgres advisory lock on its `--host` (one connection, kept for the life of the process, released by the server when it ends, so a `kill -9` never blocks the next start; the server frees it a moment after the socket closes, so a refused start is retried for 3 s first). A second collector with the same `--host` prints `another collector is already running for host "<label>"`, exits 1 after that wait and writes nothing. A thread of its own checks the lock about once a second, so a slow database does not delay the stats; a shutdown waits for a check still in progress, which can take several database timeouts. If the lock connection is lost (a database restart) it is taken again within about a second. If the connection is lost but our own old session still holds the lock (a check that got no answer), that is not a takeover: it waits, ends the old session after 30 s and takes the lock again, and collection continues meanwhile. If another collector took the lock, this one stops with exit 1 and writes nothing more (no final scrape or closing batch, the queue is dropped, no reconnect or sweep; its open windows are left for the next start's sweep). In that gap (until the next lock check finishes: about a second, longer when the database is slow, since one check can run several queries each with its own timeout; only if a second collector starts during a database restart) both write rows under the label, so gauges are doubled and counter deltas may overlap, and each one's sweep on reconnect can cut the other's open window short; nothing is deleted. The collector that stays closes its windows as usual, which sets their `window_end` and coverage again. The one that lost the lock never closes its last window: that window keeps NULL coverage, its final counter deltas and queued gauges are lost, and the next sweep ends it at its newest sample. Needs a direct Postgres connection, not a transaction-pooling proxy; over TCP a killed collector's lock can last until the server notices the dead connection (the node's unix socket is immediate). Planned for v2 (`collector_v2`), not in this branch: ids assigned by the collector, built from a batch-kind bit and the row's index in its batch. The `metrics` primary key is `(id, sample_ts)`, so with one collector per node an id only has to be unique among rows at the same sample time, and a retry reuses the batch and so the same ids. Every insert then becomes `ON CONFLICT DO NOTHING` and the key rejects repeats with no extra index, so gauge batches could be retried too and the check above could be removed. It needs `metrics.id` changed from `GENERATED ALWAYS` to an id the collector may supply, and a count of inserted rows compared with the batch size so an id collision is logged and not silently dropped.

## Test

```
ctest --test-dir build --timeout 60 --output-on-failure
```

The database tests use `GITM_PG_URL` (default `postgresql://gitm:gitm_dev@localhost:5432/gitm`, the compose database) and touch only rows with a host starting `catch2-test-host-` (one per test process, so `ctest -j` is safe). **If Postgres is not reachable they are skipped, not failed**, so a green run without the database above has not tested the writer. Check `ctest -R "stale|window|loop"` shows them taking more than 0.01 s.

## Try it without vLLM

Serve a saved metrics page and run against it, with the fake GPU source. Deltas are zero because the page never changes, but windows and rows are written.

```
mkdir -p /tmp/m && cp tests/fixtures/vllm_kimi_k26_live.txt /tmp/m/metrics
python3 -m http.server 8765 --directory /tmp/m &
export GITM_PG_URL=postgresql://gitm:gitm_dev@localhost:5432/gitm
build/gitm-collector --url http://127.0.0.1:8765/metrics --host try-it --gpu-source fake --window-s 5
```

Press Ctrl-C once after about 15 s, then `select count(*) from windows where host_name = 'try-it'` should be 3 or so. Delete the rows when done.

## Run

Apply the schema once (see Database). A Postgres that cannot be reached at startup stops the collector (exit 1, with the libpq error). Then:

```
build/gitm-collector --url http://127.0.0.1:8000/metrics \
  --db "host=/var/run/postgresql dbname=gitm user=$USER" \
  --host my-node --gpu-source dcgm
```

| Flag | Default | |
| -- | -- | -- |
| `--url` | probe | metrics URL. Omit it and the collector tries `http://localhost:8000/metrics` (vLLM), then `http://localhost:30000/metrics` (SGLang), and exits 2 asking for `--url` if neither answers. The engine is identified from the metric-family prefix (`vllm:`/`vllm_`, `sglang:`/`sglang_`) and its alias table is loaded to match |
| `--db` | `$GITM_PG_URL`, else `host=/var/run/postgresql dbname=gitm` | libpq connection string |
| `--host` | the machine's hostname | label stored on every window |
| `--gpu-source` | `none` | `none`, `fake` or `dcgm` |
| `--dcgm-host` | `localhost` | `host` or `host:port` of `nv-hostengine` |
| `--engine-config` | | JSON file of the engine's launch args, keys named `vllm.<group>.<name>` (e.g. `vllm.parallel.tensor_parallel_size`) or `gitm.*`, stored in `gen_ai.server.args` (the `vllm.` prefix dropped); read again at every version probe, including after an engine restart |
| `--engine-log` | | the engine's log file (e.g. `vllm serve ... \| tee FILE`); the lines in `data/<engine>_engine_log.json` become rows (per step, both engines: `gen_ai.server.step.prefill` / `.decode`, value = step time on vLLM with `--enable-logging-iteration-details`, NaN on SGLang; SGLang also `gen_ai.server.request.finished`; rows are per phase, so a vLLM mixed step's time is on both rows: don't sum time over both phases, see docs/windows-and-rows.md) |
| `--window-ms` / `--window-s` | 1000 / 1 | window length (pass one) |
| `--tick-ms` | 1000 | poll period |

Stop with **one** Ctrl-C. That closes the open window, with its self-cost. Run it on the same node as the engine, since overhead measured over a tunnel is the wrong machine's.

## Layout

`src/` code, `data/` alias, signal-name, engine-log and DCGM field tables, `tests/` Catch2 tests with real vLLM fixtures. The schema is in `../deploy/collector/schema.sql`; design in the Telemetry Design Note.

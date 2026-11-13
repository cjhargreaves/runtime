# gitm collector

**v1** (ENG-83). A separate, attach-only C++ process. It scrapes a running vLLM or SGLang `/metrics` endpoint and DCGM GPU data once per tick and writes windowed rows to Postgres. It never starts, stops or changes the engine.

## What v1 contains

| Part | What it does |
| -- | -- |
| vLLM scrape | Parses Prometheus text; `data/vllm_aliases.json` maps 20 vLLM metric names to gitm keys. Unmapped `vllm:*` names are recorded once per start as `vllm.unmapped.*`. |
| GPU source | `--gpu-source dcgm` (DCGM 4.7 C API, 19 fields from `data/dcgm_fields.json`: power, temperature, utilization, clocks, throttle, ECC, profiling fractions, per-GPU NVLink totals), `fake` for tests, or `none`. |
| Windows | Gauges are stored every tick; counters and histograms as one delta per window. Each `windows` row records host, model, engine name and version, and tick coverage (expected, taken, skipped, scrape failures, dropped batches). |
| Writer | A separate thread writes to Postgres; the scrape thread never touches the DB. |
| Self-cost | Process CPU, memory, threads, per-stage tick time, backlog and drops, logged every `--self-cost-interval-s` and summarized on clean exit. Log-only, not stored. |
| Recovery | Closes windows left open by a hard kill at the next start, handles pauses and clock jumps, and closes a window at its last good scrape, with the deltas up to it, when a counter goes down (an engine or GPU restart). A Postgres outage loses no window: a closing batch that fails to write waits (up to 64 windows) and is retried before each new batch, so its deltas land after the database returns; only gauge batches written during the outage are lost, counted in the window's `batches_dropped` (the next tick reads gauges again). The stale-window sweep runs on every new connection and spares this process's open windows, so a window the collector gave up on is closed too. Each connect attempt is capped at 5 s (`PGCONNECT_TIMEOUT`, unless you set it, or `connect_timeout` in `--db`), and on shutdown with the database down gauge batches are skipped, so a Ctrl-C returns in about one timeout per closing batch. |

Not in v1: kernel traces, OTLP spans, per-link NVLink, the optimization loop (the `run_records` table exists but is empty).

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

Retries do not duplicate a window or its rows: `open_window` returns the existing row for a host and start, and a closing batch whose insert may have committed before the connection was lost is counted in the table first and not inserted again. Known gaps: the row check is not a database constraint (a second collector with the same `host_name` could still duplicate rows); a gauge batch that committed before its reply was lost is counted as dropped; and shutdown with a frozen database still takes about one 10-second statement limit plus one 5-second connect timeout per window still waiting. Every statement is limited to 10 seconds, after which the connection is dropped (the statement may still be running), so a database that accepts the connection and then stops answering cannot block the writer for good.

The row check is a stopgap, not a guarantee. It only covers closing batches after a lost connection, it is not a database constraint, and it assumes one collector per node (the rule is a convention, not yet enforced). Planned for v2 (`collector_v2`), not in this branch: ids assigned by the collector, built from a batch-kind bit and the row's index in its batch. The `metrics` primary key is `(id, sample_ts)`, so with one collector per node an id only has to be unique among rows at the same sample time, and a retry reuses the batch and so the same ids. Every insert then becomes `ON CONFLICT DO NOTHING` and the key rejects repeats with no extra index, so gauge batches could be retried too and the check above could be removed. It needs `metrics.id` changed from `GENERATED ALWAYS` to an id the collector may supply, and a count of inserted rows compared with the batch size so an id collision is logged and not silently dropped.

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
| `--db` | | libpq connection string |
| `--host` | | label stored on every window |
| `--gpu-source` | `none` | `none`, `fake` or `dcgm` |
| `--dcgm-host` | `localhost` | `host` or `host:port` of `nv-hostengine` |
| `--window-s` | 120 | window length |
| `--tick-ms` | 1000 | poll period |
| `--self-cost-interval-s` | 10 | `0` for the exit summary only |

Stop with **one** Ctrl-C. That closes the open window and prints the self-cost summary. Run it on the same node as the engine, since overhead measured over a tunnel is the wrong machine's.

## Layout

`src/` code, `data/` alias and DCGM field tables, `tests/` Catch2 tests with real vLLM fixtures. The schema is in `../deploy/collector/schema.sql`; design in the Telemetry Design Note.

# Usage

## Build

Needs a C++20 compiler, CMake 3.24+, libcurl and libpq, and network on the first configure (CMake fetches Catch2 v3.8.1 and nlohmann_json v3.11.3).

```
cmake -S . -B build            # add -DGITM_WITH_DCGM=ON for the DCGM source (Linux, needs datacenter-gpu-manager-4-dev)
cmake --build build
```

- Ubuntu: `apt install build-essential cmake libcurl4-openssl-dev libpq-dev`.
- macOS: `brew install cmake libpq`, and add `-DCMAKE_PREFIX_PATH=/opt/homebrew/opt/libpq`. The DCGM source is Linux only.
- The build copies `data/` to `<build dir>/data` next to the binary. On Linux the binary also searches `<binary dir>/lib` for shared libraries (rpath `$ORIGIN/lib`).
- DCGM: the version of `libdcgm` must match the node's `nv-hostengine` (the H200 nodes run 4.7.1; the Dockerfile pins `1:4.7.1-2`).

### A node that cannot build it

A non-root node with no dev packages gets a folder built elsewhere for its architecture. From `runtime/collector` on a laptop with Docker running (an arm64 Mac needs `--platform linux/amd64` for an x86 node):

```
docker buildx build --platform linux/amd64 -t gitm-collector:amd64 --load .
cid=$(docker create --platform linux/amd64 gitm-collector:amd64) && mkdir -p out/lib
docker cp -L $cid:/usr/local/bin/gitm-collector out/ && docker cp -L $cid:/usr/local/bin/data out/
docker cp -L $cid:/usr/lib/x86_64-linux-gnu/libdcgm.so.4 out/lib/ && docker cp -L $cid:/usr/lib/x86_64-linux-gnu/libpq.so.5 out/lib/ && docker rm $cid
```

Ship `out/` as one folder (`gitm-collector`, `data/`, `lib/`). Nothing else is needed: the binary finds `data/` and `lib/` beside itself. Check the build result before replacing an existing folder; a failed build leaves nothing to copy.

## Run

```
gitm-collector --gpu-source dcgm --host <label>
```

Everything else is found by default. Prerequisites: the schema is applied (`../deploy/collector/schema.sql`), Postgres is reachable, an engine is serving `/metrics` on 8000 or 30000 (or `--url` names it), and for `dcgm` an `nv-hostengine` is reachable (default `localhost`, port 5555).

### Flags

| Flag | Default | Meaning |
| -- | -- | -- |
| `--mode M` | `default` | `default`: attach to an engine, exit 2 if none. `loop`: the same, and once attached print one JSON line on stdout (`host_name`, `engine`, `metrics_url`) for the loop that started it. `gpu-only`: no engine, GPU readings only; needs `--gpu-source fake` or `dcgm`; ignores `--url`, `--aliases`, `--engine-config` and `--engine-log`, with a note on stderr |
| `--url URL` | probe `http://localhost:8000/metrics` then `http://localhost:30000/metrics` | full metrics URL. Needed when the engine is elsewhere or hidden behind a proxy that does not forward `/metrics` |
| `--db CONNINFO` | `$GITM_PG_URL`, else `host=/var/run/postgresql dbname=gitm` | libpq connection string or URL |
| `--host NAME` | the machine's name | `host_name` stored on every row; use it to tell runs or engines apart |
| `--aliases FILE` | `data/<engine>_aliases.json` beside the binary | alias table override |
| `--gpu-source S` | `none` | `none`, `fake` (8 synthetic GPUs, for testing) or `dcgm` (needs a DCGM build) |
| `--gpu-fields FILE` | `data/dcgm_fields.json` beside the binary | DCGM field table override |
| `--dcgm-host HOST[:PORT]` | `localhost` | nv-hostengine to connect to (`dcgm` only) |
| `--engine-config FILE` | none | JSON object of the engine's launch args (vLLM has no endpoint for them), e.g. `{"vllm.parallel.tensor_parallel_size":8,"vllm.scheduler.max_num_seqs":256,"gitm.calibration_run_id":"..."}`, only the settings on `signal_names.json`'s `allowed_args` are stored, once per engine start, in the `gen_ai.server.args` row (`vllm.` prefix dropped; nothing without `signal_names.json`); nested values kept as JSON text; read again at each version probe (startup, a recovered scrape, an engine restart); a bad file at startup exits 1, later the last good copy is kept; ignored in `gpu-only`. Without it vLLM's row has only the cache settings from `cache_config_info` (see windows-and-rows.md, vLLM server-args gap) |
| `--engine-log FILE` | none | the engine's log, followed from its end on every good tick; the lines in `data/<engine>_engine_log.json` become rows (see data-tables.md). A missing file is retried every tick; ignored in `gpu-only` and for an engine with no line table. SGLang needs `--decode-log-interval 1` to log every decode step |
| `--window-ms N` | 1000 | window length in milliseconds; at least one tick (with no window flag, a `--tick-ms` over 1000 sets the window to one tick). Below 1000 gives counters and histograms sub-second deltas |
| `--window-s N` | 1 | the same, in seconds; pass one of the two |
| `--tick-ms N` | 1000 | scrape period |
| `--timeout-ms N` | 4 x tick, at most 10000 | per-scrape timeout (connect and transfer) |
| `--max-queue N` | 1024 | batches the writer may have waiting before gauge batches are dropped |
| `--stats-interval-s N` | 60 | print loop totals every N s; `0` = totals at exit only |
| `--help` | | usage, exit 0 |

All numbers must be positive whole numbers except `--stats-interval-s`, which also accepts `0`. Every flag takes a value.

### Environment

| Variable | Effect |
| -- | -- |
| `GITM_PG_URL` | database connection when `--db` is absent |
| `PGCONNECT_TIMEOUT` | libpq connect timeout in seconds; the collector sets 5 if unset; a `connect_timeout=` inside `--db` overrides it |
| libpq's own (`PGHOST`, `PGUSER`, `PGPASSFILE`, ...) | honoured for anything the connection string leaves out |

### Database access

With no `--db` and no `GITM_PG_URL` the collector connects over the unix socket as the **OS user**. Over a socket, peer authentication only accepts the Postgres role named like that OS user, so that role must be able to insert into `metrics` and `windows` and update `windows`. On the H200 node that is `pamela` (the table owner); the `gitm` role is refused over the socket. For another role, give `--db` or `GITM_PG_URL`; keep passwords in `~/.pgpass`, not on the command line.

### Stopping

One Ctrl-C (SIGINT) or SIGTERM. The collector logs `stopping, closing the open window`, takes a last scrape, writes the closing batch, drains the queue and prints the totals. Send the signal once; a second signal does nothing extra. If the database is down at that moment, shutdown takes about one 5 s connect attempt per closing batch still waiting.

### Logs

Everything goes to stderr, so redirect it for a file:

```
gitm-collector --gpu-source dcgm --host my-node > collector.log 2>&1
```

What appears: startup lines (`found <engine> metrics at <url>`, `using DCGM: N GPUs, M NVLink entities`, the engine version probe, `scraping ...`), a `collector: stats ...` line every 60 s, one-off event lines (scrape failed/recovered, engine log unreadable/readable again, counter reset, clock step, write failed, stale windows closed), and at exit `collector: final ...`. The collector's own cost is not logged: it is on each closed window's row. The field meanings are in database-and-operations.md.

## Examples

Stock vLLM on port 8000, DCGM, node database:

```
gitm-collector --gpu-source dcgm --host kimi-h200-vllm
```

SGLang on 30000: the same command; the SGLang table is chosen from the metric prefix.

An engine behind gitm's live-loop server (its proxy on 8000 serves only `/v1/*` and `/health`; the engine's metrics are on 8100):

```
gitm-collector --url http://127.0.0.1:8100/metrics --gpu-source dcgm --host kimi-h200-alongside
```

GPU telemetry with no engine running (windows have NULL `model_name`, `engine_name`, `engine_version`):

```
gitm-collector --mode gpu-only --gpu-source dcgm --host kimi-h200-idle
```

Started by a loop, which reads the host label from stdout:

```
gitm-collector --mode loop --gpu-source dcgm --host kimi-h200-vllm
{"engine":"vllm","host_name":"kimi-h200-vllm","metrics_url":"http://localhost:8000/metrics"}
```

A specific database and a 30 s window:

```
gitm-collector --db "host=db.internal dbname=gitm user=collector" --window-s 30 --host my-node
```

Try it without an engine or GPU (a saved page, fake GPUs, local Postgres; deltas are zero because the page never changes):

```
mkdir -p /tmp/m && cp tests/fixtures/vllm_kimi_k26_live.txt /tmp/m/metrics
python3 -m http.server 8765 --directory /tmp/m &
export GITM_PG_URL=postgresql://gitm:gitm_dev@localhost:5432/gitm
build/gitm-collector --url http://127.0.0.1:8765/metrics --host try-it --gpu-source fake --window-s 5
```

Press Ctrl-C once after about 15 s; `select count(*) from windows where host_name = 'try-it'` should be about 3. Delete the rows afterwards.

## Run it on a node inside a job container

The container shares the host network, so it reaches the engine's port and nv-hostengine on `localhost`. Mount the Postgres socket directory (`/var/run/postgresql`) and the folder holding `gitm-collector`, `data/` and `lib/`; the container user must map to a role with access to the tables. One collector per `host_name`: a second collector with the same label would have the first's open window closed by its stale sweep.

## Troubleshooting

| Message or symptom | Cause and fix |
| -- | -- |
| `db: cannot connect ...` then `that was the default (...)` | the default socket connection failed: Postgres down, socket directory not mounted, or the OS user has no role. Set `GITM_PG_URL` or `--db` |
| `no engine metrics found:` then URLs | nothing answered on 8000 or 30000, or the page named no engine, or both. Pass `--url` |
| `... is the 'vllm' alias table but the endpoint serves sglang metrics` | `--aliases` names the wrong table; drop it |
| `alias table: cannot open <path>` or `gpu fields: cannot open <path>` | `data/` is not beside the binary; ship it or pass the flag |
| `error while loading shared libraries: libdcgm.so.4` | `lib/` is missing beside the binary |
| `this build has no DCGM support` | built without `-DGITM_WITH_DCGM=ON` |
| `DCGM: cannot connect to nv-hostengine at ...` | no host engine at that address; check `--dcgm-host` and port 5555 |
| `scrape failed: Couldn't connect to server` repeating | the engine is down or the URL is wrong; no rows (GPU included) are written until it recovers |
| `Peer authentication failed for user ...` | the role does not match the OS user over a socket; use a role named like the OS user or connect over TCP |

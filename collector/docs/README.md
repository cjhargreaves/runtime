# gitm-collector documentation

`gitm-collector` is a standalone, attach-only C++20 process. Once a second it reads a running vLLM or SGLang `/metrics` page and, optionally, DCGM GPU readings, groups what it reads into fixed-length **windows**, and writes the result to Postgres. It never starts, stops, signals or changes the engine, and it knows nothing about gitm, runs or trials.

These pages describe the code on branch `collector_v2` (`runtime/collector/`). They state what the code does; where something is a known gap, it says so.

| Page | Read it to learn |
| -- | -- |
| [architecture.md](architecture.md) | the threads, the startup sequence, the data path from a scrape to a row, shutdown, exit codes |
| [usage.md](usage.md) | building, shipping to a node, running, every flag and environment variable, logs, examples |
| [windows-and-rows.md](windows-and-rows.md) | exactly which rows each scrape and each window close produces, deltas, coverage, resets, pauses |
| [data-tables.md](data-tables.md) | the alias tables and the DCGM field table: format, current contents, how to edit |
| [database-and-operations.md](database-and-operations.md) | what is written to Postgres, outage behaviour, stale-window sweep, self-cost, failure modes, tests, known gaps |

## One-minute summary

```
gitm-collector --gpu-source dcgm --host <label>
```

- Finds the engine itself: tries `http://localhost:8000/metrics`, then `http://localhost:30000/metrics`, and decides vLLM or SGLang from the metric-name prefix.
- Loads that engine's alias table from `data/` beside the binary.
- Writes to the node's own Postgres (`host=/var/run/postgresql dbname=gitm`, as the OS user) unless `GITM_PG_URL` or `--db` says otherwise.
- Every tick (1 s): one scrape, one GPU read; gauges are stored as read.
- Every window (1 s): counters and histograms are stored as one delta per series; the `windows` row records host, model, engine, version and how complete the window is.
- Stop it with one Ctrl-C (SIGINT) or SIGTERM: it closes the open window and prints its totals.

## Layout of `runtime/collector/`

| Path | Contents |
| -- | -- |
| `src/` | the code (see architecture.md for a file-by-file map) |
| `data/` | `vllm_aliases.json`, `sglang_aliases.json`, `signal_names.json`, `vllm_engine_log.json`, `sglang_engine_log.json`, `dcgm_fields.json`; shipped beside the binary |
| `tests/` | Catch2 tests with real vLLM fixtures; database tests need a local Postgres |
| `Dockerfile` | builds the DCGM-enabled binary and an image whose entrypoint is `gitm-collector` |
| `CMakeLists.txt` | build; copies `data/` next to the binary; sets rpath `$ORIGIN/lib` on Linux |
| `README.md` | short overview |
| `../deploy/collector/schema.sql` | the tables the collector writes to |

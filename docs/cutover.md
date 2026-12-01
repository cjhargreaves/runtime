# Canary → candidate cutover

Deployable drain/swap front door extracted from Gaurang’s deleted test server.
Clients talk to the proxy; promote flips upstream to a ready canary; rollback
flips back. In-flight requests finish on the engine they started on.

## Install

```bash
pip install 'gitm-labs[cutover]'
```

## Pieces

| Module | Role |
|--------|------|
| `gitm.cutover.proxy` | Forward `/v1/*`, atomic `POST /admin/upstream` with drain |
| `gitm.cutover.switch` | ENG-81 `healthy` gate + promote / rollback / demo |
| `gitm.cutover.record` | ENG-72-shaped run record (`promoted` / `rolled_back`) |

Promote requires an ENG-81 summary with `healthy: true`. Rollback records the
summary result and proceeds even if it is unhealthy. Both switches check the
destination's `GET /health` before moving traffic.

## Local pass (stub upstreams)

```bash
python3 scripts/cutover_pass_demo.py --out /tmp/cutover_run_record.json
```

Holds a real completion open across each swap (so drain is non-idle), checks
that new requests hit the new engine, and writes a run record with one
`promoted` and one `rolled_back` event (both `drained: true`). ENG-81 window is
stubbed if `--health-window` is omitted.

## Live cutover demo

1. Start two serving endpoints, one stable and one canary. Either role can use
   vLLM or SGLang. Start the canary with the candidate configuration.
2. Supply an ENG-81 `node_health_window.json` produced by `gitm-node-health summarize`.

Each endpoint must expose `GET /health` and OpenAI-compatible `POST /v1/completions`
with both JSON and SSE responses. The streaming check uses `ignore_eos`, and the
proxy requests usage with `stream_options.include_usage`. The demo uses each
server's default model and sends requests without credentials. For client traffic
that specifies a `model`, configure both servers to accept the same served model
name and the request parameters your clients use. The proxy forwards `/v1/*` routes.

```bash
python3 scripts/cutover_pass_demo.py \
  --stable-url http://127.0.0.1:8001 \
  --canary-url http://127.0.0.1:8002 \
  --health-window /path/to/node_health_window.json \
  --out cutover_run_record.json
```

To call the switches directly, start the proxy with a short admin socket path
that fits the AF_UNIX limit.

```bash
python3 -m gitm.cutover proxy \
  --upstream http://127.0.0.1:8001 \
  --port 8000 \
  --admin-socket /tmp/gitm-cutover.sock

python3 -m gitm.cutover promote \
  --admin-socket /tmp/gitm-cutover.sock \
  --canary-url http://127.0.0.1:8002 \
  --health-window node_health_window.json \
  --out cutover_run_record.json

python3 -m gitm.cutover rollback \
  --admin-socket /tmp/gitm-cutover.sock \
  --stable-url http://127.0.0.1:8001 \
  --reason 'failed_verdict:demo' \
  --health-window node_health_window.json \
  --out cutover_run_record.json
```

## Pass criteria

The live demo confirms that a streaming completion stays in flight across each
swap and ends with `[DONE]`. It also sends a fresh completion after each swap.
The run record contains one `promoted` and one `rolled_back` event with
`drained: true` and the ENG-81 summary result read before each switch.

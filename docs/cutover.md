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

To call the switches directly, use a short Unix socket path inside a private
directory owned by the account running the proxy. Use the same socket path for
the proxy and both switches.

```bash
ADMIN_DIR=$(mktemp -d /tmp/gitm-cutover.XXXXXX)
ADMIN_SOCKET="$ADMIN_DIR/admin.sock"
python3 -m gitm.cutover proxy \
  --upstream http://127.0.0.1:8001 \
  --port 8000 \
  --admin-socket "$ADMIN_SOCKET"

python3 -m gitm.cutover promote \
  --admin-socket "$ADMIN_SOCKET" \
  --canary-url http://127.0.0.1:8002 \
  --health-window node_health_window.json \
  --out cutover_run_record.json

python3 -m gitm.cutover rollback \
  --admin-socket "$ADMIN_SOCKET" \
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

## Gain verification

Call `gitm.cutover.verify.verify_gain` with a `measure_window` callback, an ENG-98
traffic profile callback, and an explicit objective name and fractional threshold.
Each measurement returns a `GainWindow` whose `value` is a higher-is-better score
for that objective. The verifier measures the baseline, promotes the candidate,
measures again, and keeps the candidate or restores the baseline according to
the gain and traffic comparison. Incomparable traffic returns inconclusive and
restores the baseline. Callers can supply a window combiner for an objective
that supports extending the verify window.

The run record holds both windows, the objective, threshold, verdict, restart
count, and stall seconds. Confidence is null pending the ENG-207 rule.
If rollback fails, the record also keeps the decision and the rollback error.
The last cutover event determines the recorded traffic state.

The CPU smoke run uses scripted measurements and simulated swaps.

```bash
python3 scripts/gain_verify_cases.py --out-dir /tmp/gain-verify
```

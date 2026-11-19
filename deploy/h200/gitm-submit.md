# gitm-submit — target interface

One script to run a traced job on the H200s over the Slurm REST API, from your
laptop, no SSH. It produces the baseline and noise-floor series without
requiring Slurm knowledge; the run record keys on the run ID this script mints.

- **Spec:** [gitm-submit: H200 job submit script](https://linear.app/git-machine/document/gitm-submit-h200-job-submit-script-rishith-mody-c2704067f5bb) · **Owner:** Rishith · **Reviewer / merge gate:** Sebastian.
- **Umbrella:** ENG-74. This doc is **ENG-75 (S1)** — the target interface, what already works, what changes, and the in-container command sequence. It describes the **v1 target**; where behavior isn't built yet it's marked **[v1]**.
- Start point: `deploy/h200/gitm-submit` on `main` (PR #182). Slurm stays the substrate; keep what works.

---

## What already works today (on `main`)

The current `gitm-submit` already does all of this — v1 keeps it:

- **Submit over the Slurm REST API with a per-person token, no SSH** (`SLURM_JWT` + `SLURM_API`). `run`, `ls`, `status`, `cancel`.
- **One whole node per job** (all 8 H200s), in a **throwaway container** (Pyxis/Enroot) with the node's **HF cache** (`/hf`) and **results dir** (`/out`) mounted. Container is deleted when the job ends.
- Flags: `--name`, `--model`, `--node` (pin `gitmachine-1`/`-2`), `--vllm-args`, `--capture-args`, `--image`, `--max-hours`, `--gitm-ref`, `--env KEY=VALUE`, `--dry-run`, and a custom command after `--`.
- Node paths resolve at run time from each node's `/etc/gitm-gpu/config` (`RESULTS_DIR`, `HF_CACHE`, `DEFAULT_IMAGE`), so each node uses its own cache/results.
- **Results land on the status page** (`gitm-labs.github.io/gpu-status`) when the job ends.
- Today results go to **`$RESULTS_DIR/<slurm jobid>/`** (+ `<jobid>.log`) on the node that ran the job — `RESULTS_DIR` defaults to `/var/lib/gitm/results` (root disk).
- **What the job runs in the container today** (synthetic load):
  ```bash
  gitm capture serve --out /out <--requests N --concurrency C …> -- \
    vllm serve "$MODEL" --tensor-parallel-size 8 --trust-remote-code <vllm flags>
  ```
  `gitm capture serve` launches vLLM under the CUPTI collector and drives its **own synthetic load** (`--requests`, `--concurrency`, fixed token counts), capturing a kernel-trace window.

## What changes in v1 (this spec adds)

| Area | Today | v1 target |
|---|---|---|
| **Run ID** | the Slurm job id | our own ID, minted by the script (format below) |
| **Results root** | `/var/lib/gitm/results/<jobid>/`, per-node root disk | durable `<results root>/<run id>/` (see [Run ID & results](#run-id--results-layout)) |
| **Inputs record** | only the Slurm comment | an `inputs.json` capturing exactly what the script was called with |
| **Load** | synthetic (`--requests`/`--concurrency`) | a **traffic replay file** as input; synthetic is never generated when a replay file is given |
| **Completion** | fire-and-forget (watch the page) | **block or poll** until the job ends |
| **Model** | takes any `--model`, relies on cache/download | **resident-model check**; never downloads; fail + name the node that has it |
| **Health** | none | **pre/post-run hook points** for the node health check (hooks only; the check logic lands separately) |

## Target interface

- **Inputs:** model; engine config (engine name + launch flags — vLLM now, SGLang when it lands); **traffic replay file**; trace output path; node (`gitmachine-1` | `gitmachine-2`).
- **Behavior:** write the Slurm job → submit → **block or poll until done** → copy results and logs to `<results root>/<run id>/`.
- **Output —** `<results root>/<run id>/`:
  - `trace/…` — the CUPTI kernel trace (multi-GB; may live on ephemeral scratch).
  - `engine.log` — the vLLM/SGLang server log.
  - `slurm.log` — the Slurm `%j.log`.
  - `inputs.json` — exact inputs: `run_id`, `slurm_job_id`, `submitter`, `node`, `model`, `hf_revision`, `engine`, `engine_version`, `engine_flags`, `replay_file`, timestamps, `status`.
- **Resident-model rule (enforced by the script, not policy):** one model stays resident per node — **Kimi K2.6 → `gitmachine-2`**, **DeepSeek V4 Pro → `gitmachine-1`**. Jobs change **config only**; the script **never downloads weights**. *Resident = weights in the node's HF cache, not a live server* — every job launches its own engine in its own container (launch flags can't change on a running process). The check requires the **complete requested snapshot** under `HF_CACHE` (from `/etc/gitm-gpu/config`; currently `/mnt/disks/scratch/hf_hub` on both nodes) on the target node: the resolved revision's weight files, **not** merely a `models--<org>--<name>` directory, which can also hold a config-only or half-finished download. The engine is then launched **local-files-only**, so a check that passes cannot be followed by a download at startup. Otherwise fail and name the node that has it. Weights are downloaded **outside this script** (the queue lane).
- **Run ID** is minted by the script (not the Slurm job id). It names the results directory and goes in the Slurm job comment; the Slurm job id is recorded in `inputs.json`.

## Run ID & results layout

Agreed in **ENG-76**:

```
<UTC>-<model-slug>-<node>-<rand4>
example:  20261021T174233Z-kimi-k26-gm2-7f3a
```

UTC-first (chronological sort, FS/Slurm-comment safe); `model-slug` from the HF id lowercased (`moonshotai/Kimi-K2.6` → `kimi-k26`); `node` `gm1`/`gm2`; `rand4` for same-second uniqueness. Outputs split by durability:

```
/mnt/gitm-runs/<run id>/          # durable: plain folder over a central GCS bucket (gcsfuse)
    record.json  inputs.json  engine.log  slurm.log
/mnt/disks/scratch/runs/<run id>/
    trace/...                     # ephemeral: multi-GB CUPTI traces (scratch wiped on VM stop/move)
```

`/mnt/gitm-runs` is one config value (`RESULTS_ROOT`), repointable later without touching run ids or loop code. The `record.json` schema is **ENG-72**'s job. *The gcsfuse bucket/mount is a separate ops step (feeds ENG-77); until it exists, runs land on the per-node `/var/lib/gitm/results`.*

## In-container command sequence

**Today (synthetic):** `gitm capture serve` serves vLLM under the collector and drives its own load — see above.

**v1 (replay):** launch the engine under the collector, fire the replay file at it, capture that window. The replay machinery is `python -m gitm.traffic --replay <adapter> <file> --fire` (adapters on `main`: **`mooncake`**, **`burstgpt`**; it drives `vllm bench serve` against a running server — see [`docs/TrafficReplayDoc.md`](../../docs/TrafficReplayDoc.md)).

**Sequence — attach + observe window [v1]:**
```bash
# 1. the trace directory must exist BEFORE vLLM starts. The in-process collector
#    opens its shard ($GITM_TRACE_OUT.<pid>) at CUDA init; if the directory is
#    missing then, that engine process is classified untraceable for its whole
#    lifetime, and no later step can recover its kernels.
mkdir -p /out/trace
# 2. collector env — BOTH vars, exported before vLLM initializes CUDA.
#    `gitm.tracer.injection.run_env(<path>)` renders the exact pair (and the
#    AMD equivalent); the driver reads these only at CUDA init.
export CUDA_INJECTION64_PATH=<prefix>/libgitm_inject.so
export GITM_TRACE_OUT=/out/trace/vllm.jsonl      # each process writes $GITM_TRACE_OUT.<pid>
# 3. launch vLLM under the collector, serving, in the background
vllm serve "$MODEL" --tensor-parallel-size 8 --trust-remote-code <engine flags> &
# 4. wait for http://127.0.0.1:8000/health
# 5. open a capture window in OBSERVE mode. --duration is COMPUTED BY THE SCRIPT
#    as the replay's own time span + a drain margin — not a fixed per-series
#    window: too short truncates the trace, too long pads it with idle.
gitm capture attach --port 8000 --out /out --duration <window_s> &
CAP_PID=$!
# 6. wait until the collector is ARMED before firing. `attach` first checks the
#    server, reads metrics and writes its predicted graph, so the window is not
#    open the instant the background process starts — a replay fired now could
#    outrun collection. `attach` arms by touching $GITM_TRACE_OUT.arm
#    (injection.arm()); block on that marker so the first requests land inside
#    the window.
until [ -e /out/trace/vllm.jsonl.arm ]; do sleep 0.2; done
# 7. fire the replay file at the running server
python -m gitm.traffic --replay mooncake <replay_file> --fire \
    --model "$MODEL" --base-url http://127.0.0.1:8000 --result-dir /out
# 8. wait for the window to close and the shards to merge before the job exits;
#    a non-zero status here means no usable trace, so fail the run on it.
wait "$CAP_PID"
```
`gitm capture attach` observe-mode "watches the server's own traffic," so it captures exactly the replay window rather than synthetic load — which matches the spec. **No flag is needed to suppress synthetic load:** this path launches `vllm serve` directly and attaches, so `gitm capture serve`'s synthetic driver (`--requests`/`--concurrency`) is never in the picture — there is nothing to turn off. For the **Kimi K2.6 baseline series** the adapter is **`mooncake`** and the model is served under its HF id (`moonshotai/Kimi-K2.6`), so no `--tokenizer` override is needed; point `--tokenizer` at the cache only for a model served under a local alias.

A single-command form — `gitm capture serve` taught to take a replay file and drive it itself, with no separate `attach` — was considered and **deferred to S3**: it isn't built yet, so v1 documents the attach + observe path that exists on `main` today.

Three things in this sequence are load-bearing. (a) The trace directory must
exist before `vllm serve` (step 1): `attach`'s own `mkdir` at arm time comes too
late for the engine process that already initialized CUDA. (b) `GITM_TRACE_OUT`
is the rendezvous, not a convenience: `attach` resolves the target's trace path
from the server's own environ and adopts it, so a server started with
`CUDA_INJECTION64_PATH` but no `GITM_TRACE_OUT` is classified **untraceable** —
*"the collector has nowhere to write and is inert"* — and the window opens on
nothing even when the replay succeeds; both vars must also be exported *before*
CUDA init, because the driver reads them once, when the engine is constructed.
(c) The replay must not fire until the `.arm` marker exists (step 6), or its
first requests run before the collector is armed. `gitm capture attach --list`
reports which servers qualify.

## CLI reference (today → v1)

| Flag | Status | Notes |
|---|---|---|
| `--name`, `--model`, `--node`, `--max-hours` | works | kept |
| `--vllm-args`, `--capture-args`, `--image`, `--env`, `--gitm-ref`, `--dry-run` | works | kept |
| `ls` / `status` / `cancel` | works | kept |
| `--replay <adapter> <file>` | **[v1]** | traffic replay input; disables synthetic load |
| `--wait` / poll-to-completion | **[v1]** | block or poll until the job ends |
| run id + `inputs.json` under `<results root>/<run id>/` | **[v1]** | replaces bare `<jobid>/` |
| resident-model check | **[v1]** | fail + name the node if weights absent; never downloads |
| pre/post health hooks | **[v1]** | hook points only; check logic lands separately |

## Not in scope

Multi-node jobs · HTTP job runner · queue policy/quotas · the health-check logic itself (hooks only) · model downloads (queue lane) · dashboard work beyond showing S4's results. Tokens and the cluster REST address are **never** written into the repo, this README, or Slack.

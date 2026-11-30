#!/usr/bin/env python3
"""ENG-238: one baseline run on an H200 node for the gap page. Default: Qwen3-8B on one GPU,
the endpoint the ENG-237 search ran (jobs 762, 789). The workload is sequential, fixed-length
prompts and outputs, one request at a time, so the planner's per-phase ceilings
(python -m gitm.planner.phase_manifest) apply to it exactly. MODEL=moonshotai/Kimi-K2.6 TP=8
PROMPT_TOKENS=512 OUTPUT_TOKENS=32 reproduces the ENG-104 job 339 shape instead.

Harness only: stock vLLM over HTTP, no gitm code. By default (COLLECTOR=start) this script
starts gitm-collector itself once vLLM is up, pointed at http://localhost:8000/metrics with
--host set to the node name the record and inputs.json carry, so no one has to attach it.
It needs a collector binary inside the job (COLLECTOR_BIN, default
/gitm/collector-bin/gitm-collector, the path Pamela's SGLang jobs use) and a database it can
write (GITM_PG_URL). Both are checked before vLLM loads, so a missing one costs seconds, not
the node. Inside the container GITM_PG_URL must be a TCP address (host=127.0.0.1 ...):
/var/run/postgresql is not mounted, so the collector's socket default can't connect. The
credentials come from whoever runs the database, not from this script. The collector reads
GPUs through DCGM (COLLECTOR_GPU_SOURCE=dcgm; its own default is none); gap.py keeps the
run's busiest GPUs when DCGM reports all eight. The collector is stopped with SIGINT after the settle, which closes its open window,
and its final stats line goes into inputs.json.

    gitm-job submit --name nicholas-eng238-qwen --model Qwen/Qwen3-8B         --node gitmachine-1 --max-hours 2 --         python3 -c "$(cat eng238_run.py)"

COLLECTOR=wait keeps the old behaviour (someone attaches, then
`touch /var/lib/gitm/results/JOB/collector_attached`); COLLECTOR=skip runs without one.

The page reads the windows by host and time. Whoever can read the database runs
`python -m gitm.telemetry.gap record.json --ceilings MANIFEST --db URL --save-telemetry t.json`,
or `--sql` to print the one query, and `--telemetry t.json` rebuilds the page from that file.

Writes to /out (the job's results folder):
  record.json   run_id, state, baseline_config, gitm.gpu, window_ids [] (windows join by time).
                state is "invalid", with invalid_reasons, when responses had the wrong token
                counts or the collector failed; gap.py refuses such a record
  inputs.json   node, started_at, finished_at: the span gap.py selects whole windows inside.
                It holds the windows of the first and last request; traffic_started_at and
                traffic_finished_at are the traffic's own
  requests.jsonl, vllm.log

baseline_config is built from what this script launches and sends, in the same shape as
gitm.planner.phase_manifest.run_config, never copied from a manifest. If the served revision
or vLLM version differs from the manifest's, the hash won't match and gap.py refuses the page.

Env: MODEL, TP (default 1), PROMPT_TOKENS (512), OUTPUT_TOKENS (32), MAX_BATCHED_TOKENS (4096),
TRAFFIC_S (900), COLLECTOR=start|wait|skip (start), COLLECTOR_BIN, GITM_PG_URL,
COLLECTOR_GPU_SOURCE (dcgm; none for a build without DCGM),
COLLECTOR_WAIT_S (1800, wait mode only), COLLECTOR_WINDOW_S (120, the attached collector's
window length, wait mode only), COLLECTOR_HOST (the host name the collector writes,
default this host's short name).
"""

from __future__ import annotations

import json
import os
import random
import re
import secrets
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

MODEL = os.environ.get("MODEL", "Qwen/Qwen3-8B")
OUT = Path(os.environ.get("OUT", "/out"))
PORT = 8000
URL = f"http://localhost:{PORT}"

# The knobs the ceilings are derived for. They go to vLLM and into the record from this one
# dict, so the record says what ran.
ENGINE_KWARGS = {"tensor_parallel_size": int(os.environ.get("TP", "1")), "max_num_seqs": 1,
                 "max_num_batched_tokens": int(os.environ.get("MAX_BATCHED_TOKENS", "4096"))}
PROMPT_TOKENS = int(os.environ.get("PROMPT_TOKENS", "512"))
OUTPUT_TOKENS = int(os.environ.get("OUTPUT_TOKENS", "32"))
TRAFFIC = f"sequential {PROMPT_TOKENS}-token prompts, {OUTPUT_TOKENS} output tokens"
# Kimi needs it to load its tokenizer; not a performance knob, so it's kept out of
# engine_kwargs and recorded in launch_args instead.
LAUNCH_ONLY = ["--trust-remote-code"] if "Kimi" in MODEL else []

TRAFFIC_S = float(os.environ.get("TRAFFIC_S", "900"))
COLLECTOR_WAIT_S = float(os.environ.get("COLLECTOR_WAIT_S", "1800"))
# The attached collector's window length (wait mode): its default, 120 s.
COLLECTOR_WINDOW_S = float(os.environ.get("COLLECTOR_WINDOW_S", "120"))
COLLECTOR = os.environ.get("COLLECTOR", "start")
COLLECTOR_BIN = Path(os.environ.get("COLLECTOR_BIN", "/gitm/collector-bin/gitm-collector"))
COLLECTOR_GPU_SOURCE = os.environ.get("COLLECTOR_GPU_SOURCE", "dcgm")
NODE = os.environ.get("COLLECTOR_HOST") or socket.gethostname().split(".")[0]


def log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {msg}", flush=True)


def now() -> str:
    # Microseconds, as Postgres keeps them: a window closed in the same millisecond as
    # finished_at must not look as if it closed after the run ended.
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def get(path: str, timeout: float = 10) -> bytes:
    with urllib.request.urlopen(URL + path, timeout=timeout) as r:
        return r.read()


def post(path: str, body: dict, timeout: float = 300) -> dict:
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def revision() -> str:
    hub = Path(os.environ.get("HF_HUB_CACHE", "/hf/hub"))
    ref = hub / f"models--{MODEL.replace('/', '--')}" / "refs" / "main"
    if not ref.is_file():
        sys.exit(f"{MODEL} is not in the node's HF cache ({ref}); not downloading it here")
    return ref.read_text().strip()


def gpus() -> tuple[str, int, str]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    names = {line.split(",")[0].strip() for line in out}
    if len(names) != 1:
        sys.exit(f"mixed GPUs: {names}")
    return names.pop(), len(out), out[0].split(",")[1].strip()


def baseline_config(rev: str, version: str) -> dict:
    """Same shape as gitm.planner.phase_manifest.run_config (a test checks the hashes)."""
    return {"model": MODEL, "hf_revision": rev, "engine": "vllm", "engine_version": version,
            "engine_kwargs": dict(ENGINE_KWARGS), "traffic": TRAFFIC}


def flags(kwargs: dict) -> list[str]:
    return [a for k, v in kwargs.items() for a in (f"--{k.replace('_', '-')}", str(v))]


def collector_preflight() -> str | None:
    """Why COLLECTOR=start can't run here, or None. Checked before vLLM loads."""
    if COLLECTOR not in ("start", "wait", "skip"):
        return f"COLLECTOR={COLLECTOR!r}: use start, wait or skip"
    if COLLECTOR != "start":
        return None
    if not (COLLECTOR_BIN.is_file() and os.access(COLLECTOR_BIN, os.X_OK)):
        return (f"no collector binary at {COLLECTOR_BIN} (set COLLECTOR_BIN; the image has none), "
                "or COLLECTOR=wait|skip")
    if not os.environ.get("GITM_PG_URL"):
        return "GITM_PG_URL is not set: the collector needs a database to write its windows to"
    return None


_STATS = re.compile(r"(\w+)=(-?\d+)")


def collector_stats(log_path: Path, label: str = "final") -> dict[str, int]:
    """The last `collector: <label> k=v ...` line of the collector's log, as numbers."""
    stats: dict[str, int] = {}
    for line in log_path.read_text(errors="replace").splitlines():
        if line.startswith(f"collector: {label} "):
            stats = {k: int(v) for k, v in _STATS.findall(line)}
    return stats


def first_sample_taken(log_path: Path) -> bool:
    """The collector has scraped /metrics successfully at least once.

    Its start-up line ("scraping ...") comes before the first sample. Traffic sent before
    that sample is folded into the counters' starting values and never shows in a delta,
    so the harness waits for a stats line with a tick that didn't fail."""
    stats = collector_stats(log_path, "stats")
    return stats.get("ticks", 0) > stats.get("scrape_failures", 0)


def start_collector() -> subprocess.Popen | None:
    """Start gitm-collector on vLLM's metrics; None if it exits or takes no sample in 60 s."""
    argv = [str(COLLECTOR_BIN), "--url", f"{URL}/metrics", "--host", NODE,
            "--gpu-source", COLLECTOR_GPU_SOURCE, "--stats-interval-s", "1"]
    log("collector: " + " ".join(argv) + " (database from GITM_PG_URL)")
    path = OUT / "collector.log"
    proc = subprocess.Popen(argv, stdout=open(path, "w"), stderr=subprocess.STDOUT)
    end = time.monotonic() + 60
    while time.monotonic() < end:
        if proc.poll() is not None:
            log(f"collector exited rc={proc.returncode} at startup:\n" + path.read_text(errors="replace")[-2000:])
            return None
        if first_sample_taken(path):
            log("collector took its first sample")
            return proc
        time.sleep(1)
    log("collector took no successful sample in 60 s; stopping it")
    stop_collector(proc)
    return None


def stop_collector(proc: subprocess.Popen | None) -> None:
    """SIGINT, so the collector closes its open window and prints its final stats."""
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        log("collector did not stop in 60 s after SIGINT; killing it")
        proc.kill()
        proc.wait()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    problem = collector_preflight()
    if problem:
        log(f"not starting: {problem}")
        return 1
    rev = revision()
    chip, count, driver = gpus()
    tp = ENGINE_KWARGS["tensor_parallel_size"]
    if count < tp:
        sys.exit(f"{count} GPUs visible, TP{tp} asked")
    count = tp  # the endpoint's GPUs; vLLM takes the first TP of them
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(tp))))
    short = MODEL.split("/")[-1].lower().replace(".", "")
    run_id = (f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{short}-"
              f"{'gm1' if NODE.endswith('1') else NODE}-{secrets.token_hex(2)}")
    log(f"run {run_id}: {MODEL}@{rev[:12]} on {count}x {chip}, collector host {NODE}")

    argv = ["vllm", "serve", MODEL, "--revision", rev, "--port", str(PORT),
            *flags(ENGINE_KWARGS), *LAUNCH_ONLY]
    log("vllm: " + " ".join(argv))
    vllm = subprocess.Popen(argv, stdout=open(OUT / "vllm.log", "w"), stderr=subprocess.STDOUT)
    collector: list[subprocess.Popen] = []
    try:
        return run(vllm, argv, run_id, rev, chip, count, driver, collector)
    finally:
        for proc in collector:  # only if run() left early with it still up
            stop_collector(proc)
        vllm.terminate()
        try:
            vllm.wait(120)
        except subprocess.TimeoutExpired:
            vllm.kill()


def run(vllm: subprocess.Popen, argv: list[str], run_id: str, rev: str, chip: str, count: int,
        driver: str, collector: list[subprocess.Popen]) -> int:
    deadline = time.monotonic() + 3600
    while True:
        if vllm.poll() is not None:
            log(f"vLLM exited rc={vllm.returncode}; see vllm.log")
            return 1
        try:
            get("/v1/models")
            break
        except OSError:
            if time.monotonic() > deadline:
                log("vLLM not ready after an hour")
                return 1
            time.sleep(5)
    version = json.loads(get("/version"))["version"]
    log(f"vllm ready, version {version}")

    # The span gap.py joins on takes whole windows only, so it must open before the window
    # holding the first request does, and close after the one holding the last.
    measure_from = now()
    if COLLECTOR == "start":
        # Our collector opens its first window at its first scrape, after measure_from, and
        # stopping it closes the last one, so no lead-in or settle is needed.
        proc = start_collector()
        if proc is None:
            return 1
        collector.append(proc)
    elif COLLECTOR == "wait":
        marker = OUT / "collector_attached"
        log(f"WAITING FOR COLLECTOR: attach to {URL}/metrics with host {NODE}, then touch "
            f"{marker} (up to {COLLECTOR_WAIT_S:.0f} s)")
        end = time.monotonic() + COLLECTOR_WAIT_S
        while not marker.exists():
            if time.monotonic() > end:
                log("no collector attached; stopping, since the run has nothing to measure it")
                return 1
            time.sleep(5)
        # Its open window started before measure_from; one full window of lead-in means the
        # window holding the first request starts after it.
        measure_from = now()
        log(f"collector attached; {COLLECTOR_WINDOW_S + 5:.0f} s lead-in so the window holding "
            "the first request opens inside the run")
        time.sleep(COLLECTOR_WINDOW_S + 5)

    rng = random.Random(238)
    started, n, bad = now(), 0, 0
    if COLLECTOR == "skip":
        measure_from = started
    log(f"traffic start: {TRAFFIC}, {TRAFFIC_S:.0f} s")
    t_end = time.monotonic() + TRAFFIC_S
    with open(OUT / "requests.jsonl", "w") as f:
        while time.monotonic() < t_end:
            # Distinct random ids per request, so prefix caching never hits.
            prompt = [rng.randrange(1000, 100000) for _ in range(PROMPT_TOKENS)]
            t0 = time.monotonic()
            r = post("/v1/completions", {"model": MODEL, "prompt": prompt, "max_tokens": OUTPUT_TOKENS,
                                         "min_tokens": OUTPUT_TOKENS, "ignore_eos": True,
                                         "temperature": 0})
            u = r.get("usage", {})
            ok = u.get("prompt_tokens") == PROMPT_TOKENS and u.get("completion_tokens") == OUTPUT_TOKENS
            bad += not ok
            n += 1
            f.write(json.dumps({"i": n, "s": round(time.monotonic() - t0, 4), "usage": u}) + "\n")
    finished = now()
    log(f"traffic end: {n} requests, {bad} with the wrong token counts")
    if COLLECTOR != "start":
        # Someone else's collector: wait a full window, so the one holding the last request
        # closes inside the run.
        time.sleep(COLLECTOR_WINDOW_S + 5)

    stats: dict[str, int] = {}
    collector_ok = True
    if collector:
        proc = collector.pop()
        died = proc.poll() is not None
        stop_collector(proc)
        stats = collector_stats(OUT / "collector.log")
        # A collector that died mid-run leaves a gap in the windows that the page can't see.
        collector_ok = (not died and bool(stats) and stats.get("rows_written", 0) > 0
                        and stats.get("write_errors", 0) == 0)
        log(f"collector stopped{' (it had died during the run)' if died else ''}: "
            f"{stats or 'no final stats line'}")
    # After the stop, which closes our collector's last window at the time it stops.
    finished_settled = now()

    inputs = {"run_id": run_id, "node": NODE, "started_at": measure_from, "finished_at": finished_settled,
              "traffic_started_at": started, "traffic_finished_at": finished, "model": MODEL, "hf_revision": rev,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "submitter": os.environ.get("USER"),
              "requests": n, "requests_wrong_shape": bad, "collector": COLLECTOR}
    if COLLECTOR == "start":
        inputs["collector_final"] = stats
    # A run with misshapen responses or a broken collector is not the planned workload, or
    # not all of it was seen; gap.py refuses a record marked invalid.
    invalid = []
    if bad:
        invalid.append(f"{bad} of {n} responses had the wrong token counts")
    if not collector_ok:
        invalid.append(f"the collector failed during the run: {stats or 'no final stats line'}")
    record = {
        "run_id": run_id,
        "state": "invalid" if invalid else "baseline",
        # No gitm.measurement: the rate comes from the collector's windows, via gap --rows.
        "measured_by": "collector",
        "baseline_config": baseline_config(rev, version),
        "launch_args": argv,
        "gitm.gpu": {"name": chip, "count": count},
        "driver_version": driver,
        "window_ids": [],
    }
    if invalid:
        record["invalid_reasons"] = invalid
    (OUT / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    (OUT / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    log(f"DONE: wrote record.json and inputs.json for {run_id}")
    if bad:
        return 2
    return 0 if collector_ok else 3


if __name__ == "__main__":
    sys.exit(main())

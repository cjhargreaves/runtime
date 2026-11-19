"""Fire a trace at a server that is already running and hand back one row per request.

The runner starts ``vllm serve`` once, flips levers while this runs in a background
thread, and slices the rows into windows by *when it flipped*. So the rows have to be
on the ``time.time()`` clock, and they have to include the requests that failed.

``vllm bench serve --save-detailed`` reports per-request ``start_times`` on its own
``perf_counter`` clock, which has no relation to wall time. Anchoring them to the moment
this process launched ``bench`` would be wrong by the bench start-up: importing vLLM,
building the tokenizer and the initial single-prompt test run all happen *before* the
first trace request, and that is tens of seconds, which is bigger than a window. So the
anchor is the moment ``bench`` prints ``Starting main benchmark run``, which it does shortly
before it starts its clock (two ``/metrics`` reads, tens of ms, more with ``--profile``). If that line never shows up the launch time is used and a
note says the rows are off by the start-up.

A failed request stays a row with no first token. It is not retried and it counts against
goodput. If the replay cannot start (vLLM too old, server not answering) :func:`replay`
raises before firing anything, as :func:`~gitm.traffic.runner.run_replay` does. If it dies
or times out partway the result has the exit code and a note, and usually no rows, because
``bench`` writes its file at the end.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from gitm.tracer.vllm_stats import RequestRecord
from gitm.traffic.replay import write_timed_trace
from gitm.traffic.runner import run_replay
from gitm.traffic.schema import Trace

#: Printed by ``vllm bench serve`` right before its own clock starts.
MAIN_RUN_MARKER = "Starting main benchmark run"


@dataclass
class Replay:
    """One replay: a row per trace request, in trace order, on the ``time.time()`` clock."""

    records: list[RequestRecord]
    trace_sha256: str
    raw_path: str | None
    returncode: int
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and bool(self.records)


def _streaming_launcher(
    anchor: dict[str, float], on_anchor: Callable[[float], None] | None = None,
):
    """A ``run_replay`` launcher that stamps the wall time of :data:`MAIN_RUN_MARKER`.

    ``on_anchor`` is called with that time the moment the line is read, from the thread
    that reads bench's output, so it must be quick. If it raises, the replay carries on.
    """

    def launch(argv: list[str], timeout_s: float) -> tuple[int, str, str]:
        # A child writing to a pipe buffers its output, which would delay the marker by
        # however long the buffer takes to fill.
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
        )
        out_lines: list[str] = []
        err_parts: list[str] = []

        def pump_out() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                if MAIN_RUN_MARKER in line and "t" not in anchor:
                    anchor["t"] = time.time()
                    if on_anchor is not None:
                        try:
                            on_anchor(anchor["t"])
                        except Exception:  # a bad callback must not stop the pump
                            pass
                out_lines.append(line)

        def pump_err() -> None:
            assert proc.stderr is not None
            err_parts.append(proc.stderr.read())

        threads = [threading.Thread(target=pump_out, daemon=True),
                   threading.Thread(target=pump_err, daemon=True)]
        for t in threads:
            t.start()
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            rc = 124
            err_parts.append(f"\ntimed out after {timeout_s:.0f}s")
        for t in threads:
            t.join(timeout=5)
        return rc, "".join(out_lines), "".join(err_parts)

    return launch


def records_from_detailed(
    result: dict, trace: Trace, anchor_wall_s: float,
) -> tuple[list[RequestRecord], list[str]]:
    """Turn a ``bench serve --save-detailed`` result into one row per trace request.

    ``anchor_wall_s`` is the wall time of trace time 0, when bench starts its clock. The
    timed-trace file keeps the trace's own arrival times, so request 0 goes out at
    ``anchor + arrival_s[0]`` (not 0 for a window cut out of a longer trace), and request ``i``
    at ``anchor + arrival_s[0] + (start_times[i] - start_times[0])``. It finished
    ``latencies[i]`` later (the same columns :func:`gitm.optimizer.goodput.records_from_bench`
    reads, which this should become a thin wrapper over once that lands). A request with an error, or no first token, is a
    row with ``first_token_wall_s=None`` and ``n_output_tokens=0``.

    Returns ``([], notes)`` when the result cannot be lined up with the trace (a missing
    field, or a different number of rows), rather than guessing which row is which.
    """
    notes: list[str] = []
    n = len(trace.requests)
    starts = result.get("start_times")
    ttfts = result.get("ttfts")
    latencies = result.get("latencies")
    if not (isinstance(starts, list) and isinstance(ttfts, list) and isinstance(latencies, list)):
        return [], ["result has no per-request start_times/ttfts/latencies — was --save-detailed passed?"]
    errors = result.get("errors") or [""] * n
    if not (len(starts) == len(ttfts) == len(latencies) == len(errors) == n):
        return [], [
            f"per-request lists do not match the trace: {n} requests, start_times="
            f"{len(starts)}, ttfts={len(ttfts)}, latencies={len(latencies)}, errors={len(errors)}"
        ]
    if any(b < a for a, b in zip(starts, starts[1:], strict=False)):
        return [], ["start_times are not in trace order, so rows cannot be matched to requests"]
    input_lens = result.get("input_lens")
    if isinstance(input_lens, list) and len(input_lens) == n:
        wrong = sum(1 for got, req in zip(input_lens, trace.requests, strict=True)
                    if got != req.input_tokens)
        if wrong:
            return [], [f"{wrong} of {n} input lengths differ from the trace: row order or "
                        "chunk-hash size is wrong"]

    failed = [bool(e) or not t or t <= 0 for e, t in zip(errors, ttfts, strict=True)]
    output_lens = result.get("output_lens")
    if isinstance(output_lens, list) and len(output_lens) == n:
        outs = output_lens
    elif isinstance(output_lens, list) and len(output_lens) == n - sum(failed):
        it = iter(output_lens)  # bench listed successes only
        outs = [0 if f else next(it) for f in failed]
        notes.append("output_lens listed only the successful requests; matched in order")
    else:
        # Zero output tokens would make every row look like it has no token rate to check,
        # so a slow multi-token reply could pass the SLO. Better no rows than rows that
        # skip that check.
        return [], ["output_lens missing or unmatched: rows cannot be scored reliably"]

    records: list[RequestRecord] = []
    for i in range(n):
        arrival = anchor_wall_s + trace.requests[0].arrival_s + (starts[i] - starts[0])
        if failed[i]:
            records.append(RequestRecord(arrival_wall_s=arrival))
            continue
        first = arrival + ttfts[i]
        records.append(RequestRecord(
            arrival_wall_s=arrival,
            first_token_wall_s=first,
            finished_wall_s=arrival + latencies[i],
            n_output_tokens=int(outs[i]),
        ))
    if sum(failed):
        notes.append(f"{sum(failed)} of {n} requests failed; kept as rows with no first token")
    return records, notes


def replay(
    trace: Trace,
    base_url: str,
    *,
    model: str,
    out_dir: str | Path,
    tokenizer: str | None = None,
    timeout_s: float = 3600.0,
    on_anchor: Callable[[float], None] | None = None,
) -> Replay:
    """Fire ``trace`` at the running server at its own arrival times. Blocks until done.

    No concurrency cap: the point is real arrival times. Raises before firing anything if
    vLLM is too old or the server is not answering (``run_replay``'s own guards).

    ``on_anchor(wall_s)`` is called as soon as bench starts its clock, with the wall time of
    trace time 0 (the first request goes out at ``wall_s + trace.requests[0].arrival_s``), so a
    runner can open its first window then instead of polling. It runs on a reader thread and must not block.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = write_timed_trace(trace, out / "trace.jsonl")
    anchor: dict[str, float] = {}
    launched = time.time()
    res = run_replay(
        plan, model=model, base_url=base_url, tokenizer=tokenizer, result_dir=out,
        timeout_s=timeout_s, save_detailed=True, launcher=_streaming_launcher(anchor, on_anchor),
    )
    sha = trace.meta.sha256
    notes = list(res.notes)
    if not res.ok:
        notes.append(f"bench exited {res.returncode}: {res.stderr_tail[-500:].strip()}")
        return Replay([], sha, res.result_path, res.returncode, notes)
    if res.result is None:
        notes.append("bench exited 0 but wrote no result file")
        return Replay([], sha, res.result_path, res.returncode, notes)
    if "t" in anchor:
        anchor_wall = anchor["t"]
    else:
        anchor_wall = launched
        notes.append(
            f"never saw {MAIN_RUN_MARKER!r} in bench's output; arrival times are anchored to "
            "the launch and are late by bench's start-up, so windows are NOT trustworthy"
        )
    records, more = records_from_detailed(res.result, trace, anchor_wall)
    return Replay(records, sha, res.result_path, res.returncode, notes + more)


def main(argv: list[str] | None = None) -> int:
    """``python -m gitm.traffic.live_replay TRACE.jsonl --model M --base-url U --out DIR``."""
    import argparse

    from gitm.traffic.replay import read_timed_trace

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trace", help="a timed_trace JSONL, as write_timed_trace writes")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    a = ap.parse_args(argv)
    r = replay(read_timed_trace(a.trace), a.base_url, model=a.model, out_dir=a.out,
               tokenizer=a.tokenizer, timeout_s=a.timeout_s)
    failed = sum(1 for x in r.records if x.first_token_wall_s is None)
    print(json.dumps({"rows": len(r.records), "failed": failed, "returncode": r.returncode,
                      "raw_path": r.raw_path, "notes": r.notes}, indent=2))
    return 0 if r.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

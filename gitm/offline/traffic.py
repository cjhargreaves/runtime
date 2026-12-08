"""The traffic stage: one trace in, whatever produced it.

Search measures every candidate on the requests this stage writes, and nothing
after it knows where they came from. That is the contract (Jalon, Nov 19): a
trace **recorded** from the customer's traffic when they allow it, or **built
from telemetry** when they do not, and the stage after this one cannot tell.

Both arrive as a :class:`~gitm.traffic.schema.Trace`, the canonical form every
adapter already produces, and leave as one file in the run,
``traffic/trace.jsonl`` in Mooncake's shape (``timestamp`` in ms,
``input_length``, ``output_length``, ``hash_ids``). Writing a copy even when
the source was already a Mooncake file means the run holds the exact requests
it measured on, with their hash, whatever happens to the source later.

What ENG-236 showed matters is carried through, and what it showed does not is
not required:

* the full prefix-block chain per request (``hash_ids``). One shared prefix
  sized to the hit fraction misranked levers; the real chain did not;
* input and output length *per request*, so how they pair up survives;
* arrival times, though only to the second. Re-randomising arrivals inside each
  1 s window left the ranking intact.

Sources, as ``kind:path``:

    mooncake:<jsonl>   a Mooncake trace, recorded or published
    burstgpt:<csv>     a BurstGPT trace (lengths only, no prefix identity)
    telemetry:<...>    built from collector windows — not in the repo yet (ENG-236)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gitm.offline.stages import OK, StageResult, blocked
from gitm.traffic.adapters import MOONCAKE_BLOCK_TOKENS, sha256_file
from gitm.traffic.offline import READERS, parse_spec
from gitm.traffic.schema import Trace

STAGE = "traffic"


def write_mooncake(trace: Trace, out: Path) -> int:
    """Write ``trace`` as Mooncake JSONL and return the number of rows written.

    Refuses rather than writing something that reads back differently:

    * a request with no output length, since search generates exactly that many
      tokens and there is nothing to generate to;
    * prefix blocks of a size other than Mooncake's 512 tokens, since the reader
      on the other side (:func:`~gitm.traffic.adapters.read_mooncake`, through
      ``GITM_VLLM_TRAFFIC``) expands every id to 512 tokens and would build
      prompts of the wrong length without a word.
    """
    missing = sum(1 for r in trace.requests if r.output_tokens is None)
    if missing:
        raise ValueError(f"{missing} of {len(trace)} requests have no output length; "
                         "search generates each request's own length and cannot replay them")
    block = trace.meta.prefix_block_tokens
    if trace.meta.has_prefix_identity and block != MOONCAKE_BLOCK_TOKENS:
        raise ValueError(f"prefix blocks are {block} tokens; the Mooncake reader expands "
                         f"each id to {MOONCAKE_BLOCK_TOKENS}, so the prompts would be the "
                         "wrong length")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in trace.requests:
            fh.write(json.dumps({
                "timestamp": round(r.arrival_s * 1000),
                "input_length": r.input_tokens,
                "output_length": r.output_tokens,
                "hash_ids": list(r.prefix_blocks),
            }) + "\n")
    return len(trace)


def describe(trace: Trace) -> dict[str, Any]:
    """What a reader of the run needs to judge the trace before trusting a ranking on it."""
    m = trace.meta
    n = len(trace)
    return {
        "source": m.source,
        "source_path": m.path,
        "source_sha256": m.sha256,
        "requests": n,
        "rows_read": m.rows_read,
        "drops": dict(m.drops),
        "span_s": m.span_s,
        "rate_rps": trace.rate_rps(),
        "mean_input_tokens": (sum(trace.input_tokens) / n) if n else None,
        "mean_output_tokens": (sum(trace.output_tokens) / n) if n else None,
        # ENG-236: without prefix identity the replay shares no prefix at all,
        # which is the error the telemetry-built trace made. Said, not hidden.
        "has_prefix_identity": m.has_prefix_identity,
        "prefix_block_tokens": m.prefix_block_tokens,
        "has_session_identity": m.has_session_identity,
    }


def run(spec: str, run_dir: Path) -> StageResult:
    inputs = {"traffic": spec}
    if spec.partition(":")[0] == "telemetry":
        return blocked(
            STAGE, owner="Abhiram", issue="ENG-236", inputs=inputs,
            note=("the telemetry-to-trace generator is a prototype script, not repo code; "
                  "ENG-236 also showed it misranks levers without the prefix-block chain "
                  "and the per-request input/output pairing. Pass a recorded trace "
                  "(mooncake:<path>) until it lands"))
    kind, path = parse_spec(spec)  # raises on an unknown source, naming the known ones
    trace = READERS[kind](path)
    if not len(trace):
        raise ValueError(f"{spec}: no usable request ({trace.meta.summary()})")
    out = run_dir / "traffic" / "trace.jsonl"
    rows = write_mooncake(trace, out)
    digest, _ = sha256_file(out)
    outputs = {
        "trace": str(out),
        "trace_sha256": digest,
        "rows": rows,
        # What search sets GITM_VLLM_TRAFFIC to: the copy, never the source.
        "traffic_spec": f"mooncake:{out}",
        **describe(trace),
    }
    note = None if trace.meta.has_prefix_identity else (
        "no prefix identity in this trace: every prompt is private, so prefix caching "
        "is out of play and levers that act on it cannot be ranked (ENG-236)")
    return StageResult(STAGE, OK, inputs=inputs, outputs=outputs, note=note)

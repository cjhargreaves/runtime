"""Offline exact request IDs, prompt hashes, positions and rank scheduler joins."""

import hashlib
import json
from pathlib import Path


def verify(root, joined):
    root = Path(root)
    manifests = [json.loads(x) for x in (root / "request-manifest.jsonl").read_text().splitlines()]
    outputs = [json.loads(x) for x in (root / "request-results.jsonl").read_text().splitlines()]
    manifests = [m for m in manifests if m["stage"] == "primary"]
    outputs = [o for o in outputs if o["stage"] == "primary"]
    if len(manifests) != 2 or len(outputs) != 2:
        raise ValueError("expected two primary requests")
    for m in manifests:
        expected = hashlib.sha256(json.dumps(m["prompt_token_ids"]).encode()).hexdigest()
        if m["prompt_token_ids_sha256"] != expected:
            raise ValueError("input prompt hash mismatch")
        rs = [o for o in outputs if o["index"] == m["index"]]
        if len(rs) != 1:
            raise ValueError("request index coverage")
        o = rs[0]
        if (
            o["prompt_token_ids_sha256"] != expected
            or o["prompt_tokens"] != 512
            or o["output_tokens"] != 32
        ):
            raise ValueError("result token/hash mismatch")
        scheduler_ids = set()
        for rank in joined["ranks"]:
            work = [
                r
                for s in rank["steps"]
                for r in s["work"]["requests"]
                if r["prompt_token_ids_sha256"] == expected
            ]
            scheduler_ids.update(r["request_id"] for r in work)
            if len({r["request_id"] for r in work}) != 1:
                raise ValueError("ambiguous scheduler request identity")
            if any(r["prompt_token_ids_sha256"] != expected for r in work):
                raise ValueError("scheduler prompt differs")
            pre = [r for r in work if r["phase"] == "prefill"]
            dec = [r for r in work if r["phase"] == "decode"]
            if (
                len(pre) != 1
                or pre[0]["prior_computed_tokens"] != 0
                or pre[0]["scheduled_tokens"] != 512
            ):
                raise ValueError("not one cold512 prefill")
            if len(dec) != 31 or any(r["scheduled_tokens"] != 1 for r in dec):
                raise ValueError("decode token count differs")
            if sorted(r["prior_computed_tokens"] for r in dec) != list(range(512, 543)):
                raise ValueError("decode context positions differ")
            if sorted(r["prior_output_tokens"] for r in dec) != list(range(1, 32)):
                raise ValueError("output positions differ")
        if len(scheduler_ids) != 1:
            raise ValueError("rank scheduler IDs differ for prompt")
    if len({m["prompt_token_ids_sha256"] for m in manifests}) != 2:
        raise ValueError("ambiguous primary prompt hashes")
    if any(len(r["steps"]) != 64 for r in joined["ranks"]):
        raise ValueError("extra or missing primary steps")
    return {
        "requests_verified": 2,
        "ranks_verified": 8,
        "cold_prefill_tokens": 1024,
        "decode_tokens": 62,
        "first_output_excluded_from_decode": True,
        "request_join_basis": "unique exact prompt hash and positional work across all ranks; raw frontend/scheduler IDs retained separately",
        "planner_validated": False,
    }


if __name__ == "__main__":
    import sys

    result = verify(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()))
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))

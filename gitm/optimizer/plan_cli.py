"""Offline plan from a run's collector rows: the ranking end to end (ENG-232).

One command takes a baseline run's telemetry and launch and prints the restart search's
candidates in order (ENG-237/243 run the A/Bs; ``--json`` is what they read):

    collector rows -> snapshot (ENG-248) -> signatures (ENG-226)
    config.json + launch + GPU -> model filter (ENG-225)
    knob table (ENG-231) -> plan_pass (ENG-232)

usage::

    python -m gitm.optimizer.plan_cli \\
        --metrics metrics.jsonl --windows windows.jsonl \\
        --model-config config.json --gpus 8 --gpu-sku "NVIDIA H200" \\
        --ttft-slo 1.259 --tpot-slo 0.0316 --offered-rate 16 \\
        --launch tensor_parallel_size=1 --launch data_parallel_size=8 \\
        --engine-log engine.log [--json]    # SGLang: --server-info server_info.json

**Rows.** ``--metrics`` and ``--windows`` are JSON lines, one row of the collector's
``metrics`` and ``windows`` tables each (ENG-83), for example from psql::

    \\copy (select row_to_json(w) from windows w where window_id in (...)) to 'windows.jsonl'
    \\copy (select row_to_json(m) from metrics m where window_id in (...)) to 'metrics.jsonl'

The windows must be one host and one engine; the engine picks the knob table's flags.

**Launch.** ``--launch knob=value``, by the knob table's concept names, in the engine's
spellings (``to_concept`` reads them back). A launch command is complete, so a table knob
left out is the engine's default, like ``none`` (but ``cudagraph_mode=none`` is graphs
off; ``null`` is unset). With ``--partial-launch`` a knob left out
is "can't tell" instead (its parent and no-op checks pass). TP, DP, PP, EP and
``gpu_memory_utilization`` also set the layout the filter's weight-fit check prices.

**Engine's own pick.** The order shouldn't spend an A/B on the attention backend the engine
resolved ``auto`` to. On vLLM, ``--engine-log`` reads it (vLLM 0.31: "Using FLASH_ATTN
attention backend out of potential backends: [...]"), and the same line answers MLA when
``--use-mla`` isn't given: an MLA backend means MLA, any other means not. On SGLang,
``--server-info`` reads it from ``/server_info`` saved as JSON (``curl -s
localhost:30000/server_info``), with every other arg in the table as SGLang resolved it:
chunk size, memory fraction, the running-request cap in force. A numeric knob needs its
launch value to take a step, so without them those knobs are unplanned. A ``--launch`` value
wins. SGLang's backend names serve MLA and MHA alike, and it
reports no MLA field, so MLA is SGLang 0.5.23's own architecture rule applied to
``config.json`` (``model_facts.mla_on_sglang``). ``config.json`` alone can't say "not MLA"
for most models.

**GPU memory.** Weight fit needs per-GPU memory: ``--hbm-gb``, else NVML on this host,
else the SKU's table value. The output says which.

Output names the ranking's commit, so a plan can be checked against the frozen rules.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gitm.agents.signatures import read_signatures
from gitm.agents.telemetry_snapshot import snapshot
from gitm.optimizer.knob_table import candidates, defaults, load_table
from gitm.optimizer.model_facts import mla_on_sglang
from gitm.optimizer.offline_plan import Plan, format_plan, plan_pass

__all__ = ["build_plan", "main", "mla_from_backends", "parse_launch", "resolved_backends",
           "server_info_launch"]

#: vLLM's line for the attention backend it picked.
_ATTN_LINE = re.compile(r"Using (\S+) attention backend")
#: vLLM's engine-config line carries the CUDA-graph capture size it computed (it depends
#: on max_num_seqs), which no table default can.
_CAPTURE = re.compile(r"'max_cudagraph_capture_size': (\d+)")
#: vLLM's token budget, which it picks from the usage context and GPU when unset, so the
#: table has no default and the budget's steps need this to start from.
_BUDGET = re.compile(r"Chunked prefill is enabled with max_num_batched_tokens=(\d+)")
_DTYPES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}


def _value(raw: str) -> Any:
    low = raw.strip().lower()
    if low in ("none", "null"):
        return None
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return raw


def parse_launch(pairs: Sequence[str]) -> dict[str, Any]:
    """``["tensor_parallel_size=8", "attention_backend=none"]`` -> ``{...: 8, ...: None}``.

    vLLM's CUDA-graph mode ``NONE`` is graphs off, not unset, so it stays a string.
    """
    out: dict[str, Any] = {}
    for p in pairs:
        k, sep, v = p.partition("=")
        if not sep or not k.strip():
            raise ValueError(f"--launch {p!r}: want knob=value")
        k = k.strip()
        off = k == "cudagraph_mode" and v.strip().lower() == "none"
        out[k] = "NONE" if off else _value(v)
    return out


def resolved_backends(log_text: str) -> dict[str, Any]:
    """What an engine log says the engine chose for itself: the attention backend ``auto``
    resolved to, the CUDA-graph capture size and the token budget. The last line wins."""
    out: dict[str, Any] = {}
    hits = _ATTN_LINE.findall(log_text)
    if hits:
        out["attention_backend"] = hits[-1]
    for key, line in (("max_cudagraph_capture_size", _CAPTURE),
                      ("max_num_batched_tokens", _BUDGET)):
        found = line.findall(log_text)
        if found:
            out[key] = int(found[-1])
    return out


def server_info_launch(info: Mapping[str, Any]) -> dict[str, Any]:
    """SGLang's ``/server_info`` as a launch, by the knob table's concept names.

    Each arg is a field named like its flag (``--dp-size`` -> ``dp_size``), in the value
    SGLang resolved. Where that isn't what the flag would be, it's put back: EP is a size
    there and on/off here; the running-request cap and prefill chunk are per attention-DP
    rank, and attention DP scales conservativeness by 0.3.

    The running-request cap is the one in force, which can be far under the flag: SGLang
    0.5.23 lowers it to what the KV and (on a hybrid model) state pools hold.
    """
    fields = {r["concept"]: r["sglang"].lstrip("-").replace("-", "_")
              for r in load_table() if r["sglang"]}
    out = {concept: info[key] for concept, key in fields.items() if key in info}
    if isinstance(info.get("ep_size"), int):
        out["enable_expert_parallel"] = info["ep_size"] > 1
    attn_dp = info.get("attn_dp_size") or 1
    cap = (info.get("internal_states") or [{}])[0].get("effective_max_running_requests_per_dp")
    if isinstance(cap, int) and cap > 0:
        out["max_num_seqs"] = cap * attn_dp
    if attn_dp > 1:
        if (out.get("max_num_batched_tokens") or 0) > 0:  # -1 is chunking off
            out["max_num_batched_tokens"] *= attn_dp
        if isinstance(out.get("schedule_conservativeness"), int | float):
            out["schedule_conservativeness"] = round(out["schedule_conservativeness"] / 0.3, 6)
    # The checkpoint's own MTP head reads back as EAGLE, and so does a draft model, which the
    # table doesn't have.
    if (out.get("speculative_method") == "EAGLE"
            and info.get("speculative_draft_model_path") not in (None, info.get("model_path"))):
        out["speculative_method"] = "EAGLE with a draft model"
    decode = (info.get("cuda_graph_config") or {}).get("decode") or {}
    if decode:  # SGLang fills max_bs even with graphs off
        out["max_cudagraph_capture_size"] = (
            None if decode.get("backend") == "disabled" else decode.get("max_bs"))
    return out


def mla_from_backends(log_text: str) -> bool | None:
    """MLA from the attention backends the engine logged: any MLA backend (a hybrid model
    logs one per layer kind) is True, only others is False, none logged is None."""
    hits = _ATTN_LINE.findall(log_text)
    return any("MLA" in h.upper() for h in hits) if hits else None


def _jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: not JSON ({e.msg})") from None
    return rows


def _commit() -> str | None:
    """The ranking code's git commit, with "+dirty" for uncommitted changes, or None."""
    here = Path(__file__).parent
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=here.parent,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return sha + ("+dirty" if dirty else "")


def _engine_ns(hf: dict[str, Any], launch: dict[str, Any], use_mla: bool | None) -> Any:
    """The engine shape ``build_planner_context`` reads, from the config and launch."""
    torch_dtype = str(hf.get("torch_dtype") or hf.get("dtype") or "")
    mc = SimpleNamespace(hf_config=hf, dtype=_DTYPES.get(torch_dtype, torch_dtype) or None)
    if use_mla is not None:
        mc.use_mla = use_mla
    return SimpleNamespace(
        model_config=mc,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=launch.get("tensor_parallel_size"),
            data_parallel_size=launch.get("data_parallel_size"),
            pipeline_parallel_size=launch.get("pipeline_parallel_size"),
            enable_expert_parallel=launch.get("enable_expert_parallel")),
        cache_config=SimpleNamespace(gpu_memory_utilization=launch.get("gpu_memory_utilization")))


def graph_max_batch(engine: str, launch: dict[str, Any], unset: dict[str, Any],
                    partial_launch: bool = False) -> int | None:
    """The largest batch the launch captures a CUDA graph for, or None (graphs off, eager
    forced, or a mode or capture size we can't read). vLLM's graphs follow its mode: in a
    complete launch an unset mode is its default (FULL_AND_PIECEWISE); in a partial one
    it's unknown. SGLang has no mode, only ``disable_cuda_graph``: graphs are on unless
    it's set, and in a partial launch that leaves it out they're unknown."""
    # vLLM's and SGLang's switches for running without graphs, whatever the mode says.
    if launch.get("enforce_eager") is True or launch.get("disable_cuda_graph") is True:
        return None
    if engine == "sglang":
        graphed = not partial_launch or launch.get("disable_cuda_graph") is False
    else:
        graphs = launch.get("cudagraph_mode")
        if graphs is None and not partial_launch:
            graphs = unset.get("cudagraph_mode")
        graphed = graphs not in (None, "auto") and str(graphs).upper() != "NONE"
    cap = launch.get("max_cudagraph_capture_size")
    return cap if graphed and isinstance(cap, int) and not isinstance(cap, bool) else None


def build_plan(
    metrics: list[dict[str, Any]],
    windows: list[dict[str, Any]],
    *,
    model_config: dict[str, Any],
    launch: dict[str, Any],
    gpus: int,
    ttft_slo_s: float,
    tpot_slo_s: float,
    offered_rate: float | None = None,
    gpu_sku: str | None = None,
    hbm_bytes: float | None = None,
    use_mla: bool | None = None,
    engine_log: str | None = None,
    server_info: Mapping[str, Any] | None = None,
    partial_launch: bool = False,
) -> dict[str, Any]:
    """The plan and everything it was made from, as one dict (``plan`` is a ``Plan``)."""
    from gitm.planner.context import build_planner_context, hardware_spec_for  # lazy: heavy

    snap = snapshot(metrics, windows, ttft_slo_s=ttft_slo_s, tpot_slo_s=tpot_slo_s,
                    offered_rate=offered_rate, gpu_count=gpus)
    engine = snap.engine
    launch = dict(launch) if partial_launch else {
        **{r["concept"]: None for r in load_table()}, **launch}
    if engine_log and engine != "vllm":
        raise ValueError(f"--engine-log reads vLLM's log; on {engine}, pass --server-info")
    if server_info is not None and engine != "sglang":
        raise ValueError(f"--server-info is SGLang's; on {engine}, pass --engine-log")
    resolved = (resolved_backends(engine_log) if engine_log
                else server_info_launch(server_info) if server_info is not None else {})
    mla_source = "--use-mla" if use_mla is not None else "config.json"
    if use_mla is None and engine_log:
        use_mla = mla_from_backends(engine_log)
        if use_mla is not None:
            mla_source = "engine log"
    if use_mla is None and engine == "sglang":
        use_mla = mla_on_sglang(model_config)
        if use_mla is not None:
            mla_source = "SGLang 0.5.23 architecture list"
    for k, v in resolved.items():
        if launch.get(k) in (None, "auto"):
            launch[k] = v
    # SGLang spells both Triton backends "triton"; MLA says which one it runs.
    if engine == "sglang" and launch.get("attention_backend") == "triton" and use_mla is not None:
        launch["attention_backend"] = "TRITON_MLA" if use_mla else "TRITON_ATTN"
    # The layout the weight-fit check prices. In a complete launch an unset layout knob is
    # the engine's default; in a partial one it's unknown, so the checks that read it
    # (TP >= 2 for DCP, weight fit) can't tell instead of assuming TP 1.
    unset = defaults(engine)
    layout_keys = ("tensor_parallel_size", "data_parallel_size", "pipeline_parallel_size",
                   "enable_expert_parallel", "gpu_memory_utilization")
    if partial_launch:
        layout = {k: launch.get(k) for k in layout_keys}
    else:
        layout = {k: unset.get(k) if launch.get(k) is None else launch[k] for k in layout_keys}
        if layout["enable_expert_parallel"] is None:
            layout["enable_expert_parallel"] = False

    prior = os.environ.get("GITM_GPU_SKU")
    if gpu_sku:
        os.environ["GITM_GPU_SKU"] = gpu_sku
    try:
        pc = build_planner_context(_engine_ns(model_config, layout, use_mla),
                                   workload=f"{engine}-decode", num_gpus=gpus)
    finally:
        if gpu_sku:
            if prior is None:
                os.environ.pop("GITM_GPU_SKU", None)
            else:
                os.environ["GITM_GPU_SKU"] = prior
    if hbm_bytes:
        hbm, hbm_source = hbm_bytes, "--hbm-gb"
    elif pc.gate.hbm_bytes:
        hbm, hbm_source = pc.gate.hbm_bytes, "NVML"
    elif pc.peak is not None and hardware_spec_for(pc.peak).memory_bytes:
        hbm, hbm_source = hardware_spec_for(pc.peak).memory_bytes, f"{pc.sku} table value"
    else:
        hbm, hbm_source = None, "unknown: weight fit is can't tell"
    ctx = replace(pc.gate, hbm_bytes=hbm)

    dp = layout["data_parallel_size"] if isinstance(layout["data_parallel_size"], int) else 1
    # MoE imbalance applies to a MoE model run with expert parallelism, and reads only for
    # batches inside the captured CUDA graphs (eager mode alone spreads SM active across
    # GPUs). Graphs off, or a mode or capture size we can't read: can't tell.
    ep = layout["enable_expert_parallel"]
    moe_ep = (None if ctx.is_moe is None else False if not ctx.is_moe
              else None if ep is None else bool(ep))
    graph_cap = graph_max_batch(engine, launch, unset, partial_launch)
    report = read_signatures(snap.fields, ttft_slo_s=ttft_slo_s, data_parallel_size=dp,
                             moe_ep=moe_ep, cuda_graph_max_batch=graph_cap)
    plan = plan_pass(candidates(engine), ctx, report, launch)
    return {"engine": engine, "commit": _commit(), "snapshot": snap, "report": report,
            "plan": plan, "resolved": resolved, "sku": pc.sku, "hbm_bytes": hbm,
            "hbm_source": hbm_source, "is_mla": ctx.is_mla, "mla_source": mla_source}


def _as_json(out: dict[str, Any]) -> dict[str, Any]:
    plan: Plan = out["plan"]
    report = out["report"]

    def cand(c: Any) -> dict[str, Any]:
        return {"name": c.name, "stage": c.stage, "concept": c.concept, "value": c.value,
                "flag": c.flag, "engine_value": c.engine_value, "with": c.with_args or {},
                "joint": c.joint}

    return {
        "engine": out["engine"], "commit": out["commit"], "sku": out["sku"],
        "hbm_bytes": out["hbm_bytes"], "hbm_source": out["hbm_source"],
        "resolved": out["resolved"], "is_mla": out["is_mla"], "mla_source": out["mla_source"],
        "snapshot": {"fields": out["snapshot"].fields, "missing": out["snapshot"].missing},
        "signatures": [{"name": s.name, "kind": s.kind, "status": s.status,
                        "strength": s.strength, "missing": s.missing}
                       for s in report.signatures],
        "side_share": report.side_share, "gate": report.gate,
        "falling_behind": report.falling_behind,
        "abs": [{**cand(ab.candidate), "score": ab.score, "reasons": ab.reasons,
                 "explore": ab.explore, "tier": ab.tier} for ab in plan.abs],
        "launches": plan.launches,
        "rejected": [{**cand(c), "why": w} for c, w in plan.rejected],
        "unplanned": [{**cand(c), "why": w} for c, w in plan.unplanned],
    }


def _as_text(out: dict[str, Any]) -> str:
    report, snap = out["report"], out["snapshot"]
    fired = ", ".join(f"{s.name} {s.strength:.2f}" + (" (flag)" if s.kind == "flag" else "")
                      for s in report.fired) or "none fired"
    cant = ", ".join(f"{s.name} (missing {', '.join(s.missing)})" for s in report.signatures
                     if s.status == "cant_tell")
    lines = [f"ranking commit: {out['commit'] or 'unknown'}",
             f"GPU: {out['sku']}, memory {out['hbm_bytes'] / 1e9:.0f} GB ({out['hbm_source']})"
             if out["hbm_bytes"] else f"GPU: {out['sku']}, memory {out['hbm_source']}",
             "resolved auto: " + (", ".join(f"{k}={v}" for k, v in out["resolved"].items()
                                       if v is not None)
                                  or "none read"),
             "MLA: " + ("can't tell" if out["is_mla"] is None else str(out["is_mla"]))
             + f" (from {out['mla_source']})",
             f"signatures: {fired}" + (f"; can't tell: {cant}" if cant else ""),
             "gate: " + ("n/a" if report.gate is None else f"{report.gate:.2f}")
             + ("" if report.side_share is None
                else f"; misses TTFT {report.side_share['ttft']:.0%} / "
                     f"TPOT {report.side_share['tpot']:.0%}")]
    if snap.missing:
        lines.append("snapshot missing: " + "; ".join(f"{k}: {v}"
                                                      for k, v in snap.missing.items()))
    lines.append(format_plan(out["plan"]))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gitm.optimizer.plan_cli",
                                 description="Offline plan from a run's collector rows.")
    ap.add_argument("--metrics", required=True, help="metrics rows, JSON lines")
    ap.add_argument("--windows", required=True, help="windows rows, JSON lines")
    ap.add_argument("--model-config", required=True, help="the checkpoint's config.json")
    ap.add_argument("--gpus", type=int, required=True, help="GPUs the run has")
    ap.add_argument("--gpu-sku", help="e.g. 'NVIDIA H200' (else GITM_GPU_SKU, else NVML)")
    ap.add_argument("--hbm-gb", type=float, help="per-GPU memory, GB (else NVML, else SKU)")
    ap.add_argument("--ttft-slo", type=float, required=True, help="TTFT target, s")
    ap.add_argument("--tpot-slo", type=float, required=True, help="TPOT target, s")
    ap.add_argument("--offered-rate", type=float, help="offered load, req/s")
    ap.add_argument("--launch", action="append", default=[], metavar="KNOB=VALUE")
    ap.add_argument("--use-mla", choices=("true", "false"),
                    help="the engine's own MLA answer, where known")
    ap.add_argument("--engine-log", help="vLLM's log, to read what auto resolved to")
    ap.add_argument("--server-info", help="SGLang's /server_info JSON, to read the same")
    ap.add_argument("--partial-launch", action="store_true",
                    help="a knob left out of --launch is can't tell, not the default")
    ap.add_argument("--json", action="store_true", help="print the plan as JSON")
    a = ap.parse_args(argv)
    try:
        out = build_plan(
            _jsonl(a.metrics), _jsonl(a.windows),
            model_config=json.loads(Path(a.model_config).read_text()),
            launch=parse_launch(a.launch), gpus=a.gpus, ttft_slo_s=a.ttft_slo,
            tpot_slo_s=a.tpot_slo, offered_rate=a.offered_rate, gpu_sku=a.gpu_sku,
            hbm_bytes=a.hbm_gb * 1e9 if a.hbm_gb else None,
            use_mla=None if a.use_mla is None else a.use_mla == "true",
            engine_log=Path(a.engine_log).read_text(errors="replace") if a.engine_log else None,
            server_info=json.loads(Path(a.server_info).read_text()) if a.server_info else None,
            partial_launch=a.partial_launch)
    except (OSError, ValueError) as e:
        print(f"plan_cli: {e}", file=sys.stderr)
        return 2
    print(json.dumps(_as_json(out), indent=1, default=str) if a.json else _as_text(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

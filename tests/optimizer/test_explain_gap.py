"""Trace window → deviation row, with the lever class that explains it (ENG-103)."""

from __future__ import annotations

import dataclasses
import json
import sys
import types

import pytest

from gitm.kernels.spec import Applicability, InterventionSpec, SafetyGate
from gitm.optimizer.explain_gap import (
    BASIS_AIMED,
    BASIS_INAPPLICABLE,
    BASIS_NONE,
    BASIS_RECOVERS,
    BELOW_FLOOR,
    CORRELATION_KINDS,
    OVER_BAND,
    SCHEMA,
    UNJUDGEABLE,
    WITHIN_BAND,
    BadWindow,
    _graph_for,
    explain,
    layer_ranges,
    load_window,
    main,
    render,
    step_count,
)
from gitm.optimizer.monitor import KernelResidual, recoverable_by_op, residuals
from gitm.planner.graph import Graph, PredictedNode
from gitm.planner.roofline import BatchConfig, HardwareSpec, ModelSpec, RooflinePrediction
from gitm.tracer._cupti_decode import MARKER_END, MARKER_START
from gitm.tracer.capture import write_trace_jsonl
from gitm.tracer.schema import KernelEvent, Trace

US = 1_000  # ns
REQUIRED = ["--model", "t", "--gpu", "h200", "--batch", "64", "--kv-len", "4096", "--tp", "1"]


def _node(op, t_pred_s, layer=None, bound="memory", dtype="bf16"):
    return PredictedNode(op=op, layer=layer, prediction=RooflinePrediction(
        op=op, flops=0.0, bytes=0.0, t_compute_s=0.0, t_memory_s=0.0,
        t_pred_s=t_pred_s, bound=bound, dtype=dtype))


def _graph(*nodes):
    return Graph(model=ModelSpec(), hw=HardwareSpec(), batch=BatchConfig(), nodes=list(nodes))


def _spec(name, kernels=(), *, cls=1, recovers=False, whole_step=False, restart="restart",
          dtype=None, hardware=None):
    return InterventionSpec(
        name=name, summary="s", knob=name, value=1,
        expected_delta_mean=0.08, expected_delta_lo=0.02, expected_delta_hi=0.14,
        source="t", applies_to_kernels=list(kernels), whole_step=whole_step,
        recovers_kernel_time=recovers, lever_class=cls, restart_cost=restart,
        applicability=Applicability(workloads=["vllm-decode"], requires_dtype=dtype,
                                    requires_hardware=hardware),
        safety=SafetyGate(tier="low_risk"))


def _raw(name, start, dur, corr=0, dev=0):
    """One kernel line exactly as ``cupti_inject.c`` writes it."""
    return {"kind": "kernel", "name": name, "start_ns": start, "end_ns": start + dur,
            "device_id": dev, "context_id": 1, "stream_id": 7, "correlation_id": corr,
            "grid": [1, 1, 1], "block": [256, 1, 1], "static_shared_mem": 0,
            "dynamic_shared_mem": 0, "registers_per_thread": 32, "graph_id": 0,
            "graph_node_id": 0}


def _write(path, kernels, extra=()):
    """A raw collector shard. kernels: (name, dur_ns, repeat)."""
    with open(path, "w", encoding="utf-8") as fh:
        t = 1_000
        for name, dur, n in kernels:
            for _ in range(n):
                fh.write(json.dumps(_raw(name, t, dur, corr=t)) + "\n")
                t += dur + 100
        for rec in extra:
            fh.write(json.dumps(rec) + "\n")
    return path


def _report(path, graph, library, **kw):
    trace, quality = load_window(path)
    return explain(trace, graph, library, quality=quality, **kw)


# --------------------------------------------------------------------------- #
# the row and its class                                                        #
# --------------------------------------------------------------------------- #
def test_the_op_past_its_band_is_named_with_the_class_that_recovers_it(tmp_path):
    p = _write(tmp_path / "w.101", [("fused_moe_kernel", 30 * US, 10),
                                    ("flash_fwd_splitkv_kernel", 11 * US, 10)])
    g = _graph(_node("moe_routed", 10e-6), _node("attn_score_value", 10e-6))
    lib = [_spec("deep_gemm", ["moe_routed"], cls=1, recovers=True),
           _spec("eplb", ["moe_routed"], cls=3),
           _spec("flashinfer", ["attn_score_value"], cls=1, recovers=True)]

    rep = _report(p, g, lib)

    assert rep.row is not None and rep.row.op == "moe_routed"
    assert rep.row.ratio_to_floor == pytest.approx(3.0)
    assert rep.row.recoverable_ms == pytest.approx(0.2)  # 10 x 20 us
    assert rep.row.lever_class == 1 and rep.row.lever_class_basis == BASIS_RECOVERS
    assert [lv.name for lv in rep.row.levers] == ["deep_gemm", "eplb"]
    # attention is 1.1x: recoverable time, but inside the band, so not the gap
    attn = next(r for r in rep.ops if r.op == "attn_score_value")
    assert attn.verdict == WITHIN_BAND and attn.recoverable_ms > 0


def test_a_lever_that_does_not_apply_here_is_listed_and_never_counted(tmp_path):
    """DeepGEMM names moe_routed and needs fp8 experts. On an NVFP4 checkpoint it
    explains nothing, and crediting it would hand ENG-102 a class nobody can try."""
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", 30 * US, 5)])
    g = _graph(_node("moe_routed", 10e-6, dtype="nvfp4"))
    lib = [_spec("deep_gemm", ["moe_routed"], cls=1, recovers=True, dtype=["fp8"]),
           _spec("eplb", ["moe_routed"], cls=3)]

    row = _report(p, g, lib).row

    deep = next(lv for lv in row.levers if lv.name == "deep_gemm")
    assert not deep.applicable and "fp8" in deep.why_not
    assert row.dtypes == ("nvfp4",)
    assert row.lever_class == 3 and row.lever_class_basis == BASIS_AIMED
    assert "NOT APPLICABLE" in render(_report(p, g, lib))

    only = _report(p, g, lib[:1])
    assert only.row.lever_class is None and only.row.lever_class_basis == BASIS_INAPPLICABLE
    assert only.uncovered_ops == ["moe_routed"]


@pytest.mark.parametrize("model", ["kimi-k2.6", "moonshotai/Kimi-K2.6"])
def test_on_the_real_library_deepgemm_does_not_explain_k26_experts(tmp_path, model):
    """Both K2.6 entries store the routed experts in 4 bits (NVFP4, int4); the
    library's DeepGEMM lever requires fp8. The gate is the loop's own."""
    from gitm.kernels.library import load_library

    graph, basis = _graph_for(model, gpu="h200", batch=64, kv_len=4096, tp=8)
    floor = next(n.prediction.t_pred_s for n in graph.nodes if n.op == "moe_routed")
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", int(floor * 3e9), 40)])

    rep = _report(p, graph, load_library(workload="vllm-decode"), basis=basis)

    assert rep.row.op == "moe_routed" and rep.row.dtypes[0] in ("nvfp4", "int4")
    deep = next(lv for lv in rep.row.levers if lv.name == "moe_backend_deep_gemm")
    assert not deep.applicable and "fp8" in deep.why_not
    assert rep.row.lever_class_basis != BASIS_RECOVERS
    assert basis["model_resolved"] in ("nvidia/Kimi-K2.6-NVFP4", "moonshotai/Kimi-K2.6")


def test_a_lever_that_recovers_kernel_time_outranks_a_lower_class_that_only_names_the_op(tmp_path):
    """Naming an op is not explaining its time. A class-1 lever that acts through
    cache capacity is a weaker account of a kernel-time gap than a class-2 lever
    that makes the kernel faster, and reporting class 1 would aim the loop wrong."""
    p = _write(tmp_path / "w.1", [("flash_fwd_splitkv_kernel", 30 * US, 5)])
    g = _graph(_node("attn_score_value", 10e-6))
    lib = [_spec("block_size", ["attn_score_value"], cls=1, recovers=False),
           _spec("fp8_attn", ["attn_score_value"], cls=2, recovers=True)]

    row = _report(p, g, lib).row

    assert row.lever_class == 2 and row.lever_class_basis == BASIS_RECOVERS


def test_only_naming_levers_still_give_a_class_marked_as_the_weaker_basis(tmp_path):
    p = _write(tmp_path / "w.1", [("flash_fwd_splitkv_kernel", 30 * US, 5)])
    g = _graph(_node("attn_score_value", 10e-6))

    row = _report(p, g, [_spec("kv_fp8", ["attn_score_value"], cls=2)]).row

    assert row.lever_class == 2 and row.lever_class_basis == BASIS_AIMED
    assert "capacity or layout" in row.note


def test_an_op_no_lever_names_is_reported_as_the_gap_not_skipped(tmp_path):
    """The case ENG-102 exists for: time above the floor that nothing in the
    library is aimed at. Whole-step levers are counted, not offered as the answer."""
    p = _write(tmp_path / "w.1", [("rms_norm_kernel", 30 * US, 5)])
    g = _graph(_node("rms_norm", 10e-6))
    lib = [_spec("batch_tokens", whole_step=True), _spec("other", ["moe_routed"], recovers=True),
           _spec("a100_only", whole_step=True, hardware=["A100"])]

    rep = _report(p, g, lib, basis={"hardware": "h200", "tp": 1})

    assert rep.row.op == "rms_norm" and rep.row.lever_class is None
    assert rep.row.lever_class_basis == BASIS_NONE and rep.row.whole_step_levers == 1
    assert rep.uncovered_ops == ["rms_norm"]
    assert "ENG-102" in rep.row.note


# --------------------------------------------------------------------------- #
# verdicts                                                                     #
# --------------------------------------------------------------------------- #
def test_a_window_inside_the_band_has_no_row_and_exits_1(tmp_path, monkeypatch):
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", 11 * US, 5)])
    g = _graph(_node("moe_routed", 10e-6))

    assert _report(p, g, []).row is None

    import gitm.optimizer.explain_gap as eg
    monkeypatch.setattr(eg, "_graph_for", lambda *a, **k: (g, {"model": "t"}))
    assert main([str(p), *REQUIRED, "--json"]) == 1


def test_an_op_under_its_floor_is_a_defect_not_headroom_and_never_the_row(tmp_path):
    """Three kernels per node, each judged against the whole node, read 0.33x.
    deviation_table calls that below_floor; reading it as within band hides it."""
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", 3 * US, 30)])

    rep = _report(p, _graph(_node("moe_routed", 10e-6)), [])

    assert rep.row is None
    assert rep.ops[0].verdict == BELOW_FLOOR and "Not headroom" in rep.ops[0].note
    assert any("under their floor" in w for w in rep.warnings)


def test_heterogeneous_op_without_layers_is_unjudgeable_not_at_its_floor(tmp_path):
    """Layer unknown, layers predicted differently: an interval residual. It may
    be over; reading it as at its floor would discard a real gap."""
    p = _write(tmp_path / "w.1", [("rms_norm_kernel", 15 * US, 4)])
    g = _graph(_node("rms_norm", 10e-6, layer=0), _node("rms_norm", 20e-6, layer=1))

    rep = _report(p, g, [])

    assert rep.row is None
    assert rep.ops[0].verdict == UNJUDGEABLE and rep.ops[0].floor_ms is None
    assert rep.ops[0].unjudged_kernels == 4 and not rep.ops[0].judgeable


def test_per_op_recoverable_time_is_the_loops_own_number(tmp_path):
    """The ranking gates on monitor.recoverable_by_op. This row must not be a
    second answer to the same question on the same window: same seconds, and the
    same refusal to call an op at its floor while some launches went unjudged."""
    events = []
    t = 1_000

    def k(name, dur, op=None, layer=None):
        nonlocal t
        events.append(KernelEvent(name=name, start_ns=t, end_ns=t + dur, stream_id=7,
                                  device_id=0, pid=5, range_op=op, range_layer=layer))
        t += dur + 100

    for _ in range(4):
        k("fused_moe_kernel", 30 * US)                      # uniform op, 3x
        k("flash_fwd_splitkv_kernel", 9 * US)               # under, inside the band
        k("x", 10 * US, op="rms_norm", layer=0)             # labelled, at its floor
        k("rms_norm_kernel", 15 * US)                       # same op, layer unknown
        k("x", 50 * US, op="mlp_down", layer=1)             # labelled, over
        k("y", 12 * US, op="mlp_down")                      # same op, layer unknown
    p = tmp_path / "trace.jsonl"
    write_trace_jsonl(p, Trace(workload_id="w", fingerprint="f", run_id="r", device_count=1,
                               vendor="nvidia", captured_at_ns=1, duration_ns=t, events=events))
    g = _graph(_node("moe_routed", 10e-6), _node("attn_score_value", 10e-6),
               _node("rms_norm", 10e-6, layer=0), _node("rms_norm", 20e-6, layer=1),
               _node("mlp_down", 10e-6, layer=0), _node("mlp_down", 20e-6, layer=1))

    trace, quality = load_window(p)
    rep = explain(trace, g, [], quality=quality, top=0)
    theirs = recoverable_by_op(residuals(trace, g))

    assert set(theirs) == {r.op for r in rep.ops}
    for r in rep.ops:
        if theirs[r.op] is None:
            assert r.verdict == UNJUDGEABLE, r.op
        else:
            assert r.judgeable and r.recoverable_ms == pytest.approx(theirs[r.op] * 1e3), r.op
    assert theirs["rms_norm"] is None and theirs["mlp_down"] == pytest.approx(4 * 30e-6)
    assert next(r for r in rep.ops if r.op == "mlp_down").unjudged_kernels == 4


def test_a_hot_block_of_layers_is_named_by_layer_not_diluted_into_the_op(tmp_path):
    """Two of four layers at 3x read as 2x over the op; the row says where, and how far there."""
    events, t = [], 1_000
    for ly in range(4):
        for _ in range(3):
            dur = 30 * US if ly in (1, 2) else 10 * US
            events.append(KernelEvent(name="sm90_gemm", start_ns=t, end_ns=t + dur, stream_id=7,
                                      device_id=0, range_op="moe_routed", range_layer=ly,
                                      identity="containment"))
            t += dur + 100
    p = tmp_path / "trace.jsonl"
    write_trace_jsonl(p, Trace(workload_id="w", fingerprint="f", run_id="r", device_count=1,
                               vendor="nvidia", captured_at_ns=1, duration_ns=t, events=events))
    g = _graph(*(_node("moe_routed", 10e-6, layer=ly) for ly in range(4)))

    rep = _report(p, g, [_spec("deep_gemm", ["moe_routed"], recovers=True)])

    assert rep.row.region == "moe_routed@L1-2"
    assert rep.row.layers_over == (1, 2)
    assert rep.row.ratio_to_floor == pytest.approx(3.0)
    op = next(r for r in rep.ops if r.op == "moe_routed")
    assert op.ratio_to_floor == pytest.approx(2.0)
    assert {r.region for r in rep.rows if r.verdict == OVER_BAND} == {
        "moe_routed@L1", "moe_routed@L2"}
    assert rep.trace.identity == {"containment": 12} and rep.trace.layer_labelled_share == 1.0


# --------------------------------------------------------------------------- #
# the window                                                                   #
# --------------------------------------------------------------------------- #
def test_raw_shards_get_their_layer_from_the_tracers_decoder(tmp_path):
    """A collector kernel line carries no op or layer. They come from the marker
    and runtime lines beside it; a reader that keeps only kernel lines reports
    "no layer" on a window that had one."""
    extra, kernels, t = [], [], 1_000_000
    for i, layer in enumerate((3, 3, 4, 4)):
        host = 500 + i * 100
        dur = (30 if layer == 3 else 10) * US
        kernels.append(_raw("sm90_xmma_gemm_bf16", t, dur, corr=i + 1))
        extra += [
            {"kind": "runtime", "start_ns": host + 10, "end_ns": host + 20,
             "correlation_id": i + 1, "thread_id": 9},
            {"kind": "marker", "name": f"L{layer}/moe_routed", "timestamp_ns": host,
             "marker_id": i + 1, "marker_flags": MARKER_START, "thread_id": 9},
            {"kind": "marker", "name": None, "timestamp_ns": host + 50,
             "marker_id": i + 1, "marker_flags": MARKER_END, "thread_id": 9},
        ]
        t += dur + 100
    p = tmp_path / "gitm.4242"
    p.write_text("".join(json.dumps(r) + "\n" for r in [*extra, *kernels]))
    g = _graph(_node("moe_routed", 10e-6, layer=3), _node("moe_routed", 10e-6, layer=4))

    rep = _report(p, g, [])

    assert rep.trace.format == "raw_shards" and rep.trace.scope == "pid=4242,device=0"
    assert rep.trace.identity == {"containment": 4}
    assert rep.trace.layer_labelled_share == 1.0
    assert rep.row.region == "moe_routed@L3" and rep.row.ratio_to_floor == pytest.approx(3.0)
    assert not any("rows name ops, not layers" in w for w in rep.warnings)


def test_a_raw_window_with_no_identity_records_says_so(tmp_path):
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", 30 * US, 5)])

    rep = _report(p, _graph(_node("moe_routed", 10e-6)), [])

    assert rep.trace.identity == {"none": 5} and rep.trace.op_labelled_share == 0.0
    assert any("named by kernel name only" in w for w in rep.warnings)
    assert "no layer" in rep.row.note


def test_shards_are_read_with_the_tracers_own_rules():
    """Which records correlate, and which pid a shard belongs to, come from
    gitm.tracer.injection, not from a copy that can drift from it."""
    from gitm.optimizer import explain_gap
    from gitm.tracer import injection

    assert CORRELATION_KINDS is injection.CORRELATION_KINDS
    assert explain_gap._shard_pid is injection._shard_pid


def test_zero_timestamps_past_the_threshold_reject_the_window(tmp_path):
    """Job 335: from window 42 every kernel came back start = end = 0."""
    zeros = [_raw("fused_moe_kernel", 0, 0) for _ in range(10)]
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", 30 * US, 90)], extra=zeros)

    with pytest.raises(BadWindow, match="start = end = 0"):
        load_window(p)

    trace, q = load_window(p, max_bad_share=0.2)
    assert q.zero_timestamps == 10 and len(trace.kernels()) == 90


def test_a_broken_worker_is_judged_on_its_own_records(tmp_path):
    """Half of pid 111's records are zero-stamped. Window-wide that is 0.5%,
    under the threshold, because pid 222 is healthy; explaining 111 from what
    survived would rank whichever of its kernels happened to keep a stamp."""
    d = tmp_path / "trace"
    d.mkdir()
    zeros = [_raw("fused_moe_kernel", 0, 0) for _ in range(50)]
    _write(d / "gitm.111", [("fused_moe_kernel", 30 * US, 50)], extra=zeros)
    _write(d / "gitm.222", [("fused_moe_kernel", 30 * US, 10_000)])

    with pytest.raises(BadWindow, match=r"pid=111,device=0: 50 of 100 .*start = end = 0"):
        load_window(d, pid=111)

    trace, q = load_window(d)
    assert q.scope == "pid=222,device=0" and len(trace.kernels()) == 10_000
    assert q.kernel_records == 10_000 and q.bad_timestamps == 0 and q.zero_timestamps == 0


def test_a_broken_worker_does_not_sink_a_healthy_one(tmp_path):
    """The other direction: window-wide, pid 111's zeros are 8%, over the
    threshold, yet pid 222 has none and is the worker explained."""
    d = tmp_path / "trace"
    d.mkdir()
    zeros = [_raw("fused_moe_kernel", 0, 0) for _ in range(50)]
    _write(d / "gitm.111", [("fused_moe_kernel", 30 * US, 50)], extra=zeros)
    _write(d / "gitm.222", [("fused_moe_kernel", 30 * US, 500)])

    trace, q = load_window(d)

    assert q.scope == "pid=222,device=0" and len(trace.kernels()) == 500
    assert q.bad_timestamps == 0


def test_torn_records_and_collector_losses_are_reported(tmp_path):
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", 30 * US, 200)], extra=[
        {**_raw("fused_moe_kernel", 5, 0), "end_ns": 4},
        {"kind": "meta", "dropped_records": 7, "timestamp_ns": 10},
        {"kind": "meta", "dropped_records": 5, "timestamp_ns": 11}])
    with open(p, "a", encoding="utf-8") as fh:
        fh.write('{"kind": "kernel", "name": "fused_mo')  # worker died mid-write

    rep = _report(p, _graph(_node("moe_routed", 10e-6)), [])

    assert rep.trace.bad_timestamps == 1 and rep.trace.malformed_lines == 1
    assert rep.trace.collector_dropped_records == 12
    assert any("unusable timestamps" in w for w in rep.warnings)
    assert any("losing 12 record" in w for w in rep.warnings)


def test_a_shard_directory_explains_one_worker_and_says_which(tmp_path):
    d = tmp_path / "trace"
    d.mkdir()
    _write(d / "gitm.111", [("fused_moe_kernel", 30 * US, 5)])
    _write(d / "gitm.222", [("fused_moe_kernel", 30 * US, 9)])
    (d / "gitm.arm").write_text("")
    (d / "ranking.json").write_text("{}")

    trace, q = load_window(d)
    assert q.scope == "pid=222,device=0" and len(trace.kernels()) == 9
    assert set(q.scopes) == {"pid=111,device=0", "pid=222,device=0"}
    assert all(k.pid == 222 for k in trace.kernels())

    trace, q = load_window(d, pid=111)
    assert q.scope == "pid=111,device=0" and len(trace.kernels()) == 5

    with pytest.raises(BadWindow, match="selected worker"):
        load_window(d, pid=333)


def test_the_canonical_capture_file_reads_as_capture_wrote_it(tmp_path):
    events = [KernelEvent(name="fused_moe_kernel", start_ns=10 + i * 50_000,
                          end_ns=30_010 + i * 50_000, stream_id=7, device_id=0, pid=77,
                          range_op="moe_routed", range_layer=2, identity="graph_node")
              for i in range(3)]
    p = tmp_path / "trace.jsonl"
    write_trace_jsonl(p, Trace(workload_id="w", fingerprint="f", run_id="r", device_count=1,
                               vendor="nvidia", captured_at_ns=1, duration_ns=1, events=events,
                               dropped_records=4))

    trace, q = load_window(p)

    assert q.format == "canonical" and trace.run_id == "r" and q.scope == "pid=77,device=0"
    assert [k.range_layer for k in trace.kernels()] == [2, 2, 2]
    assert q.identity == {"graph_node": 3} and q.collector_dropped_records == 4


def test_a_capture_folder_reads_trace_jsonl_not_the_shards_it_was_merged_from(tmp_path):
    """`gitm capture` leaves trace.jsonl beside its trace.jsonl.<pid> shards.
    Reading both counted every kernel twice (10 in, 20 out)."""
    d = tmp_path / "capture"
    d.mkdir()
    events = [KernelEvent(name="fused_moe_kernel", start_ns=1_000 + i * 30_100,
                          end_ns=31_000 + i * 30_100, stream_id=7, device_id=0, pid=4242,
                          range_op="moe_routed", range_layer=2, identity="graph_node")
              for i in range(10)]
    write_trace_jsonl(d / "trace.jsonl", Trace(
        workload_id="w", fingerprint="f", run_id="r", device_count=1, vendor="nvidia",
        captured_at_ns=1, duration_ns=1, events=events))
    _write(d / "trace.jsonl.4242", [("fused_moe_kernel", 30 * US, 10)])
    (d / "trace.jsonl.arm").write_text("")

    trace, q = load_window(d)

    assert len(trace.kernels()) == 10 and q.kernel_records == 10
    assert q.files == (str(d / "trace.jsonl"),) and q.format == "canonical"

    # Without the merged file, the shards are the window.
    (d / "trace.jsonl").unlink()
    trace, q = load_window(d)
    assert len(trace.kernels()) == 10 and q.format == "raw_shards"


def test_a_name_the_graph_spells_differently_is_priced_but_not_ranked(tmp_path):
    """K2.6's graph emits tp_all_reduce_attn and tp_all_reduce_mlp; the kernel
    classifier emits tp_all_reduce. On a real window that was 15.5% of device
    time judged against nothing. Name the siblings and price them, but keep it
    out of the ranking: their floor is per step, the rows are per launch."""
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", 30 * US, 5),
                                  ("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", 40 * US, 10)])
    g = _graph(_node("moe_routed", 10e-6), _node("tp_all_reduce_attn", 4e-6),
               _node("tp_all_reduce_mlp", 6e-6))

    rep = _report(p, g, [])

    (u,) = rep.unpriced_ops
    assert u.op == "tp_all_reduce" and u.kind == "name_mismatch"
    assert u.siblings == ("tp_all_reduce_attn", "tp_all_reduce_mlp")
    assert u.seconds == pytest.approx(400e-6)
    # 5 launches of a 1-node op = 5 steps; 5 x (4 + 6) us of floor
    assert rep.steps_in_window == 5
    assert u.sibling_floor_ms == pytest.approx(0.05)
    assert all(r.op != "tp_all_reduce" for r in rep.ops)
    assert any("renamed" in line or "under another name" in w
               for line in [render(rep)] for w in rep.warnings)


def test_an_nvtx_module_range_is_not_treated_as_an_op(tmp_path):
    """--enable-layerwise-nvtx-tracing pushes container ranges like
    `language_model`. With no op rule matching the kernel name, that label
    reached the op field and read as 11.8% of a real window's device time."""
    t = 1_000
    events = []
    for _ in range(5):
        events.append(KernelEvent(name="fused_moe_kernel", start_ns=t, end_ns=t + 30 * US,
                                  stream_id=7, device_id=0, pid=5))
        t += 30 * US + 100
        events.append(KernelEvent(name="void some_fused_thing<float>", start_ns=t,
                                  end_ns=t + 20 * US, stream_id=7, device_id=0, pid=5,
                                  range_op="language_model"))
        t += 20 * US + 100
    path = tmp_path / "trace.jsonl"
    write_trace_jsonl(path, Trace(workload_id="w", fingerprint="f", run_id="r", device_count=1,
                                  vendor="nvidia", captured_at_ns=1_000, duration_ns=t,
                                  events=events))
    trace, quality = load_window(path)

    rep = explain(trace, _graph(_node("moe_routed", 10e-6)), [], quality=quality)

    (u,) = rep.unpriced_ops
    assert u.op == "language_model" and u.kind == "range_label" and u.siblings == ()
    assert u.sibling_floor_ms is None
    assert any("not an op" in w for w in rep.warnings)


def test_the_report_is_strict_json_and_renders(tmp_path):
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", 30 * US, 5)])
    rep = _report(p, _graph(_node("moe_routed", 10e-6)),
                  [_spec("deep_gemm", ["moe_routed"], recovers=True)],
                  basis={"model": "t", "model_resolved": "org/T", "hardware": "h200"})

    d = json.loads(rep.to_json())

    assert d["schema"] == SCHEMA and d["row"]["lever_class"] == 1
    assert d["row"]["levers"][0]["applicable"] is True
    assert d["trace"]["sha256"] and d["trace"]["bad_share"] == 0.0
    text = render(rep)
    assert "ROW      moe_routed" in text and "class 1" in text and "t = org/T" in text


# --------------------------------------------------------------------------- #
# the floor is stated                                                          #
# --------------------------------------------------------------------------- #
def test_an_unknown_gpu_is_refused_not_priced_as_an_a100(tmp_path, capsys):
    """The planner's fallback is an A100: 2.4x off an H200 on every memory-bound node."""
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", 30 * US, 5)])
    args = [str(p), "--model", "kimi-k2.6", "--batch", "64", "--kv-len", "4096", "--tp", "8"]

    assert main([*args, "--gpu", "h2oo"]) == 2
    assert "not a SKU" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(args)                       # --gpu has no default
    with pytest.raises(SystemExit):
        main([str(p), "--model", "kimi-k2.6", "--gpu", "h200", "--tp", "8"])  # nor --batch


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    import gitm.optimizer.explain_gap as eg

    g = _graph(_node("moe_routed", 10e-6))
    monkeypatch.setattr(eg, "_graph_for", lambda *a, **k: (g, {"model": "t"}))
    good = _write(tmp_path / "w.1", [("fused_moe_kernel", 30 * US, 5)])
    out = tmp_path / "row.json"

    assert main([str(good), *REQUIRED, "--out", str(out)]) == 0
    assert json.loads(out.read_text())["row"]["op"] == "moe_routed"
    assert main([str(tmp_path / "missing.jsonl"), *REQUIRED]) == 3

    bad = tmp_path / "bad.1"
    bad.write_text(json.dumps(_raw("k", 0, 0)) + "\n")
    assert main([str(bad), *REQUIRED]) == 3
    assert "window rejected" in capsys.readouterr().err


def test_layer_ranges():
    assert layer_ranges([12, 10, 11, 20, 22, 21]) == "L10-12, L20-22"
    assert layer_ranges([5]) == "L5"


# --------------------------------------------------------------------------- #
# shared-memory segments                                                       #
# --------------------------------------------------------------------------- #
def test_a_shared_memory_segment_is_rendered_by_the_tracers_decoder(tmp_path, monkeypatch):
    """--trace-shm on writes binary segments; the job-335 evidence is ten of them."""
    seg = tmp_path / "trace.jsonl.4242"
    seg.write_bytes(b"GITMSHM1" + b"\0" * 64)
    lines = "".join(json.dumps(_raw("fused_moe_kernel", 10 + i * 40_000, 30_000)) + "\n"
                    for i in range(4))
    fake = types.SimpleNamespace(render=lambda path: lines)
    import gitm.tracer as tracer_pkg
    monkeypatch.setattr(tracer_pkg, "shm", fake, raising=False)
    monkeypatch.setitem(sys.modules, "gitm.tracer.shm", fake)

    trace, q = load_window(seg)

    assert len(trace.kernels()) == 4 and q.scope == "pid=4242,device=0"
    assert q.format == "raw_shards"


def test_a_segment_without_a_decoder_says_where_to_get_one(tmp_path, monkeypatch):
    seg = tmp_path / "trace.jsonl.4242"
    seg.write_bytes(b"GITMSHM1" + b"\0" * 64)
    monkeypatch.setitem(sys.modules, "gitm.tracer.shm", None)

    with pytest.raises(BadWindow, match="live-loop"):
        load_window(seg)


def test_decoded_events_without_a_header_keep_their_identity(tmp_path):
    """The decoder resets op and layer before recomputing them from markers, so a
    header-less dump of decoded events must be read as decoded, not as collector lines."""
    p = tmp_path / "events.jsonl"
    p.write_text("".join(
        KernelEvent(name="sm90_gemm", start_ns=10 + i * 50_000, end_ns=30_010 + i * 50_000,
                    stream_id=7, device_id=0, range_op="moe_routed", range_layer=6,
                    identity="containment").model_dump_json() + "\n" for i in range(3)))

    trace, q = load_window(p)

    assert q.format == "canonical" and q.layer_labelled_share == 1.0
    assert {k.range_layer for k in trace.kernels()} == {6}


# --------------------------------------------------------------------------- #
# the step count                                                               #
# --------------------------------------------------------------------------- #
def test_the_step_count_comes_from_a_one_kernel_op_not_an_average():
    """Job 678 (K2.6, TP=8): launches / nodes averaged over ops said 6,104
    steps, which at batch 64 is more tokens than the whole run generated.
    The ops run 5, 3, 2 and 1 kernels per node; the window is ~4,067 steps."""
    S = 4067
    nodes = {"moe_routed": 60, "moe_shared": 60, "attn_score_value": 61, "moe_router": 60}
    k = {"moe_routed": 5, "moe_shared": 3, "attn_score_value": 2, "moe_router": 1}
    launches = {op: k[op] * nodes[op] * S for op in nodes}

    got = step_count(launches, nodes)

    assert got.steps == pytest.approx(S)
    assert got.anchor == "moe_router"
    assert got.kernels_per_node == k


def test_an_op_missing_half_its_launches_does_not_halve_the_step_count():
    """Half the true count makes every op whole too (10, 6, 4, 2), so the
    largest count that explains the window is the one kept."""
    nodes = {"moe_routed": 60, "moe_router": 60, "rms_norm": 2}
    launches = {"moe_routed": 5 * 60 * 100, "moe_router": 60 * 100, "rms_norm": 100}

    got = step_count(launches, nodes)

    assert got.steps == pytest.approx(100)
    assert "rms_norm" not in got.kernels_per_node


def test_no_whole_number_fit_leaves_the_step_count_unestablished():
    got = step_count({"a": 100, "b": 137, "c": 251}, {"a": 1, "b": 1, "c": 1})
    assert got.steps is None and got.kernels_per_node == {}


def test_a_split_op_is_named_and_the_step_count_ignores_it(tmp_path):
    """3 kernels per moe_routed node over 5 steps used to read as 15 steps."""
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", 30 * US, 15),
                                  ("topkGatingSoftmax", 5 * US, 5)])
    g = _graph(_node("moe_routed", 10e-6), _node("moe_router", 2e-6))

    rep = _report(p, g, [], basis={"batch": 4})

    assert rep.steps_in_window == pytest.approx(5)
    assert rep.steps_anchor == "moe_router"
    assert rep.kernels_per_node == {"moe_routed": 3, "moe_router": 1}
    assert any("moe_routed x3" in w and "ENG-249" in w for w in rep.warnings)
    assert "from moe_router, one kernel per graph node" in render(rep)
    json.loads(rep.to_json())


def test_the_fallback_count_is_one_embedding_per_step_and_names_the_ops_that_do_not_fit():
    """Job 678's shape: the graph has 2 router nodes per MoE layer and vLLM
    launches 3 router kernels per layer, so no count makes 90% of launches
    whole. The window still has one embedding launch per forward step, the op
    monitor.residuals counts from, so the count comes from there."""
    S = 4072
    nodes = {"embed_tokens": 1, "moe_routed": 60, "moe_shared": 60,
             "attn_score_value": 61, "moe_router": 120}
    launches = {"embed_tokens": S, "moe_routed": 5 * 60 * S, "moe_shared": 3 * 60 * S,
                "attn_score_value": 2 * 61 * S, "moe_router": 3 * 60 * S}

    got = step_count(launches, nodes)

    assert got.steps == pytest.approx(S)
    assert got.anchor == "embed_tokens"
    assert got.kernels_per_node == {"attn_score_value": 2, "embed_tokens": 1,
                                    "moe_routed": 5, "moe_shared": 3}
    assert got.unfit == {"moe_router": 1.5}


def test_without_an_embedding_op_no_fit_still_leaves_the_count_unestablished():
    nodes = {"moe_routed": 60, "moe_router": 120}
    got = step_count({"moe_routed": 5 * 60 * 100, "moe_router": 3 * 60 * 100}, nodes)
    assert got.steps is None and got.unfit == {}


def _split_window(tmp_path, durations_us, steps):
    """One embedding and one moe_routed node per step, the node run as
    several kernels whose times differ, as on K2.6."""
    events = []
    t = 1_000
    for _ in range(steps):
        for name, dur in [("embedding_kernel", 2)] + [(f"fused_moe_kernel_{i}", d)
                                                       for i, d in enumerate(durations_us)]:
            events.append(KernelEvent(name=name, start_ns=t, end_ns=t + dur * US,
                                      stream_id=7, device_id=0, pid=5))
            t += dur * US + 100
    p = tmp_path / "trace.jsonl"
    write_trace_jsonl(p, Trace(workload_id="w", fingerprint="f", run_id="r", device_count=1,
                               vendor="nvidia", captured_at_ns=1, duration_ns=t, events=events))
    return load_window(p)


def test_a_window_floor_is_clipped_once_per_op_not_once_per_kernel(tmp_path):
    """Once ENG-249 shares an op's per-step floor across its kernels, a kernel's
    share is not a prediction of that kernel. Job 678 summed each kernel's
    overshoot and put moe_routed 44,375 ms above its floor; observed minus floor
    was 19,865 ms."""
    steps = 10
    trace, quality = _split_window(tmp_path, [40, 40, 4, 4, 2], steps)
    g = _graph(_node("embed_tokens", 2e-6), _node("moe_routed", 80e-6))
    res = residuals(trace, g)
    routed = [kr for kr in res.per_kernel if kr.op == "moe_routed"]
    assert len(routed) == 5 * steps
    # The allocation ENG-249 makes: the op's floor x steps, shared by prediction.
    for kr in routed:
        kr.t_pred_s = 80e-6 * steps / len(routed)
        kr.window_floor = True

    rep = explain(trace, g, [], quality=quality, res=res, top=0)
    row = next(r for r in rep.ops if r.op == "moe_routed")

    observed, floor = 90e-6 * steps, 80e-6 * steps
    assert row.floor_ms == pytest.approx(floor * 1e3)
    assert row.recoverable_ms == pytest.approx((observed - floor) * 1e3)
    # Per kernel, the two 40 us kernels each ran 24 us over a 16 us share.
    assert row.recoverable_ms < 2 * 24e-6 * steps * 1e3


def test_a_window_floor_under_its_op_total_recovers_nothing(tmp_path):
    steps = 10
    trace, quality = _split_window(tmp_path, [40, 4, 4], steps)
    g = _graph(_node("embed_tokens", 2e-6), _node("moe_routed", 60e-6))
    res = residuals(trace, g)
    routed = [kr for kr in res.per_kernel if kr.op == "moe_routed"]
    for kr in routed:
        kr.t_pred_s = 60e-6 * steps / len(routed)
        kr.window_floor = True

    rep = explain(trace, g, [], quality=quality, res=res, top=0)
    row = next(r for r in rep.ops if r.op == "moe_routed")

    assert row.recoverable_ms == 0.0
    assert row.verdict != OVER_BAND


@pytest.mark.skipif("window_floor" not in {f.name for f in dataclasses.fields(KernelResidual)},
                    reason="needs ENG-249's window-floor allocation in monitor.residuals")
def test_with_eng249_the_row_is_still_the_loops_own_number(tmp_path):
    """The same agreement as above, on a window where residuals itself shares
    the op's floor across its kernels."""
    steps = 120  # past MIN_WINDOW_STEPS, so the allocation applies
    trace, quality = _split_window(tmp_path, [40, 40, 4, 4, 2], steps)
    g = _graph(_node("embed_tokens", 2e-6), _node("moe_routed", 80e-6))
    res = residuals(trace, g)
    assert all(kr.window_floor for kr in res.per_kernel if kr.op == "moe_routed")

    rep = explain(trace, g, [], quality=quality, res=res, top=0)
    theirs = recoverable_by_op(res)

    for r in rep.ops:
        assert r.recoverable_ms == pytest.approx((theirs[r.op] or 0.0) * 1e3), r.op
    assert theirs["moe_routed"] == pytest.approx(10e-6 * steps)


def test_the_headline_op_is_split_by_kernel_name(tmp_path):
    steps = 10
    trace, quality = _split_window(tmp_path, [40, 40, 4, 4, 2], steps)
    g = _graph(_node("embed_tokens", 2e-6), _node("moe_routed", 5e-6))

    rep = explain(trace, g, [], quality=quality, basis={"batch": 64})

    assert rep.row is not None and rep.row.op == "moe_routed"
    assert rep.steps_in_window == pytest.approx(steps)
    names = [k.name for k in rep.row_kernels]
    assert names[:2] == ["fused_moe_kernel_0", "fused_moe_kernel_1"]
    top = rep.row_kernels[0]
    assert top.launches == steps and top.mean_us == pytest.approx(40)
    assert top.share_of_op == pytest.approx(40 / 90)
    assert top.per_node_per_step == pytest.approx(1)
    assert sum(k.share_of_op for k in rep.row_kernels) == pytest.approx(1)
    text = render(rep)
    assert "moe_routed by kernel" in text and "fused_moe_kernel_4" in text
    assert json.loads(rep.to_json())["row_kernels"][0]["name"] == "fused_moe_kernel_0"


def test_the_kernel_split_folds_the_tail_into_one_line(tmp_path):
    trace, quality = _split_window(tmp_path, [50] + [1] * 10, 2)
    g = _graph(_node("embed_tokens", 2e-6), _node("moe_routed", 1e-6))

    rep = explain(trace, g, [], quality=quality)

    assert len(rep.row_kernels) == 9
    tail = rep.row_kernels[-1]
    assert tail.name == "(3 other kernel names)" and tail.launches == 6
    assert sum(k.launches for k in rep.row_kernels) == 11 * 2


def test_the_gate_reads_the_experts_format_from_the_graph(tmp_path):
    """ENG-225's model filter gates on model facts, and an unset fact never
    rejects. The graph says the routed experts' stored format, so a lever that
    needs fp8 experts is refused on INT4 ones and kept on fp8 ones."""
    from gitm.kernels.spec import Applicability

    lever = _spec("fp8_experts", ["moe_routed"], recovers=True)
    lever = lever.model_copy(update={"applicability": Applicability(
        workloads=["vllm-decode"], requires={"is_moe": True,
                                             "weight_format": {"in": ["fp8"]}})})
    p = _write(tmp_path / "w.1", [("fused_moe_kernel", 30 * US, 4)])

    for dtype, ok in (("int4", False), ("fp8", True)):
        rep = _report(p, _graph(_node("moe_routed", 10e-6, dtype=dtype)), [lever])
        ref = next(lv for lv in rep.row.levers if lv.name == "fp8_experts")
        assert ref.applicable is ok, dtype
        assert ok or "weight_format" in ref.why_not


def test_a_kernel_that_starts_at_zero_is_kept(tmp_path):
    """The importer re-bases a trace so its first event starts at 0; that is a
    real timestamp, not a torn record. Only no duration is unusable."""
    p = tmp_path / "w.1"
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(_raw("fused_moe_kernel", 0, 30 * US)) + "\n")
        for i in range(3):
            fh.write(json.dumps(_raw("fused_moe_kernel", (i + 1) * 40 * US, 30 * US)) + "\n")
    trace, q = load_window(p)
    assert len(trace.kernels()) == 4 and q.bad_timestamps == 0


@pytest.mark.parametrize("model", ["moonshotai/Kimi-K2.6"])
def test_flashinfer_is_refused_on_an_all_mla_model(tmp_path, model):
    """FlashInfer serves non-latent attention, and the library gates it on the
    model's attention kinds. Every K2.6 layer is MLA; the graph says so (a latent
    KV rank, one attention formula across layers), so the lever is refused."""
    from gitm.kernels.library import load_library

    graph, basis = _graph_for(model, gpu="h200", batch=64, kv_len=4096, tp=8)
    floor = next(n.prediction.t_pred_s for n in graph.nodes if n.op == "attn_score_value")
    p = _write(tmp_path / "w.1", [("flash_fwd_splitkv_kernel", int(floor * 3e9), 61 * 4)])

    rep = _report(p, graph, load_library(workload="vllm-decode"), basis=basis, top=0)

    row = next(r for r in rep.ops if r.op == "attn_score_value")
    fi = next(lv for lv in row.levers if lv.name == "attention_backend_flashinfer")
    assert not fi.applicable and "attention_kinds" in fi.why_not


def test_levers_gate_on_the_serving_dtype_not_the_ops_stored_one(tmp_path):
    """Qwen3.5-397B-A17B-FP8 prices attention at fp8 and serves on bf16. The
    levers needing fp16 or bf16 are about the serving dtype; gating them on the
    stored fp8 refused all three and demoted the row to a lever that only names
    the op."""
    from gitm.kernels.library import load_library

    graph, basis = _graph_for("qwen3.5-397b-a17b-fp8", gpu="h200", batch=64,
                              kv_len=4096, tp=8)
    floor = next(n.prediction.t_pred_s for n in graph.nodes if n.op == "attn_score_value")
    p = _write(tmp_path / "w.1", [("flash_fwd_splitkv_kernel", int(floor * 3e9), 60)])
    lib = load_library(workload="vllm-decode")

    row = next(r for r in _report(p, graph, lib, basis=basis, top=0).ops
               if r.op == "attn_score_value")

    assert row.dtypes == ("fp8",)  # what the op stores, still shown
    needs_bf16 = ("attention_backend_flashinfer", "kv_cache_block_size_16",
                  "kv_cache_dtype_fp8")
    assert all(lv.applicable for lv in row.levers if lv.name in needs_bf16)
    assert row.lever_class_basis == BASIS_RECOVERS

    # A serving dtype the caller knows wins over the graph's.
    from gitm.optimizer.explain_gap import _default_gate

    gate = dataclasses.replace(_default_gate(basis), dtype="fp32")
    row = next(r for r in _report(p, graph, lib, basis=basis, top=0, gate=gate).ops
               if r.op == "attn_score_value")
    refused = [lv for lv in row.levers if lv.name in needs_bf16]
    assert refused and all("'fp32'" in lv.why_not for lv in refused)


def test_without_a_latent_rank_the_attention_kind_is_left_unread(tmp_path):
    """No kv_lora_rank on the model is not proof of standard attention, so the
    gate is told nothing and a lever needing mha is kept."""
    from gitm.kernels.spec import Applicability

    lever = _spec("mha_only", ["attn_score_value"], recovers=True)
    lever = lever.model_copy(update={"applicability": Applicability(
        workloads=["vllm-decode"], requires={"attention_kinds": {"has": "mha"}})})
    p = _write(tmp_path / "w.1", [("flash_fwd_splitkv_kernel", 30 * US, 4)])
    rep = _report(p, _graph(_node("attn_score_value", 10e-6)), [lever])
    assert next(lv for lv in rep.row.levers if lv.name == "mha_only").applicable

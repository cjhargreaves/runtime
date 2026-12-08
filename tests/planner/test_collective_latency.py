"""A collective costs alpha + bytes / bandwidth, with alpha measured."""

from __future__ import annotations

from dataclasses import replace

import pytest

from gitm.optimizer.bound_classes import IDLE_STALL, MEMORY_BOUND, normalize_bound
from gitm.planner.context import hardware_spec_for, peak_for_sku
from gitm.planner.glm_graph import predict_glm_graph
from gitm.planner.hybrid_graph import predict_hybrid_graph
from gitm.planner.model_catalogue import load_spec
from gitm.planner.moe_graph import predict_moe_graph
from gitm.planner.roofline import (
    BatchConfig,
    ShardingConfig,
    SparseMoEModelSpec,
    collective,
)

H200 = hardware_spec_for(peak_for_sku("H200"))
ALPHA = 5.0e-6


def _ring(rows: int, hidden: int = 7168, tp: int = 8) -> float:
    """Bytes one rank sends for a bf16 ring all-reduce of ``rows`` hidden states."""
    return 2.0 * (tp - 1) / tp * rows * hidden * 2


def _t_link(byts: float) -> float:
    return byts / H200.interconnect_bw_bytes_per_s


def test_only_h200_tp8_is_calibrated():
    assert H200.collective_latency("all_reduce", 8) == ALPHA
    assert H200.collective_latency("all_gather", 8) == 11.1e-6
    assert H200.collective_latency("all_reduce", 4) is None
    assert H200.collective_latency("all_to_all", 8) is None
    for sku in ("H100", "B200", "A100", "MI355X"):
        assert hardware_spec_for(peak_for_sku(sku)).collective_latency_s == ()


def test_a_tiny_all_reduce_costs_alpha():
    """Job 574's batch-1 decode all-reduce: 0.03 us of bytes, ~5 us measured."""
    p = collective("ar", _ring(1), H200, "bf16", kind="all_reduce", world=8)
    assert p.t_pred_s == pytest.approx(ALPHA + _t_link(_ring(1)))
    assert p.latency_calibrated and p.serial_launches == 0
    assert p.bound == "latency" and normalize_bound(p.bound) == IDLE_STALL


def test_a_large_all_reduce_is_link_bound():
    """Job 574's 512-token prefill all-reduce: alpha adds to the bytes term."""
    p = collective("ar", _ring(512), H200, "bf16", kind="all_reduce", world=8)
    assert p.t_pred_s == pytest.approx(ALPHA + _t_link(_ring(512)))
    assert p.bound == "link" and normalize_bound(p.bound) == MEMORY_BOUND


def test_an_uncalibrated_collective_keeps_the_launch_floor():
    p = collective("a2a", 1e3, H200, "bf16", kind="all_to_all", world=8)
    assert not p.latency_calibrated
    assert p.t_pred_s == pytest.approx(H200.kernel_launch_overhead_s)
    assert p.bound == "launch"
    big = collective("a2a", 1e8, H200, "bf16", kind="all_to_all", world=8)
    assert big.t_pred_s == pytest.approx(_t_link(1e8))
    assert big.bound == "link"


def test_a_node_for_two_calls_pays_alpha_twice():
    """One node carrying two reductions' bytes costs what two nodes would."""
    one = collective("ar", _ring(1), H200, "bf16", kind="all_reduce", world=8)
    two = collective("ar", 2 * _ring(1), H200, "bf16", kind="all_reduce", world=8,
                     calls=2)
    assert two.t_pred_s == pytest.approx(2 * one.t_pred_s)


def test_an_uncalibrated_node_for_two_calls_pays_two_launches():
    p = collective("a2a", 1e3, H200, "bf16", kind="all_to_all", world=8, calls=2)
    assert p.t_pred_s == pytest.approx(2 * H200.kernel_launch_overhead_s)
    assert p.serial_launches == 2 and p.bound == "launch"


def test_no_interconnect_bandwidth_stays_unpriced():
    """Alpha alone must not make an unpriced collective look priced."""
    p = collective("ar", _ring(1), replace(H200, interconnect_bw_bytes_per_s=0.0),
                   "bf16", kind="all_reduce", world=8)
    assert p.t_pred_s == 0.0 and p.bytes > 0
    assert p.bound == "link"


def test_moe_graph_pays_alpha_per_all_reduce():
    """Two all-reduce nodes per layer, together carrying both reductions' bytes."""
    spec = SparseMoEModelSpec()
    batch = BatchConfig(batch=64, kv_cache_len=1024)
    g = predict_moe_graph(spec, H200, batch, ShardingConfig(tp=8))
    ar = [n for n in g.nodes if n.op == "tp_all_reduce"]
    layers = {n.layer for n in ar}
    assert len(ar) == 2 * len(layers)
    positions = batch.batch * (1 + batch.speculative_tokens)
    for n in ar:
        byts = _ring(positions, spec.hidden)
        assert n.prediction.bytes == pytest.approx(byts)
        assert n.prediction.t_pred_s == pytest.approx(ALPHA + _t_link(byts))
    assert g.uncalibrated_collective_ops == ()


def test_moe_graph_names_an_uncalibrated_world_size():
    g = predict_moe_graph(SparseMoEModelSpec(), H200, BatchConfig(batch=8),
                          ShardingConfig(tp=4))
    assert g.uncalibrated_collective_ops == ("tp_all_reduce",)


def test_glm_graph_calibrates_the_all_reduces_and_names_the_rest():
    g = predict_glm_graph(load_spec("glm-5.2-fp8"), H200,
                          BatchConfig(batch=1, kv_cache_len=4096),
                          ShardingConfig(tp=8, ep=8))
    ar = [n for n in g.nodes if n.op.startswith("tp_all_reduce")]
    assert ar and all(n.prediction.latency_calibrated for n in ar)
    assert all(n.prediction.t_pred_s == pytest.approx(ALPHA + _t_link(n.prediction.bytes))
               for n in ar)
    assert g.uncalibrated_collective_ops == ("moe_all_to_all",)
    for n in g.nodes:
        if n.op in ("logits_all_gather", "moe_all_to_all", *{a.op for a in ar}):
            assert n.prediction.bound in ("link", "latency", "launch")


@pytest.mark.parametrize("per_layer", [1, 2])
def test_hybrid_graph_pays_alpha_per_all_reduce(per_layer):
    """A layer runs two all-reduces. One node per layer stands for both, so it
    carries alpha twice; one node per all-reduce carries it once."""
    spec = replace(load_spec("qwen3.6-35b-a3b"), all_reduces_per_layer=per_layer)
    g = predict_hybrid_graph(spec, H200, BatchConfig(batch=1), ShardingConfig(tp=8))
    ar = [n for n in g.nodes if n.op == "tp_all_reduce"]
    alphas = 2 // per_layer
    assert ar and all(n.prediction.latency_calibrated for n in ar)
    assert all(n.prediction.t_pred_s
               == pytest.approx(alphas * ALPHA + _t_link(n.prediction.bytes))
               for n in ar)

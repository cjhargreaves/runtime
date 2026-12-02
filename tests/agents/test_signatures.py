"""MVP signatures (gitm.agents.signatures, ENG-226) on hand-made telemetry snapshots."""

from __future__ import annotations

import pytest

from gitm.agents.signatures import CANT_TELL, FIRED, QUIET, read_signatures

TTFT_SLO = 2.0  # seconds

#: A healthy snapshot: everything read, nothing fires, few misses.
CALM = {"served_frac": 1.0, "ttft_p50": 0.3, "miss_ttft": 0.01, "miss_tpot": 0.01,
        "kv_p90": 0.4, "preempt_per_s": 0.0, "running_p90": 128}


def read(**over):
    return read_signatures({**CALM, **over}, ttft_slo_s=TTFT_SLO)


def test_calm_snapshot_is_all_quiet_and_gated():
    r = read()
    assert {s.name: s.status for s in r.signatures} == {
        "overloaded": QUIET, "kv_capacity": QUIET, "small_batch_decode": QUIET,
        # No DCGM fields in CALM: the GPU signatures can't tell.
        "moe_imbalance": CANT_TELL, "host_bound": CANT_TELL}
    # 1.99% of requests lost, 5% opens the gate fully.
    assert r.gate == pytest.approx(0.0199 / 0.05)


@pytest.mark.parametrize("over", [{"served_frac": 0.85}, {"ttft_p50": 1.8}])
def test_overloaded_fires_on_either_branch(over):
    s = read(**over).get("overloaded")
    assert s.status == FIRED and s.strength > 0.5
    assert "data_parallel_size:up" in s.motivates


def test_unserved_load_counts_as_lost_for_the_gate():
    # 15% unserved: gate fully open even with few misses.
    assert read(served_frac=0.85).gate == 1.0


def test_barely_overloaded_does_not_open_the_gate():
    # served 0.965 fires overloaded weakly; 1 - 0.965 * 0.99 * 0.99 = 5.4% lost, not 100%.
    r = read(served_frac=0.965, miss_ttft=0.0, miss_tpot=0.0)
    assert r.get("overloaded").status == FIRED
    assert r.gate == pytest.approx(0.035 / 0.05)


@pytest.mark.parametrize("over", [{"kv_p90": 0.95}, {"preempt_per_s": 0.2}])
def test_kv_capacity_fires_on_either_branch(over):
    assert read(**over).get("kv_capacity").status == FIRED


def test_gauges_are_per_rank():
    # 1.8 summed over 2 ranks is 0.9 each: full. 100 running over 2 ranks is 50: small.
    r = read_signatures({**CALM, "kv_p90": 1.8, "running_p90": 100}, ttft_slo_s=TTFT_SLO,
                        data_parallel_size=2)
    assert r.get("kv_capacity").status == FIRED
    assert r.get("small_batch_decode").status == FIRED


def test_small_batch_fires_under_64():
    assert read(running_p90=16).get("small_batch_decode").status == FIRED
    assert read(running_p90=64).get("small_batch_decode").status == QUIET


def test_missing_field_is_cant_tell_never_quiet():
    snap = {k: v for k, v in CALM.items() if k != "kv_p90"}
    s = read_signatures(snap, ttft_slo_s=TTFT_SLO).get("kv_capacity")
    assert s.status == CANT_TELL and s.missing == ["kv_p90"]


def test_one_branch_firing_beats_the_other_missing():
    snap = {k: v for k, v in CALM.items() if k != "kv_p90"} | {"preempt_per_s": 0.2}
    s = read_signatures(snap, ttft_slo_s=TTFT_SLO).get("kv_capacity")
    assert s.status == FIRED and s.missing == ["kv_p90"]


def test_no_slo_leaves_ttft_branch_unknown():
    s = read_signatures(CALM, ttft_slo_s=None).get("overloaded")
    assert s.status == CANT_TELL and s.missing == ["ttft_p50"]


def test_side_share_follows_the_misses():
    r = read(miss_ttft=0.30, miss_tpot=0.10)
    assert r.side_share == pytest.approx({"ttft": 0.75, "tpot": 0.25})
    assert r.gate == 1.0


def test_no_miss_fields_means_no_share_and_no_gate():
    snap = {k: v for k, v in CALM.items() if k not in ("miss_ttft", "miss_tpot")}
    r = read_signatures(snap, ttft_slo_s=TTFT_SLO)
    assert r.side_share is None and r.gate is None


def test_fired_sort_first_by_strength():
    r = read(kv_p90=0.99, running_p90=40)
    assert [s.name for s in r.fired] == ["kv_capacity", "small_batch_decode"]


def test_overloaded_is_a_flag_and_sorts_after_any_fired_cause():
    # Overloaded at full strength, KV barely full: the cause still comes first.
    r = read(served_frac=0.5, kv_p90=0.81)
    assert r.get("overloaded").kind == "flag" and r.get("kv_capacity").kind == "cause"
    assert r.get("overloaded").strength > r.get("kv_capacity").strength
    assert [s.name for s in r.fired] == ["kv_capacity", "overloaded"]
    assert r.falling_behind


def test_not_falling_behind_without_the_flag():
    assert not read(kv_p90=0.99).falling_behind


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "0.9", None])
def test_unreadable_values_are_cant_tell_not_fired(bad):
    s = read(kv_p90=bad, preempt_per_s=bad).get("kv_capacity")
    assert s.status == CANT_TELL and set(s.missing) == {"kv_p90", "preempt_per_s"}


@pytest.mark.parametrize("slo", [0.0, -1.0, float("nan")])
def test_bad_ttft_slo_raises_instead_of_reading_quiet(slo):
    with pytest.raises(ValueError):
        read_signatures(CALM, ttft_slo_s=slo)


def test_bad_dp_size_raises():
    with pytest.raises(ValueError):
        read_signatures(CALM, ttft_slo_s=TTFT_SLO, data_parallel_size=0)


def test_threshold_and_ramp_overrides_move_together():
    # Threshold 32 with the default ramp 48 can't reach full strength; with ramp 24 it can.
    snap = {**CALM, "running_p90": 8}
    r = read_signatures(snap, ttft_slo_s=TTFT_SLO, thresholds={"running_p90": 32})
    assert r.get("small_batch_decode").strength == pytest.approx(24 / 48)
    r = read_signatures(snap, ttft_slo_s=TTFT_SLO, thresholds={"running_p90": 32},
                        ramps={"running_p90": 24})
    assert r.get("small_batch_decode").strength == pytest.approx(1.0)


def test_served_threshold_boundary():
    assert read(served_frac=0.97).get("overloaded").status == QUIET
    assert read(served_frac=0.92).get("overloaded").strength == pytest.approx(1.0)


def test_one_miss_field_missing_gives_no_share_and_no_gate():
    snap = {k: v for k, v in CALM.items() if k != "miss_tpot"}
    r = read_signatures(snap, ttft_slo_s=TTFT_SLO)
    assert r.side_share is None and r.gate is None


def test_get_unknown_name_raises_key_error():
    with pytest.raises(KeyError):
        read().get("nope")


def test_unknown_served_load_leaves_a_small_miss_gate_unknown():
    # No served_frac and no misses: unserved load could still be anything, so no gate,
    # and the overloaded flag firing from TTFT keeps its score.
    snap = {k: v for k, v in CALM.items() if k != "served_frac"}
    r = read_signatures({**snap, "miss_ttft": 0.0, "miss_tpot": 0.0, "ttft_p50": 1.8},
                        ttft_slo_s=TTFT_SLO)
    assert r.gate is None and r.side_share == {"ttft": 0.5, "tpot": 0.5}
    assert r.get("overloaded").status == FIRED


def test_unknown_served_load_still_gates_open_on_misses_alone():
    snap = {k: v for k, v in CALM.items() if k != "served_frac"}
    assert read_signatures({**snap, "miss_ttft": 0.06}, ttft_slo_s=TTFT_SLO).gate == 1.0


@pytest.mark.parametrize("over", [
    {"ramps": {"running_p90": -48}}, {"ramps": {"running_p90": 0}},
    {"ramps": {"kv_p90": float("nan")}}, {"thresholds": {"gate_miss": 0}},
    {"thresholds": {"kv_p90": float("inf")}}, {"thresholds": {"kv_p90": "0.8"}},
])
def test_bad_overrides_raise(over):
    with pytest.raises(ValueError):
        read_signatures(CALM, ttft_slo_s=TTFT_SLO, **over)


GPU = {"gpu_sm_active_spread": 0.02, "gpu_gr_active_mean": 0.9, "busy_frac": 1.0}
CAP = 512  # largest captured CUDA-graph batch


def test_moe_imbalance_needs_moe_with_ep_and_cuda_graphs():
    snap = {**CALM, **GPU, "gpu_sm_active_spread": 0.20}
    fired = read_signatures(snap, ttft_slo_s=TTFT_SLO, moe_ep=True, cuda_graph_max_batch=CAP)
    s = fired.get("moe_imbalance")
    assert s.status == FIRED and s.strength == pytest.approx(1.0)
    assert s.motivates == ("enable_eplb:True",) and s.kind == "cause"
    # A dense model, or no EP: doesn't apply.
    dense = read_signatures(snap, ttft_slo_s=TTFT_SLO, moe_ep=False, cuda_graph_max_batch=CAP)
    assert dense.get("moe_imbalance").status == QUIET
    # Eager mode spreads SM active by itself, and an unknown layout can't be judged.
    eager = read_signatures(snap, ttft_slo_s=TTFT_SLO, moe_ep=True)
    assert eager.get("moe_imbalance").status == CANT_TELL
    assert eager.get("moe_imbalance").missing == ["cuda_graph_max_batch"]
    unknown = read_signatures(snap, ttft_slo_s=TTFT_SLO, cuda_graph_max_batch=CAP)
    assert unknown.get("moe_imbalance").missing == ["moe_ep"]


def test_moe_imbalance_cant_tell_when_batches_pass_the_captured_size():
    # Graphs on, but running p90 128 per rank is past a 64 capture: those steps ran eager.
    snap = {**CALM, **GPU, "gpu_sm_active_spread": 0.20}
    s = read_signatures(snap, ttft_slo_s=TTFT_SLO, moe_ep=True,
                        cuda_graph_max_batch=64).get("moe_imbalance")
    assert s.status == CANT_TELL and s.missing == ["cuda_graph_max_batch"]
    assert "eager" in s.note
    # Per rank: 128 across 2 DP ranks is 64 each, within the capture.
    s = read_signatures(snap, ttft_slo_s=TTFT_SLO, moe_ep=True, cuda_graph_max_batch=64,
                        data_parallel_size=2).get("moe_imbalance")
    assert s.status == FIRED
    # No running reading: can't check the batch against the capture.
    no_run = {k: v for k, v in snap.items() if k != "running_p90"}
    s = read_signatures(no_run, ttft_slo_s=TTFT_SLO, moe_ep=True,
                        cuda_graph_max_batch=CAP).get("moe_imbalance")
    assert s.status == CANT_TELL and s.missing == ["running_p90"]


def test_moe_imbalance_quiet_on_even_gpus():
    r = read_signatures({**CALM, **GPU}, ttft_slo_s=TTFT_SLO, moe_ep=True,
                        cuda_graph_max_batch=CAP)
    assert r.get("moe_imbalance").status == QUIET


def test_moe_imbalance_reads_the_spread_over_busy_time():
    def moe(spread, busy):
        return read_signatures({**CALM, **GPU, "gpu_sm_active_spread": spread,
                                "busy_frac": busy}, ttft_slo_s=TTFT_SLO, moe_ep=True,
                               cuda_graph_max_batch=CAP).get("moe_imbalance")

    # 0.046 / 0.9 = 0.051 while busy: fires, where the window mean alone would be quiet.
    assert moe(0.046, 0.9).status == FIRED
    assert moe(0.046, 1.0).status == QUIET
    # Middle of the ramp: 0.1125 / 0.9 = 0.125, strength 0.5 (0.42 without the division).
    assert moe(0.1125, 0.9).strength == pytest.approx(0.5)
    # Busy half the time, a real 0.08 gap reads 0.04: can't tell, not quiet.
    s = moe(0.04, 0.5)
    assert s.status == CANT_TELL and s.missing == ["busy_frac"]
    assert moe(0.0, 0.0).status == QUIET


def test_moe_imbalance_names_an_absent_busy_share():
    snap = {k: v for k, v in {**CALM, **GPU}.items() if k != "busy_frac"}
    s = read_signatures(snap, ttft_slo_s=TTFT_SLO, moe_ep=True,
                        cuda_graph_max_batch=CAP).get("moe_imbalance")
    assert s.status == CANT_TELL and s.missing == ["busy_frac"]


def test_moe_imbalance_without_dcgm_names_the_field():
    r = read_signatures({**CALM, "busy_frac": 1.0}, ttft_slo_s=TTFT_SLO, moe_ep=True,
                        cuda_graph_max_batch=CAP)
    assert r.get("moe_imbalance").missing == ["gpu_sm_active_spread"]


def test_host_bound_fires_when_the_gpu_idles_with_work_in_flight():
    r = read(**{**GPU, "gpu_gr_active_mean": 0.2})
    s = r.get("host_bound")
    assert s.status == FIRED and s.strength == pytest.approx(1.0)
    assert "max_cudagraph_capture_size:up" in s.motivates
    assert read(**GPU).get("host_bound").status == QUIET
    # Nothing ran: an idle GPU is not host bound.
    assert read(**{**GPU, "gpu_gr_active_mean": 0.0, "busy_frac": 0.0}).get(
        "host_bound").status == QUIET


def test_host_bound_reads_gpu_activity_over_busy_time():
    # Busy in 20% of ticks and fully active then: mean 0.2 is idle time, not host waits.
    s = read(**{**GPU, "gpu_gr_active_mean": 0.2, "busy_frac": 0.2}).get("host_bound")
    assert s.status == CANT_TELL and s.missing == ["busy_frac"]
    # 0.47 / 0.9 = 0.52 active while busy: quiet, where the window mean alone would fire.
    assert read(**{**GPU, "gpu_gr_active_mean": 0.47, "busy_frac": 0.9}).get(
        "host_bound").status == QUIET
    # Middle of the ramp: 0.315 / 0.9 = 0.35, strength 0.5 (0.62 without the division).
    s = read(**{**GPU, "gpu_gr_active_mean": 0.315, "busy_frac": 0.9}).get("host_bound")
    assert s.status == FIRED and s.strength == pytest.approx(0.5)


@pytest.mark.parametrize("drop, missing", [
    ("busy_frac", ["busy_frac"]), ("gpu_gr_active_mean", ["gpu_gr_active_mean"])])
def test_host_bound_names_only_the_absent_input(drop, missing):
    snap = {k: v for k, v in {**CALM, **GPU}.items() if k != drop}
    s = read_signatures(snap, ttft_slo_s=TTFT_SLO).get("host_bound")
    assert s.status == CANT_TELL and s.missing == missing

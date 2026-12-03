"""Offline plan (gitm.optimizer.offline_plan, ENG-232): filter, step, score, stages, budget."""

from __future__ import annotations

import re
from dataclasses import asdict

import pytest

from gitm.agents.signatures import read_signatures
from gitm.optimizer.knob_table import STAGES, candidates, load_table
from gitm.optimizer.model_facts import facts_from_config
from gitm.optimizer.offline_plan import KERNEL_FIRST, format_plan, plan_pass
from gitm.optimizer.preconditions import GateContext

from .test_model_filter import KIMI_K26, QWEN3_8B, QWEN3_32B, _ctx, _engine

#: Qwen3-8B on one GPU of an 8-GPU node: every table knob unset (its default) but these.
LAUNCH = {**{r["concept"]: None for r in load_table()},"tensor_parallel_size": 1, "data_parallel_size": 1, "decode_context_parallel_size": 1,
          "attention_backend": None, "moe_backend": None, "max_num_batched_tokens": 8192,
          "max_num_seqs": 256, "gpu_memory_utilization": 0.9, "speculative_method": None,
          "num_speculative_tokens": None}
CALM = {"served_frac": 1.0, "ttft_p50": 0.2, "miss_ttft": 0.005, "miss_tpot": 0.005,
        "kv_p90": 0.4, "preempt_per_s": 0.0, "running_p90": 128}
TTFT_SLO = 1.259


def _vllm_ctx():
    return _ctx(_engine(QWEN3_8B, use_mla=False, tp=1))


def _sglang_ctx():
    return GateContext(workload="sglang-decode", dtype="bf16", hardware="NVIDIA H200",
                       num_gpus=8, has_collective=True, has_interconnect=True,
                       tensor_parallel_size=1, **asdict(facts_from_config(QWEN3_8B)))


def plan(engine="vllm", launch=LAUNCH, **snap):
    ctx = _vllm_ctx() if engine == "vllm" else _sglang_ctx()
    report = read_signatures({**CALM, **snap}, ttft_slo_s=TTFT_SLO)
    return plan_pass(candidates(engine), ctx, report, launch)


def names(p, stage=None):
    return [ab.candidate.name for ab in p.abs if stage is None or ab.stage == stage]


def test_overloaded_plans_more_replicas_and_budget_nearest_step_first():
    p = plan(served_frac=0.8, miss_ttft=0.3)
    assert names(p, "topology")[:3] == ["data_parallel_size=2", "data_parallel_size=4",
                                        "data_parallel_size=8"]
    # Suggested first; the open slot goes to the nearest unsuggested change, in table order.
    assert names(p, "scheduler")[:3] == ["max_num_batched_tokens=16384",
                                         "max_num_batched_tokens=32768",
                                         "max_num_batched_tokens=4096"]
    assert [ab.suggested for ab in p.abs if ab.stage == "scheduler"][:3] == [True, True, False]
    scores = [ab.score for ab in p.abs if ab.stage == "topology"]
    assert scores[0] - scores[1] == pytest.approx(0.1)
    assert all("overloaded" in ab.reasons[0] for ab in p.abs if ab.suggested)


def test_kv_pressure_plans_kv_room_one_step_each_way():
    p = plan(kv_p90=0.97, preempt_per_s=0.3, miss_ttft=0.2)
    assert set(names(p, "scheduler")[:3]) == {"gpu_memory_utilization=0.95",
                                              "max_num_seqs=128", "max_num_seqs=64"}


def test_small_batch_plans_draft_free_speculation():
    p = plan(running_p90=8, miss_tpot=0.3)
    # Draft-free methods are suggested; MTP follows (Qwen3-8B's MTP layers can't be told).
    assert names(p, "speculation") == ["speculative_method=ngram", "speculative_method=suffix",
                                       "speculative_method=mtp"]
    # The table has no SGLang spelling for suffix decoding.
    sglang = names(plan("sglang", running_p90=8, miss_tpot=0.3), "speculation")
    assert sglang[0] == "speculative_method=ngram"
    assert "speculative_method=suffix" not in sglang


def test_signatures_only_suggest_a_calm_run_still_gets_a_plan():
    # Nothing fires: every stage still fills, nearest change first, then table order.
    p = plan()
    assert not any(ab.suggested for ab in p.abs)
    assert names(p, "topology")[0] == "data_parallel_size=2"
    # Nearest change first: within each non-kernel stage, grid steps never go down.
    for st in ("topology", "scheduler", "speculation"):
        steps = [ab.steps for ab in p.abs if ab.stage == st]
        assert steps[0] == 1 and steps == sorted(steps)
    # No cap: every candidate that passed the filter is in the order.
    assert len([ab for ab in p.abs if ab.stage == "topology"]) > 3
    assert names(p, "kernels")[0] == "attention_backend=FLASH_ATTN"
    assert all("no signature suggests it" in ab.reasons[0] for ab in p.abs if not ab.explore)


def test_numeric_knobs_without_a_launch_value_take_no_step():
    # Left out of the launch is can't tell (None would read as the engine default).
    launch = {k: v for k, v in LAUNCH.items() if k != "data_parallel_size"}
    p = plan(launch=launch, served_frac=0.8, miss_ttft=0.3)
    assert not any(n.startswith("data_parallel_size") for n in names(p))
    why = dict((c.name, w) for c, w in p.unplanned)
    assert why["data_parallel_size=2"].startswith("no launch value")


def test_rejects_keep_their_reasons():
    p = plan()
    why = dict((c.name, w) for c, w in p.rejected)
    assert "is_moe" in why["moe_backend=triton"]
    assert "attention_kinds" in why["attention_backend=FLASHMLA"]
    assert "speculative_method" in why["num_speculative_tokens=5"]  # parent unset


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_the_order_holds_every_candidate_once_in_stage_order(engine):
    p = plan(engine, served_frac=0.8, kv_p90=0.97, preempt_per_s=0.3, running_p90=8,
             miss_ttft=0.3, miss_tpot=0.3)
    got = names(p)
    assert len(got) == len(set(got)) and p.launches == 2 * len(p.abs)
    # Topology, kernel backends, scheduler, speculation, then the other kernel knobs.
    part = [("kernels+" if ab.stage == "kernels" and ab.candidate.concept not in KERNEL_FIRST
             else ab.stage) for ab in p.abs]
    seq = ["topology", "kernels", "scheduler", "speculation", "kernels+"]
    assert part == sorted(part, key=seq.index)
    # Nothing that passed the filter is left out for a cap; only for a missing grid step.
    assert not any(w.startswith("past ") for _, w in p.unplanned)
    out = format_plan(p)
    assert f"{engine}: {len(p.abs)} candidates in order, {p.launches} launches" in out
    assert p.node_hours(launch_to_ready_s=120, arm_s=600) == pytest.approx(p.launches * 0.2)


def test_kernel_backends_keep_their_stage_and_other_kernel_knobs_go_last():
    p = plan(running_p90=8, miss_tpot=0.3)
    order = [ab.candidate for ab in p.abs]
    last_spec = max(i for i, c in enumerate(order) if c.stage == "speculation")
    backends = [i for i, c in enumerate(order) if c.concept in KERNEL_FIRST]
    others = [i for i, c in enumerate(order) if c.stage == "kernels"
              and c.concept not in KERNEL_FIRST]
    assert backends and others
    assert max(backends) < min(i for i, c in enumerate(order) if c.stage == "scheduler")
    assert min(others) > last_spec  # no signal and no win on the screens: last


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_the_printout_is_in_search_order(engine):
    p = plan(engine, running_p90=8, miss_tpot=0.3)
    body = format_plan(p).split("  rejected by the filter")[0]
    printed = re.findall(r"^ +(\d+)\. (\S+)", body, re.M)
    assert printed == [(str(i), ab.candidate.name) for i, ab in enumerate(p.abs, 1)]
    heads = re.findall(r"^  (\S.*):(?: \(none\))?$", body, re.M)
    assert heads == ["topology", "kernels", "scheduler", "speculation", "kernels, not backends"]


def test_long_prefill_threshold_steps_from_its_default():
    # vLLM 0.31 leaves it at 0 (off) unless partial prefills are on, so its grid is reachable.
    assert {"long_prefill_token_threshold=512", "long_prefill_token_threshold=2048",
            "long_prefill_token_threshold=8192"} <= set(names(plan()))


def test_one_engine_per_plan():
    with pytest.raises(ValueError, match="one engine"):
        plan_pass(candidates("vllm") + candidates("sglang"), _vllm_ctx(),
                  read_signatures(CALM, ttft_slo_s=TTFT_SLO), LAUNCH)


def test_layouts_that_cant_launch_are_rejected():
    # Qwen3-32B at TP 2 on 8 GPUs: DP 8 needs 16 GPUs; DCP must divide TP.
    ctx = _ctx(_engine(QWEN3_32B, use_mla=False, tp=2))
    report = read_signatures({**CALM, "served_frac": 0.8, "kv_p90": 0.97, "miss_ttft": 0.3},
                             ttft_slo_s=TTFT_SLO)
    # TP comes from the engine's report on the context; the launch args don't carry it.
    launch = {k: v for k, v in LAUNCH.items() if k != "tensor_parallel_size"}
    p = plan_pass(candidates("vllm"), ctx, report, launch)
    why = dict((c.name, w) for c, w in p.rejected)
    assert "16 GPUs" in why["data_parallel_size=8"]
    assert "divide" in why["decode_context_parallel_size=4"]
    assert "KV heads" in why["decode_context_parallel_size=2"]  # 8 KV heads at TP 2
    assert {"data_parallel_size=2", "data_parallel_size=4"} <= set(names(p))


def test_numeric_launch_values_from_a_command_line_still_step():
    p = plan(launch={k: (str(v) if v is not None else None) for k, v in LAUNCH.items()},
             served_frac=0.8, miss_ttft=0.3)
    assert "data_parallel_size=2" in names(p)


def test_sglang_launch_spellings_are_read_back():
    # A launch on fa3 is FLASH_ATTN already, so it's a no-op and the next backend leads.
    p = plan("sglang", launch={**LAUNCH, "attention_backend": "fa3"})
    assert names(p, "kernels")[0] == "attention_backend=FLASHINFER"
    assert "attention_backend=FLASH_ATTN" not in names(p)


def test_a_caller_with_a_budget_can_cap_the_order():
    report = read_signatures({**CALM, "served_frac": 0.8, "miss_ttft": 0.3}, ttft_slo_s=TTFT_SLO)
    full = plan_pass(candidates("vllm"), _vllm_ctx(), report, LAUNCH)
    p = plan_pass(candidates("vllm"), _vllm_ctx(), report, LAUNCH, per_stage=2, max_abs=5)
    assert len(p.abs) == 5 and all(sum(a.stage == s for a in p.abs) <= 2 for s in STAGES)
    assert any("past 5 A/Bs" in w for _, w in p.unplanned)
    # The capped order is a prefix of each stage's full order.
    for s in STAGES:
        assert names(p, s) == names(full, s)[:len(names(p, s))]


def test_planned_speculation_shows_its_token_count():
    p = plan(running_p90=8, miss_tpot=0.3)
    assert "(with num_speculative_tokens=5)" in format_plan(p)


def test_tp_and_pp_steps_must_fit_the_node_too():
    # Qwen3-8B as DP 8 on 8 GPUs: any TP or PP step needs 16 GPUs.
    ctx = _ctx(_engine(QWEN3_8B, use_mla=False, tp=1, dp=8))
    p = plan_pass(candidates("vllm"), ctx, read_signatures(CALM, ttft_slo_s=TTFT_SLO),
                  {**LAUNCH, "data_parallel_size": 8})
    why = dict((c.name, w) for c, w in p.rejected)
    assert "16 GPUs" in why["tensor_parallel_size=2"]
    assert "16 GPUs" in why["pipeline_parallel_size=2"]
    assert "16 GPUs" in why["prefill_context_parallel_size=2"]


def test_dcp_on_a_gqa_model_needs_tp_above_its_kv_heads():
    # Qwen3-8B has 8 KV heads: at TP 8 every rank holds one, so DCP has nothing to shard.
    ctx = _ctx(_engine(QWEN3_8B, use_mla=False, tp=8))
    p = plan_pass(candidates("vllm"), ctx, read_signatures(CALM, ttft_slo_s=TTFT_SLO),
                  {**LAUNCH, "tensor_parallel_size": 8})
    why = dict((c.name, w) for c, w in p.rejected)
    assert "KV heads" in why["decode_context_parallel_size=2"]


def test_an_unset_knob_reads_as_the_engine_default():
    # vLLM's executor is mp on one node: unset, mp is a no-op, not an A/B.
    p = plan(launch={**LAUNCH, "distributed_executor_backend": None})
    why = dict((c.name, w) for c, w in p.rejected)
    assert why["distributed_executor_backend=mp"].startswith("no-op")


def test_a_tp_step_must_keep_the_launch_dcp_dividing_it():
    # K2.6 (MLA) at TP 8 with DCP 8: TP 4 would leave DCP 8 over it.
    ctx = _ctx(_engine(KIMI_K26, use_mla=True, tp=8))
    p = plan_pass(candidates("vllm"), ctx, read_signatures(CALM, ttft_slo_s=TTFT_SLO),
                  {**LAUNCH, "tensor_parallel_size": 8, "decode_context_parallel_size": 8})
    why = dict((c.name, w) for c, w in p.rejected)
    assert "DCP 8" in why["tensor_parallel_size=4"]


def test_an_unset_numeric_knob_steps_from_its_default():
    # vLLM's block size is 16: unset, it steps to 32.
    p = plan(launch={**LAUNCH, "block_size": None})
    assert "block_size=32" not in dict((c.name, w) for c, w in p.rejected)
    assert all(not w.startswith("no launch value") for c, w in p.unplanned
               if c.name == "block_size=32")


def test_a_tp_step_must_split_the_kv_heads():
    # Qwen3-32B has 8 KV heads; from TP 2, TP 4 and 8 split them, so they stay eligible.
    ctx = _ctx(_engine(QWEN3_32B, use_mla=False, tp=2))
    p = plan_pass(candidates("vllm"), ctx, read_signatures(CALM, ttft_slo_s=TTFT_SLO),
                  {**LAUNCH, "tensor_parallel_size": 2})
    why = dict((c.name, w) for c, w in p.rejected)
    assert "tensor_parallel_size=4" not in why and "tensor_parallel_size=8" not in why


def test_a_full_tp_node_gets_dp_up_tp_down_moves():
    # Qwen3-8B at TP 8 fills the node: DP up alone needs 16+ GPUs, TP down alone idles
    # GPUs. The joint moves keep 8 GPUs, and overloaded suggests them (DP up).
    ctx = _ctx(_engine(QWEN3_8B, use_mla=False, tp=8))
    launch = {**LAUNCH, "tensor_parallel_size": 8}
    report = read_signatures({**CALM, "served_frac": 0.8, "miss_ttft": 0.3}, ttft_slo_s=TTFT_SLO)
    p = plan_pass(candidates("vllm"), ctx, report, launch)
    assert names(p, "topology")[:3] == ["data_parallel_size=2+tensor_parallel_size=4",
                                        "data_parallel_size=4+tensor_parallel_size=2",
                                        "data_parallel_size=8+tensor_parallel_size=1"]
    assert all(ab.suggested and not ab.by_cause for ab in p.abs[:3])
    why = dict((c.name, w) for c, w in p.rejected)
    assert "16 GPUs" in why["data_parallel_size=2"]
    joint = next(ab.candidate for ab in p.abs if ab.candidate.joint)
    assert joint.spec().knob_values == {"data_parallel_size": 2, "tensor_parallel_size": 4}
    # The exported flag value is the move's DP size, not the template row's.
    assert all(ab.candidate.engine_value == ab.candidate.value for ab in p.abs[:3])


def test_joint_moves_are_gated_on_both_knobs():
    # Qwen3-32B (bf16, about 64 GB) at TP 8 on 40 GB cards: TP 2 still holds the weights,
    # TP 1 doesn't, so only TP 1 x DP 8 is rejected, for its weights.
    ctx = _ctx(_engine(QWEN3_32B, use_mla=False, tp=8), hbm_bytes=40e9)
    launch = {**LAUNCH, "tensor_parallel_size": 8}
    p = plan_pass(candidates("vllm"), ctx, read_signatures(CALM, ttft_slo_s=TTFT_SLO), launch)
    why = dict((c.name, w) for c, w in p.rejected)
    assert why["data_parallel_size=8+tensor_parallel_size=1"].startswith(
        "weights don't fit at data_parallel_size=8, tensor_parallel_size=1")
    assert "data_parallel_size=4+tensor_parallel_size=2" not in why


def test_no_joint_moves_at_tp_1():
    assert not any(c.joint for c, _ in plan().rejected + plan().unplanned)
    assert not any(ab.candidate.joint for ab in plan().abs)


def test_a_fired_cause_goes_before_the_overloaded_flag():
    # Overloaded at full strength, KV barely full: KV's levers still come first.
    p = plan(served_frac=0.5, kv_p90=0.81, miss_ttft=0.3)
    sched = [ab for ab in p.abs if ab.stage == "scheduler"]
    assert [ab.tier for ab in sched] == sorted(ab.tier for ab in sched)
    assert sched[0].by_cause and sched[0].candidate.concept in (
        "gpu_memory_utilization", "max_num_seqs")
    assert any("flag: after any cause" in " ".join(ab.reasons) for ab in p.abs)


def test_the_kernel_slot_skips_the_engines_resolved_backend():
    # Unread auto: the slot may repeat the engine's pick, and says so.
    unread = next(ab for ab in plan().abs if ab.explore)
    assert unread.candidate.name == "attention_backend=FLASH_ATTN"
    assert "auto and unread" in unread.reasons[-1]
    # vLLM 0.31 on H200 logs "Using FLASH_ATTN attention backend" for Qwen3-8B: pass it.
    read = next(ab for ab in plan(launch={**LAUNCH, "attention_backend": "FLASH_ATTN"}).abs
                if ab.explore)
    assert read.candidate.name == "attention_backend=FLASHINFER"
    assert not any("unread" in r for r in read.reasons)


def test_dcgm_signatures_feed_the_plan():
    # Host bound on Qwen3-8B (GR active 0.2 with work in flight): a bigger capture size is
    # suggested, by a cause.
    report = read_signatures({**CALM, "gpu_gr_active_mean": 0.2, "gpu_sm_active_spread": 0.0,
                              "busy_frac": 1.0},
                             ttft_slo_s=TTFT_SLO, moe_ep=False, cuda_graph_max_batch=256)
    p = plan_pass(candidates("vllm"), _vllm_ctx(), report,
                  {**LAUNCH, "max_cudagraph_capture_size": 256})
    sched = [ab for ab in p.abs if ab.stage == "scheduler"]
    assert sched[0].candidate.concept == "max_cudagraph_capture_size" and sched[0].by_cause
    assert "host_bound" in sched[0].reasons[0]

"""Parent and no-op checks: the gate reads the launch's engine args (ENG-225).

The cases are false keeps from the Nov 17 ranker prototype's filter run, where a child
knob or the launch's own value would have taken an A/B slot and measured nothing.
"""

from __future__ import annotations

import pytest

from gitm.kernels.spec import Applicability, InterventionSpec
from gitm.optimizer.preconditions import GateContext, applicable


def _spec(knob, value, parent=None, **kw) -> InterventionSpec:
    return InterventionSpec(
        name=f"{knob}={value}", summary="test lever", knob=knob, value=value,
        expected_delta_mean=0.0, expected_delta_lo=0.0, expected_delta_hi=0.0,
        source="unit-test", applicability=Applicability(parent=parent), **kw)


def _ctx(**args) -> GateContext:
    return GateContext(workload="vllm-decode", launch_args=args)


@pytest.mark.parametrize("knob, value, parent, launch", [
    ("num_speculative_tokens", 3, {"speculative_method": True}, {"speculative_method": None}),
    ("num_speculative_tokens", 3, {"speculative_method": True}, {"speculative_method": "off"}),
    ("dcp_comm_backend", "a2a", {"decode_context_parallel_size": {"min": 2}},
     {"decode_context_parallel_size": 1}),
    ("ngram_window", 8, {"speculative_method": "ngram"}, {"speculative_method": "eagle3"}),
    ("knob", 1, {"attention_backend": {"in": ["FLASHINFER", "FLASH_ATTN"]}},
     {"attention_backend": "TRITON_ATTN"}),
    ("knob", 1, {"cudagraph_capture_sizes": {"has": 64}}, {"cudagraph_capture_sizes": [1, 32]}),
    ("knob", 1, {"cudagraph_capture_sizes": {"has": 64}}, {"cudagraph_capture_sizes": "1,32"}),
])
def test_a_child_knob_needs_its_parent_in_the_launch(knob, value, parent, launch):
    ok, reason = applicable(_spec(knob, value, parent), _ctx(**launch))
    assert not ok and "in the launch" in reason


@pytest.mark.parametrize("parent, launch", [
    ({"speculative_method": True}, {"speculative_method": "ngram"}),
    ({"decode_context_parallel_size": {"min": 2}}, {"decode_context_parallel_size": 8}),
    ({"speculative_method": "ngram"}, {"speculative_method": "NGRAM"}),
    ({"attention_backend": {"in": ["FLASHINFER", "FLASH_ATTN"]}},
     {"attention_backend": "FLASHINFER"}),
    ({"attention_backend": {"in": ["flashinfer"]}}, {"attention_backend": "FlashInfer"}),
    ({"cudagraph_capture_sizes": {"has": 64}}, {"cudagraph_capture_sizes": [1, 32, 64]}),
    ({"cudagraph_capture_sizes": {"has": 64}}, {"cudagraph_capture_sizes": "[1, 32, 64]"}),
    # A number has no items: can't tell, which never rejects.
    ({"cudagraph_capture_sizes": {"has": 64}}, {"cudagraph_capture_sizes": 64}),
])
def test_a_child_knob_passes_when_its_parent_is_set(parent, launch):
    assert applicable(_spec("num_speculative_tokens", 3, parent), _ctx(**launch)) == (True, "")


def test_launch_args_from_a_command_line_compare_as_numbers():
    spec = _spec("dcp_comm_backend", "a2a", {"decode_context_parallel_size": {"min": 2}})
    assert applicable(spec, _ctx(decode_context_parallel_size="8"))[0]
    assert not applicable(spec, _ctx(decode_context_parallel_size="1"))[0]


def test_zero_is_off_however_it_is_spelled():
    spec = _spec("num_speculative_tokens", 3, {"num_speculative_tokens": True})
    for zero in (0, 0.0, "0"):
        assert not applicable(spec, _ctx(num_speculative_tokens=zero))[0]


def test_an_unread_parent_never_rejects():
    spec = _spec("num_speculative_tokens", 3, {"speculative_method": True})
    assert applicable(spec, _ctx())[0]
    assert applicable(spec, GateContext(workload="vllm-decode"))[0]


def test_a_malformed_parent_condition_raises_even_without_launch_args():
    spec = _spec("dcp_comm_backend", "a2a", {"decode_context_parallel_size": {"over": 1}})
    with pytest.raises(ValueError, match="parent"):
        applicable(spec, GateContext(workload="vllm-decode"))


@pytest.mark.parametrize("value, launch", [
    (8192, 8192), (8192, "8192"), (8192, 8192.0),
    ("on", True), (True, "true"), ("off", False), ("FlashInfer", "flashinfer"),
])
def test_the_launch_value_is_a_no_op(value, launch):
    ok, reason = applicable(_spec("knob", value), _ctx(knob=launch))
    assert not ok and reason.startswith("no-op")


@pytest.mark.parametrize("value, launch", [(16384, 8192), ("on", False), ("auto", "flashinfer")])
def test_a_different_value_is_kept(value, launch):
    assert applicable(_spec("knob", value), _ctx(knob=launch))[0]


@pytest.mark.parametrize("value, launch", [(0, False), (1, True), (False, 0), (True, "1"),
                                           ("on", 1)])
def test_a_switch_and_its_number_are_one_setting(value, launch):
    # Every engine path gitm uses reads 1 as on and 0 as off (ENG-291).
    ok, reason = applicable(_spec("knob", value), _ctx(knob=launch))
    assert not ok and reason.startswith("no-op")


@pytest.mark.parametrize("cond, launch, kept", [
    (1, True, True),                # on is 1
    ({"in": [0, 2]}, False, True),  # off is 0
    (False, "0", True),             # "0" is off
    (2, True, False),               # on is 1, not 2
    ({"in": [0, 2]}, True, False),
])
def test_a_parent_reads_a_switch_against_a_number_as_python_does(cond, launch, kept):
    assert applicable(_spec("child", 3, {"knob": cond}), _ctx(knob=launch))[0] is kept


@pytest.mark.parametrize("launch", [0, 0.0, "0", 1, "1", 2, True, False, "on", "off",
                                    "yes", "no", "y", "n", "t", "f"])
def test_a_launch_value_is_either_on_or_off(launch):
    ctx = _ctx(knob=launch)
    on, off = _spec("child", 3, {"knob": True}), _spec("child", 3, {"knob": False})
    assert applicable(on, ctx)[0] != applicable(off, ctx)[0]


@pytest.mark.parametrize("launch, kept", [
    ("no", False), ("n", False), ("f", False), ("No", False),
    ("yes", True), ("y", True), ("t", True), ("YES", True),
])
def test_yes_and_no_read_as_the_engines_read_them(launch, kept):
    # vLLM reads yes/y/t as on and no/n/f as off; a parent switch reads the same (ENG-291).
    spec = _spec("enable_eplb", True, {"enable_expert_parallel": True})
    assert applicable(spec, _ctx(enable_expert_parallel=launch))[0] is kept


@pytest.mark.parametrize("value, launch", [(True, "yes"), (False, "no"), (True, "t"),
                                           (False, "n"), ("on", "y"), ("off", "f")])
def test_a_yes_or_no_launch_value_is_a_no_op(value, launch):
    ok, reason = applicable(_spec("knob", value), _ctx(knob=launch))
    assert not ok and reason.startswith("no-op")


def test_a_switch_against_a_minimum_is_cant_tell():
    spec = _spec("child", 3, {"decode_context_parallel_size": {"min": 2}})
    assert applicable(spec, _ctx(decode_context_parallel_size=True))[0]


def test_no_op_needs_the_arg_read():
    assert applicable(_spec("knob", 8192), _ctx(other=8192))[0]


def test_a_joint_candidate_is_a_no_op_only_when_every_knob_matches():
    joint = dict(knob="a=1,b=2", value=None, knobs={"a": 1, "b": 2})
    spec = InterventionSpec(name="joint", summary="", expected_delta_mean=0.0,
                            expected_delta_lo=0.0, expected_delta_hi=0.0, source="unit-test",
                            **joint)
    assert not applicable(spec, _ctx(a=1, b=2))[0]
    assert applicable(spec, _ctx(a=1, b=3))[0]


def test_a_relative_value_is_never_a_no_op():
    spec = _spec("max_num_seqs", 256, value_multiplier=2.0)
    assert applicable(spec, _ctx(max_num_seqs=256))[0]

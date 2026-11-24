"""The catalogue against the vLLM it drives, and against the GPUs the team runs.

Three levers named settings vLLM had removed (swap_space, preemption_mode,
max_seq_len_to_capture), so their engine could not start. The FlashInfer lever
set VLLM_ATTENTION_BACKEND, which vLLM stopped reading in 0.15, so its A/B ran
two identical engines. And the hardware lists named A100/H100 only, which the
substring gate reads as an allowlist: H200, B200 and the MI parts matched none.
"""

from __future__ import annotations

import dataclasses
import enum

import pytest

from gitm.kernels.library import load_library
from gitm.optimizer.preconditions import GateContext, applicable
from gitm.optimizer.vllm_knobs import engine_kwargs, noop_reason

LIB = {s.name: s for s in load_library(workload="vllm-decode")}

_REMOVED_FROM_VLLM = {"swap_space", "preemption_mode", "max_seq_len_to_capture",
                      "VLLM_ATTENTION_BACKEND"}


def test_no_lever_sets_a_knob_vllm_removed():
    assert {s.knob for s in LIB.values()} & _REMOVED_FROM_VLLM == set()


def test_every_lever_is_an_engine_argument_of_the_installed_vllm():
    """Only where vLLM is installed. A lever whose knob EngineArgs does not take
    is an engine build that can only fail."""
    vllm = pytest.importorskip("vllm")
    fields = {f.name for f in dataclasses.fields(vllm.EngineArgs)}
    unknown = [s.name for s in LIB.values()
               if not set(engine_kwargs({s.knob: s.value})) <= fields]
    assert unknown == []


@pytest.mark.parametrize("gpu", ["NVIDIA H200", "NVIDIA B200",
                                 "AMD Instinct MI300X", "AMD Instinct MI355X"])
@pytest.mark.parametrize("name", ["kv_cache_dtype_fp8", "tensor_parallel_size_2",
                                  "pipeline_parallel_size_2", "enable_expert_parallel"])
def test_the_teams_gpus_pass_the_hardware_gate(name, gpu):
    ok, reason = applicable(LIB[name], GateContext(workload="vllm-decode", dtype="bf16",
                                                   hardware=gpu))
    assert ok, reason


def test_flashinfer_is_offered_on_ampere_and_hopper_only():
    """FlashInfer has no ROCm backend, and Blackwell already defaults to it."""
    spec = LIB["attention_backend_flashinfer"]
    for gpu, expected in [("NVIDIA H200", True), ("NVIDIA B200", False),
                          ("NVIDIA GB300", False), ("AMD Instinct MI355X", False)]:
        ok, _ = applicable(spec, GateContext(workload="vllm-decode", dtype="bf16",
                                             hardware=gpu))
        assert ok is expected, gpu


def test_an_engine_already_on_flashinfer_makes_the_lever_a_no_op():
    """The engine keeps the backend as an enum member, the lever as its name."""
    backend = enum.Enum("AttentionBackendEnum", ["FLASH_ATTN", "FLASHINFER"])
    spec = LIB["attention_backend_flashinfer"]
    assert noop_reason(spec, {"attention_backend": backend.FLASHINFER}) is not None
    assert noop_reason(spec, {"attention_backend": backend.FLASH_ATTN}) is None

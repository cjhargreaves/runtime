"""MoE levers reach MoE models and are rejected on dense ones (ENG-168).

Jobs 32 and 98 (Kimi K2.6 / a DeepSeek-class MoE) never tried an MoE lever,
and nothing in the gate could tell an MoE model from a dense one.
"""

from __future__ import annotations

from types import SimpleNamespace

from gitm.kernels.library import load_library
from gitm.optimizer.preconditions import GateContext, applicable
from gitm.planner.context import _engine_model_facts

_MOE = ("enable_expert_parallel", "enable_eplb", "moe_backend_deep_gemm")


def _lib():
    return {s.name: s for s in load_library()}


def _ctx(is_moe):
    return GateContext(workload="vllm-decode", dtype="fp8", hardware="H200", num_gpus=8,
                       has_collective=True, has_interconnect=True, is_moe=is_moe)


def test_moe_levers_are_tagged_and_dbo_is_not():
    lib = _lib()
    assert all(lib[n].applicability.requires["is_moe"] is True for n in _MOE)
    assert "is_moe" not in (lib["enable_dbo"].applicability.requires or {})


def test_a_dense_model_rejects_the_moe_levers_and_an_moe_model_keeps_them():
    lib = _lib()
    ep = lib["enable_expert_parallel"]
    assert applicable(ep, _ctx(False)) == (False, "needs is_moe = True; it is False")
    assert applicable(ep, _ctx(True)) == (True, "")


def test_an_unread_fact_rejects_nothing():
    """Can't tell is not no: every lever that passes with an MoE model passes
    with an unknown one."""
    for spec in load_library():
        assert applicable(spec, _ctx(None))[0] == applicable(spec, _ctx(True))[0], spec.name


def test_is_moe_comes_from_vllm_then_the_hf_config():
    flag = SimpleNamespace(model_config=SimpleNamespace(is_moe=True))
    assert _engine_model_facts(flag).is_moe is True

    def engine(hf):
        return SimpleNamespace(model_config=SimpleNamespace(hf_config=hf))

    deepseek = {"num_hidden_layers": 61, "hidden_size": 7168, "n_routed_experts": 256}
    qwen3_8b = {"num_hidden_layers": 36, "hidden_size": 4096}
    wrapped = {"architectures": ["KimiK25"],
               "text_config": {"num_hidden_layers": 61, "hidden_size": 7168,
                               "n_routed_experts": 384}}
    assert _engine_model_facts(engine(deepseek)).is_moe is True
    assert _engine_model_facts(engine(qwen3_8b)).is_moe is False
    assert _engine_model_facts(engine(wrapped)).is_moe is True
    assert _engine_model_facts(engine({"unrelated": 1})).is_moe is None  # not a model config
    assert _engine_model_facts(SimpleNamespace()).is_moe is None
    assert _engine_model_facts(None).is_moe is None

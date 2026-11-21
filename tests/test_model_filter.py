"""The model filter: levers the model, checkpoint or GPU can't run are rejected (ENG-225).

The configs below are the keys the filter reads, copied from each checkpoint's
config.json on Hugging Face (2026-11-16). The winners are the hand-tuned results
in the Linear doc "Best configs on H200: Kimi K2.6, Qwen3-8B, DeepSeek V4-Flash"
that exist as library levers.
"""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from gitm.kernels.library import load_library
from gitm.kernels.spec import Applicability, InterventionSpec
from gitm.optimizer.model_facts import ModelFacts, facts_from_config
from gitm.optimizer.preconditions import GateContext, _unmet, applicable
from gitm.planner.context import _engine_launch, _engine_model_facts

KIMI_K26 = {  # wrapped: the text model sits under text_config
    "architectures": ["KimiK25ForConditionalGeneration"], "model_type": "kimi_k25",
    "dtype": "bfloat16",
    "text_config": {
        "model_type": "kimi_k2", "num_hidden_layers": 61, "hidden_size": 7168,
        "num_attention_heads": 64, "num_key_value_heads": 64, "kv_lora_rank": 512,
        "q_lora_rank": 1536, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
        "n_routed_experts": 384, "n_shared_experts": 1, "moe_intermediate_size": 2048,
        "first_k_dense_replace": 1, "intermediate_size": 18432, "vocab_size": 163840,
        "num_nextn_predict_layers": 0, "dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors", "format": "pack-quantized",
            "config_groups": {"group_0": {"targets": ["Linear"], "weights": {
                "num_bits": 4, "type": "int", "group_size": 32, "strategy": "group"}}},
            "ignore": ["re:.*self_attn.*", "re:.*shared_experts.*",
                       "re:.*mlp\\.(gate|up|gate_up|down)_proj.*", "re:.*lm_head.*"],
        },
    },
}
DEEPSEEK_V4_FLASH = {  # MLA to vLLM, but with no kv_lora_rank in the config
    "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
    "num_hidden_layers": 43, "hidden_size": 4096, "num_attention_heads": 64,
    "num_key_value_heads": 1, "head_dim": 512, "q_lora_rank": 1024, "qk_rope_head_dim": 64,
    "n_routed_experts": 256, "n_shared_experts": 1, "moe_intermediate_size": 2048,
    "vocab_size": 129280, "sliding_window": 128, "num_nextn_predict_layers": 1,
    "torch_dtype": "bfloat16",
    "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
                            "weight_block_size": [128, 128]},
}
QWEN3_8B = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
            "num_hidden_layers": 36, "hidden_size": 4096, "num_attention_heads": 32,
            "num_key_value_heads": 8, "head_dim": 128, "intermediate_size": 12288,
            "vocab_size": 151936, "sliding_window": None, "use_sliding_window": False,
            "torch_dtype": "bfloat16"}
QWEN3_32B = {**QWEN3_8B, "num_hidden_layers": 64, "hidden_size": 5120,
             "num_attention_heads": 64, "intermediate_size": 25600}


def _engine(hf, *, use_mla=None, tp=None, dp=1, ep=False, gmu=0.92):
    mc = SimpleNamespace(hf_config=hf)
    if use_mla is not None:
        mc.use_mla = use_mla
    return SimpleNamespace(
        model_config=mc,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp, data_parallel_size=dp,
                                        enable_expert_parallel=ep),
        cache_config=SimpleNamespace(gpu_memory_utilization=gmu))


def _ctx(engine, **kw):
    """The gate as build_planner_context fills it, on one 8x H200 node."""
    return GateContext(workload="vllm-decode", dtype="bf16", hardware="NVIDIA H200",
                       kv_cache_len=32768, num_gpus=8, has_collective=True,
                       has_interconnect=True,
                       **{**_engine_launch(engine), **asdict(_engine_model_facts(engine)), **kw})


# The launches the hand-tuned results came from. vLLM reports use_mla for each.
KIMI = _engine(KIMI_K26, use_mla=True, tp=8)
DEEPSEEK = _engine(DEEPSEEK_V4_FLASH, use_mla=True, tp=8, ep=True)
QWEN = _engine(QWEN3_8B, use_mla=False, tp=1, dp=8)

WINNERS = {
    "kimi": (KIMI, ["max_num_batched_tokens_dynamic", "max_num_seqs_dynamic"]),
    "deepseek": (DEEPSEEK, ["enable_expert_parallel", "enable_eplb",
                            "max_num_batched_tokens_dynamic"]),
    "qwen3-8b": (QWEN, ["speculative_decode_ngram_5"]),
}


def _spec(knob="k", value=1, **requires) -> InterventionSpec:
    return InterventionSpec(name="lever", summary="test lever", knob=knob, value=value,
                            expected_delta_mean=0.0, expected_delta_lo=0.0,
                            expected_delta_hi=0.0, source="unit-test",
                            applicability=Applicability(requires=requires or None))


def _lib():
    return {s.name: s for s in load_library()}


def test_facts_read_from_the_real_configs():
    assert facts_from_config(KIMI_K26) == ModelFacts(
        is_moe=True, is_mla=True, mixed_layers=False, num_kv_heads=64, mtp_layers=0,
        weight_format="int4")
    # The config alone can't say "not MLA": engines decide MLA from model-type
    # lists of their own. DeepSeek V4 also declares sliding-window layers.
    assert facts_from_config(DEEPSEEK_V4_FLASH) == ModelFacts(
        is_moe=True, is_mla=None, mixed_layers=True, num_kv_heads=1, mtp_layers=1,
        weight_format="fp8")
    assert facts_from_config(QWEN3_8B) == ModelFacts(
        is_moe=False, is_mla=None, mixed_layers=False, num_kv_heads=8, mtp_layers=None,
        weight_format="bf16")


def test_attention_kinds_come_from_the_engine():
    assert _ctx(KIMI).attention_kinds == {"mla"}
    assert _ctx(QWEN).attention_kinds == {"mha"}
    # MLA with sliding-window layers: which kernel those layers run is the
    # engine's call per layer kind, so it's can't tell.
    assert _ctx(DEEPSEEK).attention_kinds is None
    # No engine report (SGLang today): can't tell.
    assert _ctx(_engine(QWEN3_8B, tp=1)).attention_kinds is None


@pytest.mark.parametrize("quant, fmt", [
    ({"quant_method": "awq", "bits": 4}, "int4"),
    ({"quant_method": "gptq", "bits": 8}, "int8"),
    ({"quant_method": "compressed-tensors", "config_groups": {
        "g": {"weights": {"type": "float", "num_bits": 8}}}}, "fp8"),
    # Two formats: which one the experts use isn't written down.
    ({"quant_method": "compressed-tensors", "config_groups": {
        "a": {"weights": {"type": "int", "num_bits": 4}},
        "b": {"weights": {"type": "float", "num_bits": 8}}}}, None),
    ({"quant_method": "mxfp4"}, "mxfp4"),
    ("not a mapping", None),
    # A method this file doesn't read is can't tell, not its own name: fbgemm_fp8
    # and modelopt checkpoints hold fp8 weights, and "fbgemm_fp8" is not "fp8".
    ({"quant_method": "fbgemm_fp8"}, None),
    ({"quant_method": "modelopt", "quant_algo": "FP8"}, None),
    ({"quant_method": "bitsandbytes", "load_in_4bit": True}, None),
    ({"quant_method": "compressed-tensors", "config_groups": ["not", "a", "mapping"]}, None),
])
def test_weight_format(quant, fmt):
    assert facts_from_config({**QWEN3_8B, "quantization_config": quant}).weight_format == fmt


def test_an_unread_quant_method_keeps_deepgemm():
    # DeepGEMM needs fp8 experts. A method the filter can't read must not reject it.
    cfg = {**DEEPSEEK_V4_FLASH, "quantization_config": {"quant_method": "fbgemm_fp8"}}
    ctx = _ctx(_engine(cfg, use_mla=True, tp=8, ep=True))
    assert ctx.weight_format is None
    assert applicable(_lib()["moe_backend_deep_gemm"], ctx) == (True, "")


def test_an_unreadable_config_gives_no_facts():
    assert facts_from_config({"unrelated": 1}) == ModelFacts()


@pytest.mark.parametrize("model", sorted(WINNERS))
def test_every_hand_tuned_winner_survives(model):
    engine, winners = WINNERS[model]
    lib = _lib()
    for name in winners:
        assert applicable(lib[name], _ctx(engine)) == (True, ""), name


def test_what_k26_rejects_and_why():
    lib, ctx = _lib(), _ctx(KIMI)
    assert applicable(lib["attention_backend_flashinfer"], ctx) == (
        False, "needs attention_kinds has mha; it is ['mla']")
    assert applicable(lib["moe_backend_deep_gemm"], ctx) == (
        False, "needs weight_format in ['fp8']; it is int4")


def test_deepseek_v4_keeps_deepgemm_and_flashinfer():
    # FlashInfer ran on DeepSeek V4 and won goodput (job 500).
    lib, ctx = _lib(), _ctx(DEEPSEEK)
    assert applicable(lib["moe_backend_deep_gemm"], ctx) == (True, "")
    assert applicable(lib["attention_backend_flashinfer"], ctx) == (True, "")


@pytest.mark.parametrize("requires, engine, ok", [
    ({"mtp_layers": {"min": 1}}, KIMI, False),            # K2.6 ships no MTP layers
    ({"mtp_layers": {"min": 1}}, DEEPSEEK, True),
    ({"weight_format": {"in": ["int4", "int8"]}}, KIMI, True),
    ({"attention_kinds": {"has": "mla"}}, QWEN, False),
    ({"tensor_parallel_size": {"min": 2}}, QWEN, False),
    ({"is_moe": True}, QWEN, False),
    ({"is_moe": True, "tensor_parallel_size": {"min": 2}}, DEEPSEEK, True),
])
def test_requires_conditions(requires, engine, ok):
    assert applicable(_spec(**requires), _ctx(engine))[0] is ok


def test_requires_names_only_known_facts_and_conditions():
    blind = GateContext(workload="vllm-decode")
    for spec in load_library():  # raises on a typo in library.yaml
        for name, cond in (spec.applicability.requires or {}).items():
            _unmet(name, cond, blind)
    with pytest.raises(ValueError, match="unknown fact"):
        _unmet("is_moee", True, blind)
    for ctx in (blind, _ctx(QWEN)):  # a typo raises whether or not the fact was read
        with pytest.raises(ValueError, match="unknown condition"):
            _unmet("is_moe", {"max": 1}, ctx)


def test_custom_all_reduce_needs_tensor_parallel():
    lever = _lib()["disable_custom_all_reduce"]
    assert applicable(lever, _ctx(QWEN)) == (False, "needs tensor_parallel_size min 2; it is 1")
    assert applicable(lever, _ctx(KIMI))[0]


def test_an_unread_fact_never_turns_a_pass_into_a_reject():
    """Can't tell is not no: anything a model's facts accept, unread facts accept too."""
    blind = GateContext(workload="vllm-decode", dtype="bf16", hardware="NVIDIA H200",
                        kv_cache_len=32768, num_gpus=8, has_collective=True,
                        has_interconnect=True)
    for engine, _ in WINNERS.values():
        ctx = _ctx(engine)
        for spec in load_library():
            if applicable(spec, ctx)[0]:
                assert applicable(spec, blind)[0], spec.name


def test_planner_context_reads_the_launch(monkeypatch):
    import gitm.planner.context as pc

    monkeypatch.setattr(pc, "_query_nvml", lambda: ("NVIDIA H200", 8))
    monkeypatch.delenv("GITM_GPU_SKU", raising=False)
    gate = pc.build_planner_context(_engine(QWEN3_32B, use_mla=False, tp=8)).gate
    assert gate.tensor_parallel_size == 8 and gate.attention_kinds == {"mha"}

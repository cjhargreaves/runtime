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
from gitm.optimizer.model_facts import (
    LINEAR_LAYER_FIELDS,
    LINEAR_LAYER_NAMES,
    ModelFacts,
    facts_from_config,
    mla_on_sglang,
)
from gitm.optimizer.preconditions import GateContext, _unmet, applicable
from gitm.planner.context import (
    _engine_launch,
    _engine_model_facts,
    _engine_weights_per_rank,
)
from gitm.planner.model_catalogue import load_spec
from gitm.planner.registry import weights_per_rank
from gitm.planner.roofline import ShardingConfig

KIMI_K26 = {  # wrapped: the text model sits under text_config
    "architectures": ["KimiK25ForConditionalGeneration"], "model_type": "kimi_k25",
    "dtype": "bfloat16",
    "text_config": {
        "model_type": "kimi_k2", "num_hidden_layers": 61, "hidden_size": 7168,
        "num_attention_heads": 64, "num_key_value_heads": 64, "kv_lora_rank": 512,
        "q_lora_rank": 1536, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
        "n_routed_experts": 384, "num_experts_per_tok": 8, "n_shared_experts": 1,
        "moe_intermediate_size": 2048,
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
QWEN38_27B = {  # hybrid: 48 linear-attention and 16 full-attention layers; wrapped
    "architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
    "text_config": {
        "model_type": "qwen3_5_text", "num_hidden_layers": 64, "hidden_size": 5120,
        "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
        "linear_num_key_heads": 16, "linear_num_value_heads": 48,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4, "mtp_num_hidden_layers": 1, "dtype": "bfloat16",
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 16}}
QWEN3_32B = {**QWEN3_8B, "num_hidden_layers": 64, "hidden_size": 5120,
             "num_attention_heads": 64, "intermediate_size": 25600}


def _engine(hf, *, use_mla=None, tp=None, dp=1, pp=1, ep=False, gmu=0.92, dtype=None):
    mc = SimpleNamespace(hf_config=hf, dtype=dtype)
    if use_mla is not None:
        mc.use_mla = use_mla
    return SimpleNamespace(
        model_config=mc,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp, data_parallel_size=dp,
                                        pipeline_parallel_size=pp, enable_expert_parallel=ep),
        cache_config=SimpleNamespace(gpu_memory_utilization=gmu))


def _ctx(engine, **kw):
    """The gate as build_planner_context fills it, on one 8x H200 node."""
    return GateContext(workload="vllm-decode", dtype="bf16", hardware="NVIDIA H200",
                       kv_cache_len=32768, num_gpus=8, has_collective=True,
                       has_interconnect=True,
                       **{"weights_per_rank": _engine_weights_per_rank(engine),
                          **_engine_launch(engine), **asdict(_engine_model_facts(engine)), **kw})


# The launches the hand-tuned results came from. vLLM reports use_mla for each.
KIMI = _engine(KIMI_K26, use_mla=True, tp=8)
DEEPSEEK = _engine(DEEPSEEK_V4_FLASH, use_mla=True, tp=8, ep=True)
QWEN = _engine(QWEN3_8B, use_mla=False, tp=1, dp=8)
H200 = 141e9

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
        is_moe=True, is_mla=True, mixed_layers=False, linear_layers=False,
        num_kv_heads=64, mtp_layers=0,
        weight_format="int4")
    # The config alone can't say "not MLA": engines decide MLA from model-type
    # lists of their own. DeepSeek V4 also declares sliding-window layers.
    assert facts_from_config(DEEPSEEK_V4_FLASH) == ModelFacts(
        is_moe=True, is_mla=None, mixed_layers=True, linear_layers=False,
        num_kv_heads=1, mtp_layers=1,
        weight_format="fp8")
    assert facts_from_config(QWEN3_8B) == ModelFacts(
        is_moe=False, is_mla=None, mixed_layers=False, linear_layers=False,
        num_kv_heads=8, mtp_layers=None,
        weight_format="bf16")


def test_a_hybrid_model_declares_its_linear_layers():
    f = facts_from_config(QWEN38_27B)
    assert f.linear_layers is True and f.mixed_layers is True
    assert (f.is_moe, f.num_kv_heads, f.mtp_layers) == (False, 4, 1)
    # Sparse and sliding-window layers are still softmax attention.
    sparse = {**QWEN3_8B, "layer_types": ["deepseek_sparse_attention", "full_attention"]}
    assert facts_from_config(sparse).linear_layers is False
    assert facts_from_config(DEEPSEEK_V4_FLASH).linear_layers is False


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
        assert applicable(lib[name], _ctx(engine, hbm_bytes=H200)) == (True, ""), name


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


def test_per_rank_weights_use_the_planner_model():
    # The catalogue's K2.6 entry prices INT4 experts; published checkpoint 595 GB.
    k26 = load_spec("kimi-k2.6")
    assert 590e9 < weights_per_rank(k26, ShardingConfig()) < 600e9
    assert weights_per_rank(k26, ShardingConfig(tp=8)) < weights_per_rank(k26, ShardingConfig(tp=2))
    assert _engine_weights_per_rank(QWEN)(1, 1, 1) == pytest.approx(16.4e9, rel=0.01)


def test_unquantized_weights_are_priced_at_the_launch_dtype():
    fp32 = {**QWEN3_8B, "torch_dtype": "float32"}
    assert _engine_weights_per_rank(_engine(fp32))(1, 1, 1) == pytest.approx(32.8e9, rel=0.01)
    served_bf16 = _engine(fp32, dtype="torch.bfloat16")  # --dtype bfloat16
    assert _engine_weights_per_rank(served_bf16)(1, 1, 1) == pytest.approx(16.4e9, rel=0.01)
    # A quantized checkpoint's weights keep their format whatever --dtype says.
    k26 = _engine(KIMI_K26, use_mla=True, tp=8, dtype="torch.float32")
    assert _engine_weights_per_rank(k26)(8, 1, 1) == _engine_weights_per_rank(KIMI)(8, 1, 1)


def test_a_layout_lever_needs_the_weights_to_fit():
    tp2 = _lib()["tensor_parallel_size_2"]
    k26 = load_spec("kimi-k2.6")
    kimi = _ctx(KIMI, hbm_bytes=H200,
                weights_per_rank=lambda tp, ep, dp: weights_per_rank(k26, ShardingConfig(tp, ep, dp)))
    assert applicable(tp2, kimi)[1].startswith("weights don't fit at tensor_parallel_size=2")
    qwen32 = _engine(QWEN3_32B, use_mla=False, tp=8)
    assert applicable(tp2, _ctx(qwen32, hbm_bytes=H200)) == (True, "")
    # Any input unread: can't tell.
    assert applicable(tp2, _ctx(qwen32))[0]                                   # no NVML
    assert applicable(tp2, _ctx(_engine(QWEN3_32B, tp=8, gmu=None), hbm_bytes=H200))[0]
    # PP isn't in the planner's sharding model: a pipelined launch is can't tell.
    kimi_pp2 = _ctx(_engine(KIMI_K26, use_mla=True, tp=8, pp=2), hbm_bytes=H200,
                    weights_per_rank=kimi.weights_per_rank)
    assert applicable(tp2, kimi_pp2)[0]


def test_a_launch_the_planner_says_cant_fit_is_cant_tell():
    """K2.6 from its config.json: the planner reads compressed-tensors INT4 as bf16
    and prices the running TP 8 launch at ~259 GB per GPU. The launch runs, so the
    model is wrong for this checkpoint, and expert parallelism must not be rejected."""
    assert _ctx(KIMI).weights_per_rank(8, 1, 1) > 0.92 * H200
    assert applicable(_lib()["enable_expert_parallel"], _ctx(KIMI, hbm_bytes=H200)) == (True, "")


def test_an_unread_fact_never_turns_a_pass_into_a_reject():
    """Can't tell is not no: anything a model's facts accept, unread facts accept too."""
    blind = GateContext(workload="vllm-decode", dtype="bf16", hardware="NVIDIA H200",
                        kv_cache_len=32768, num_gpus=8, has_collective=True,
                        has_interconnect=True)
    for engine, _ in WINNERS.values():
        ctx = _ctx(engine, hbm_bytes=H200)
        for spec in load_library():
            if applicable(spec, ctx)[0]:
                assert applicable(spec, blind)[0], spec.name


def test_planner_context_reads_the_launch_and_per_gpu_memory(monkeypatch):
    import gitm.planner.context as pc

    monkeypatch.setattr(pc, "_query_nvml", lambda: ("NVIDIA H200", 8))
    monkeypatch.setattr(pc, "_query_nvml_memory", lambda n=1: H200)
    monkeypatch.delenv("GITM_GPU_SKU", raising=False)
    gate = pc.build_planner_context(_engine(QWEN3_32B, use_mla=False, tp=8)).gate
    assert (gate.hbm_bytes, gate.tensor_parallel_size, gate.gpu_memory_utilization) == (H200, 8, 0.92)
    assert gate.weights_per_rank(2, 1, 1) == pytest.approx(32.8e9, rel=0.01)


def test_the_budget_is_the_smallest_of_the_runs_gpus(monkeypatch):
    import gitm.planner.context as pc
    import gitm.workloads as wl

    asked = {}

    def infos(kwargs):
        asked.update(kwargs)
        return [SimpleNamespace(total=t) for t in (141e9, 80e9)[: kwargs["tensor_parallel_size"]]]

    monkeypatch.setattr(wl, "_nvml_memory_infos", infos)
    assert pc._query_nvml_memory(2) == 80e9
    assert asked == {"tensor_parallel_size": 2}
    assert pc._query_nvml_memory() == 141e9
    monkeypatch.setattr(wl, "_nvml_memory_infos", lambda kwargs: [])
    assert pc._query_nvml_memory(8) is None


def test_mla_on_sglang_is_sglangs_architecture_rule():
    assert mla_on_sglang(QWEN3_8B) is False
    assert mla_on_sglang(KIMI_K26) is True
    # DeepSeek V4 is MLA to vLLM, MHA to SGLang 0.5.23.
    assert mla_on_sglang(DEEPSEEK_V4_FLASH) is False
    # Latent attention SGLang 0.5.23 doesn't list: a newer build may; can't tell.
    assert mla_on_sglang({"architectures": ["NewLatentForCausalLM"], "kv_lora_rank": 512}) is None
    # Pixtral is MLA only when its text model carries kv_lora_rank.
    pixtral = {"architectures": ["PixtralForConditionalGeneration"]}
    assert mla_on_sglang(pixtral) is False
    assert mla_on_sglang({**pixtral, "text_config": {"kv_lora_rank": 512}}) is True
    # DeepSeek VL2 keeps use_mla under language_config, which SGLang reads as its text config.
    vl2 = {"architectures": ["DeepseekVL2ForCausalLM"]}
    assert mla_on_sglang(vl2) is True
    assert mla_on_sglang({**vl2, "language_config": {"use_mla": False}}) is False
    assert mla_on_sglang({"unrelated": 1}) is None
def test_the_linear_layer_markers_match_the_schedulers():
    from gitm.scheduler import loop

    assert LINEAR_LAYER_FIELDS == loop._LINEAR_LAYER_FIELDS
    assert LINEAR_LAYER_NAMES == loop._LINEAR_LAYER_NAMES

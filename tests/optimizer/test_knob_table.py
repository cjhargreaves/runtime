"""Knob table (gitm.optimizer.knob_table, ENG-231) through the model filter, on real configs."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from gitm.optimizer.knob_table import (
    ENGINES,
    STAGES,
    candidates,
    defaults,
    load_table,
    to_concept,
)
from gitm.optimizer.model_facts import facts_from_config
from gitm.optimizer.preconditions import GateContext, applicable

from .test_model_filter import (
    DEEPSEEK_V4_FLASH,
    H200,
    KIMI_K26,
    QWEN3_8B,
    QWEN3_32B,
    QWEN38_27B,
    _ctx,
    _engine,
)


def _kept(engine, ctx):
    return {c.name for c in candidates(engine) if applicable(c.spec(), ctx)[0]}


def _sglang_ctx(hf, tp, gpus=8):
    """SGLang has no engine report yet: facts from config.json only (ENG-225)."""
    return GateContext(workload="sglang-decode", dtype="bf16", hardware="NVIDIA H200",
                       num_gpus=gpus, has_collective=gpus > 1, has_interconnect=gpus > 1,
                       tensor_parallel_size=tp, **asdict(facts_from_config(hf)))


def test_every_stage_has_a_row():
    assert {row["stage"] for row in load_table()} == set(STAGES)


ROW = "{concept: x, stage: scheduler, lossless: true, sglang: null, vllm: --x, values: [1]}"


@pytest.mark.parametrize("bad,match", [
    (ROW.replace("scheduler", "compile"), "stage"),
    (ROW.replace("lossless: true", "lossless: maybe"), "lossless"),
    (ROW.replace("values: [1]", "values: [1], restart: live"), "restart"),
    (ROW.replace("sglang: null, ", ""), "flag"),
    (ROW.replace("values: [1]", "values: []"), "no values"),
    (ROW.replace("values: [1]", "values: [{sglang: y}]"), "bad value"),
    (ROW.replace("values: [1]", "values: [1], typo: 1"), "unknown keys"),
    (ROW + "\n- " + ROW, "repeated"),
])
def test_a_malformed_row_raises(tmp_path, bad, match):
    f = tmp_path / "t.yaml"
    f.write_text("knobs:\n- " + bad + "\n")
    with pytest.raises(ValueError, match=match):
        load_table(str(f))


@pytest.mark.parametrize("hf,use_mla,tp", [(KIMI_K26, True, 8), (DEEPSEEK_V4_FLASH, True, 8),
                                           (QWEN3_8B, False, 1), (QWEN3_32B, False, 2)])
@pytest.mark.parametrize("engine", ENGINES)
def test_every_tag_names_a_known_fact(hf, use_mla, tp, engine):
    # applicable() raises on an unknown fact or condition, even where the fact wasn't read.
    ctx = replace(_ctx(_engine(hf, use_mla=use_mla, tp=tp), launch_args={}),
                  workload=f"{engine}-decode")
    for c in candidates(engine):
        applicable(c.spec(), ctx)


HAND_TUNED = {  # (launch, launch args, table candidates that won there)
    "kimi": (_engine(KIMI_K26, use_mla=True, tp=8), {"tensor_parallel_size": 8},
             ["decode_context_parallel_size=8", "max_num_batched_tokens=32768",
              "moe_backend=humming"]),
    "deepseek": (_engine(DEEPSEEK_V4_FLASH, use_mla=True, tp=8, ep=True),
                 {"tensor_parallel_size": 8, "enable_expert_parallel": True},
                 ["enable_eplb=True", "all2all_backend=deepep_low_latency",
                  "max_num_batched_tokens=32768", "attention_backend=FLASHINFER"]),
    "deepseek-stock": (_engine(DEEPSEEK_V4_FLASH, use_mla=True, tp=8),
                       {"tensor_parallel_size": 8}, ["enable_expert_parallel=True"]),
    "qwen3-8b": (_engine(QWEN3_8B, use_mla=False, tp=1), {"tensor_parallel_size": 1},
                 ["speculative_method=ngram", "data_parallel_size=8"]),
}


@pytest.mark.parametrize("model", sorted(HAND_TUNED))
def test_every_hand_tuned_winner_survives_the_filter(model):
    engine, args, winners = HAND_TUNED[model]
    kept = _kept("vllm", _ctx(engine, hbm_bytes=H200, launch_args=args))
    assert set(winners) <= kept, set(winners) - kept


def test_k26_rejects_fp8_and_mha_kernels_with_reasons():
    ctx = _ctx(_engine(KIMI_K26, use_mla=True, tp=8), launch_args={})
    why = {c.name: applicable(c.spec(), ctx)[1] for c in candidates("vllm")}
    assert "weight_format" in why["moe_backend=deep_gemm"]
    assert "attention_kinds" in why["attention_backend=FLASHINFER"]
    assert why["attention_backend=FLASHMLA"] == ""


def test_qwen3_on_sglang_has_a_candidate_in_every_stage():
    for hf, tp in ((QWEN3_8B, 1), (QWEN3_32B, 2)):
        ctx = _sglang_ctx(hf, tp)
        stages = {c.stage for c in candidates("sglang") if applicable(c.spec(), ctx)[0]}
        assert stages == set(STAGES), (hf["num_hidden_layers"], stages)


def test_a_child_knob_needs_its_parent_in_the_launch():
    # Unset is said outright; an arg left out of launch_args is can't tell.
    ctx = _ctx(_engine(QWEN3_8B, use_mla=False, tp=1),
               launch_args={"tensor_parallel_size": 1, "speculative_method": None})
    assert "num_speculative_tokens=5" not in _kept("vllm", ctx)
    ctx = _ctx(_engine(QWEN3_8B, use_mla=False, tp=1),
               launch_args={"tensor_parallel_size": 1, "speculative_method": "ngram"})
    assert "num_speculative_tokens=5" in _kept("vllm", ctx)


def test_engine_spellings_and_values_an_engine_lacks():
    sg = {c.name: c for c in candidates("sglang")}
    assert sg["attention_backend=FLASH_ATTN"].engine_value == "fa3"
    assert sg["max_num_batched_tokens=4096"].flag == "--chunked-prefill-size"
    assert "attention_backend=FLASH_ATTN_MLA" not in sg
    assert "speculative_method=suffix" not in sg
    assert "prefix_cache_eviction=tlru" not in sg  # needs a second flag
    assert sg["dcp_q_replicate=False"].engine_value is False
    assert "block_verification=block" not in sg
    vl = {c.name for c in candidates("vllm")}
    assert "max_num_active_seqs=64" in vl and "max_num_active_seqs=64" not in sg
    assert "mixed_chunk=True" in sg and "mixed_chunk=True" not in vl


def test_speculation_launches_with_its_token_count():
    sg = {c.name: c for c in candidates("sglang")}
    assert sg["speculative_method=ngram"].with_args == {"num_speculative_tokens": 5}
    mtp = sg["speculative_method=mtp"]
    assert (mtp.flag, mtp.engine_value) == ("--speculative-algorithm", "EAGLE")
    assert mtp.with_args == {"speculative_num_steps": 3, "speculative_eagle_topk": 1,
                             "num_speculative_tokens": 4}
    vl = {c.name: c for c in candidates("vllm")}
    assert vl["speculative_method=mtp"].with_args == {"num_speculative_tokens": 1}


def test_a_candidates_companions_have_flags_of_their_own():
    # The search launches a companion by the flag on that concept's own candidates.
    for engine in ENGINES:
        cands = candidates(engine)
        flags = {c.concept for c in cands}
        for c in cands:
            assert set(c.with_args or {}) <= flags, c.name


def test_state_pool_rows_are_for_hybrid_models_on_sglang():
    rows = {"state_memory_ratio=2.0", "state_cache_slots=320",
            "state_cache_strategy=extra_buffer_lazy"}
    assert rows <= _kept("sglang", _sglang_ctx(QWEN38_27B, 1, gpus=1))
    assert not rows & _kept("sglang", _sglang_ctx(QWEN3_8B, 1, gpus=1))
    assert not rows & {c.name for c in candidates("vllm")}
    ctx = _sglang_ctx(QWEN3_8B, 1, gpus=1)
    why = {c.name: applicable(c.spec(), ctx)[1] for c in candidates("sglang")}
    assert "linear_layers" in why["state_memory_ratio=2.0"]


def test_mtp_needs_the_checkpoints_own_head():
    assert "speculative_method=mtp" in _kept("sglang", _sglang_ctx(QWEN38_27B, 1, gpus=1))
    no_head = {**QWEN38_27B, "text_config": {**QWEN38_27B["text_config"],
                                             "mtp_num_hidden_layers": 0}}
    assert "speculative_method=mtp" not in _kept("sglang", _sglang_ctx(no_head, 1, gpus=1))


def test_a_companion_setting_counts_toward_the_no_op_check():
    # The launch already runs n-gram, with 3 draft tokens: n-gram with 5 is a change.
    def kept(tokens):
        ctx = _ctx(_engine(QWEN3_8B, use_mla=False, tp=1),
                   launch_args={"tensor_parallel_size": 1, "speculative_method": "ngram",
                                "num_speculative_tokens": tokens})
        return "speculative_method=ngram" in _kept("vllm", ctx)
    assert kept(3)
    assert not kept(5)


def test_to_concept_reads_engine_spellings_back():
    assert to_concept("sglang", {"attention_backend": "fa3", "speculative_method": "NGRAM",
                                 "max_num_seqs": 256}) == {
        "attention_backend": "FLASH_ATTN", "speculative_method": "ngram", "max_num_seqs": 256}
    assert to_concept("sglang", {"speculative_method": "EAGLE"}) == {"speculative_method": "mtp"}
    # SGLang's triton attention is both TRITON_ATTN and TRITON_MLA: can't tell.
    assert to_concept("sglang", {"attention_backend": "triton"}) == {"attention_backend": None}


def test_an_unknown_engine_raises():
    with pytest.raises(ValueError, match="engine"):
        candidates("tgi")


@pytest.mark.parametrize("engine", ENGINES)
def test_defaults_match_their_rows_and_some_value_changes_them(engine):
    # A bool default on a numeric grid reads as "no launch value"; a row whose every value
    # is the default only ever plans no-ops.
    by_concept = {}
    for c in candidates(engine):
        by_concept.setdefault(c.concept, []).append(c.value)
    for concept, default in defaults(engine).items():
        vals = by_concept.get(concept)
        if vals is None:
            continue
        assert isinstance(default, bool) == all(isinstance(v, bool) for v in vals), concept
        assert any(v != default for v in vals), concept

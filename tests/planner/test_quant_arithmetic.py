"""Bytes-per-parameter, execution format and ridge arithmetic.

Each test derives its expected value from the format's definition or the
checkpoint's own tensor shapes, not from a number the planner printed. Two design
notes are reproduced at the bottom (the Kimi K2.6 NVFP4 case and GLM-5.2), and
where a note was wrong the test pins the correction and names the evidence.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from gitm.planner.context import hardware_spec_for, peak_for_sku
from gitm.planner.glm_graph import (
    kv_bytes_per_token,
    kv_entry_bytes,
    memory_fit,
    model_weight_bytes,
    moe_routed_cost,
    moe_routed_knee,
    predict_glm_graph,
)
from gitm.planner.model_catalogue import load_spec
from gitm.planner.roofline import (
    QUANT_FORMATS,
    BatchConfig,
    HardwareSpec,
    ShardingConfig,
    UnsupportedExecution,
    critical_rows,
    distinct_experts,
    expert_pad_factor,
    kv_elem_bytes,
    linear_traffic,
    resolve_execution,
    ridge,
    roofline,
    weight_bytes,
)


def _hw(sku: str) -> HardwareSpec:
    return hardware_spec_for(peak_for_sku(sku))


H200, B200, MI355X = _hw("H200"), _hw("B200"), _hw("MI355X")
BASELINE = BatchConfig(batch=32, kv_cache_len=8192)


# ── storage: bytes per stored weight ─────────────────────────────────────────


def test_nvfp4_bytes_follow_the_k26_shard_headers():
    """gate_proj.weight U8 [2048, 3584] + weight_scale F8_E4M3 [2048, 448] store a
    2048 x 7168 matrix. Two e2m1 per byte, one e4m3 scale per 16 along K."""
    rows, k = 2048, 7168
    payload = rows * (k // 2)
    scales = rows * (k // 16)
    assert (payload, scales) == (2048 * 3584, 2048 * 448)
    assert weight_bytes("nvfp4") == (payload + scales) / (rows * k) == 0.5625


@pytest.mark.parametrize(
    ("name", "bits", "block", "scale_b"),
    [
        ("nvfp4", 4, 16, 1),        # e4m3 per 16
        ("mxfp4", 4, 32, 1),        # e8m0 per 32 (OCP MX)
        ("mxfp8", 8, 32, 1),        # e8m0 per 32 (OCP MX)
        ("int4_g32", 4, 32, 2),     # bf16 per 32 (compressed-tensors)
        ("fp8_block128", 8, 16384, 4),  # fp32 per 128x128
    ],
)
def test_format_bytes_are_payload_plus_block_scale(name, bits, block, scale_b):
    f = QUANT_FORMATS[name]
    assert f.bytes_per_elem == bits / 8 + scale_b / block
    assert f.scale_overhead == pytest.approx((scale_b / block) / (bits / 8 + scale_b / block))


def test_scale_overhead_ranks_the_4bit_formats():
    """NVFP4 and INT4 g32 spend twice MXFP4's scale bytes: 1/9 of the stream vs 1/17."""
    assert QUANT_FORMATS["nvfp4"].scale_overhead == pytest.approx(1 / 9)
    assert QUANT_FORMATS["int4_g32"].scale_overhead == pytest.approx(1 / 9)
    assert QUANT_FORMATS["mxfp4"].scale_overhead == pytest.approx(1 / 17)


def test_nvfp4_and_int4_g32_store_identical_bytes():
    """Why K2.6-NVFP4 and the INT4 K2.5/K2.6 base both weigh 595 GB: a 1-byte scale
    per 16 and a 2-byte scale per 32 cost the same per weight."""
    assert weight_bytes("nvfp4") == weight_bytes("int4") == 0.5625


def test_legacy_labels_keep_their_byte_cost():
    """Every label the catalogue already used prices exactly as before the table."""
    assert weight_bytes("fp8") == 1.0 + 4.0 / (128 * 128)
    assert weight_bytes("int4") == 0.5 + 2.0 / 32
    assert weight_bytes("mxfp4") == weight_bytes("fp4") == 0.5 + 1.0 / 32
    assert weight_bytes("bf16") == weight_bytes("fp16") == 2.0
    assert weight_bytes("fp32") == 4.0
    assert weight_bytes("no-such-dtype") == 2.0


# ── the cache is not a weight ────────────────────────────────────────────────


def test_fp8_kv_is_one_byte_not_the_weight_constant():
    """vLLM kv_cache.py:88-91 accepts only a per-tensor k_scale/v_scale, so an fp8
    cache element is 1 byte. The weight label's 128x128 block scale does not apply."""
    assert kv_elem_bytes("fp8") == 1.0
    assert weight_bytes("fp8") > 1.0
    assert kv_elem_bytes("bf16") == 2.0


#: vLLM v0.29.0 --kv-cache-dtype values (config/cache.py:39-57) and their bytes per
#: element: every fp8 variant 1 (utils/torch_utils.py:33-54), NVFP4 head_size / 2
#: + head_size / 16 per head (:546-548). None: a scale layout the planner refuses.
_VLLM_CACHE_DTYPES = {
    "float16": 2.0, "bfloat16": 2.0,
    "fp8": 1.0, "fp8_e4m3": 1.0, "fp8_e5m2": 1.0, "fp8_inc": 1.0,
    "fp8_ds_mla": 1 + 4 / 128, "nvfp4": 0.5 + 1 / 16, "nvfp4_4over6": 0.5 + 1 / 16,
    "turboquant_k8v4": None, "turboquant_4bit_nc": None, "turboquant_k3v4_nc": None,
    "turboquant_3bit_nc": None, "int4_per_token_head": None,
    "int8_per_token_head": None, "fp8_per_token_head": None,
    "nvfp4_ds_mla": None, "ultraquant_4bit": None,  # added in v0.30.0 and v0.32.0
}


@pytest.mark.parametrize("dtype,expected", _VLLM_CACHE_DTYPES.items())
def test_every_vllm_cache_spelling_is_priced_or_refused(dtype, expected):
    """Serving configs carry vLLM's spellings verbatim. fp8_e5m2, fp8_inc and
    nvfp4_4over6 fell through to the 2 B weight fallback, and so did the
    scale-carrying layouts the planner has no format for."""
    if expected is None:
        with pytest.raises(ValueError, match="does not price"):
            kv_elem_bytes(dtype)
    else:
        assert kv_elem_bytes(dtype) == pytest.approx(expected)


#: Bytes per token of context as the planner prices them. K2.6: 61 MLA layers of
#: 512 latent + 64 RoPE dims at the cache width. V4.1: 29 latent-equivalents per
#: token, each head_dim + rope = 576 dims (512 at the cache width + 64 bf16 RoPE)
#: plus a 128-dim indexer key at the cache width. The
#: V4.1 terms are the planner's, not vLLM's: head_dim 512 already includes RoPE
#: (C17, docs/deepseek-v4.1-flash/DESIGN-NOTE.md) and vLLM stores the indexer key
#: as fp8 + an fp32 scale (132 B) whatever the cache dtype.
_K26_BPT = {16: 61 * 576 * 2, 8: 61 * 576 * 1}
_V41_BPT = {16: 29 * (512 * 2 + 64 * 2 + 128 * 2),
            8: 29 * (512 * 1 + 64 * 2 + 128 * 1)}


@pytest.mark.parametrize("dtype", ["turboquant_k8v4", "int8_per_token_head"])
def test_moe_graph_refuses_a_cache_it_cannot_price(dtype):
    from gitm.planner import moe_graph

    spec = replace(load_spec("deepseek-v4.1-flash"), kv_dtype=dtype)
    with pytest.raises(ValueError, match="does not price"):
        moe_graph.kv_bytes_per_token(spec)


@pytest.mark.parametrize("model,dtype,bpt", [
    *[("kimi-k2.6", d, _K26_BPT[16]) for d in ("bfloat16", "float16", "bf16", "fp16")],
    *[("kimi-k2.6", d, _K26_BPT[8]) for d in ("fp8", "fp8_e4m3", "fp8_e5m2")],
    *[("deepseek-v4.1-flash", d, _V41_BPT[16]) for d in ("bfloat16", "float16")],
    *[("deepseek-v4.1-flash", d, _V41_BPT[8]) for d in ("fp8", "fp8_e4m3", "fp8_e5m2")],
])
def test_plan_prices_each_vllm_cache_spelling_by_its_bytes(capsys, model, dtype, bpt):
    """Each spelling must price the bytes it names; the old check compared two
    spellings mapped to the same label, so a wrong label for both passed. K2.6's
    figure is the fit ledger's; V4.1 has no ledger, so moe_graph's is used."""
    from gitm.planner import moe_graph
    from gitm.planner.registry import main

    assert main([model, "--gpu", "H200", "--batch", "32", "--kv-len", "8192",
                 "--tp", "8", "--kv-cache-dtype", dtype, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    fit = data["memory_fit"]
    priced = (fit["kv_bytes_per_token"] if fit is not None
              else moe_graph.kv_bytes_per_token(replace(load_spec(model),
                                                        kv_dtype=data["kv_cache_dtype"])))
    assert priced == pytest.approx(bpt)


@pytest.mark.parametrize("dtype,width", [
    *[(d, 2) for d in ("bfloat16", "float16", "bf16", "fp16")],
    *[(d, 1) for d in ("fp8", "fp8_e4m3", "fp8_e5m2")],
])
def test_plan_graph_reads_the_cache_at_the_spellings_width(capsys, dtype, width):
    """The fit ledger can be right while the graph prices the catalogue's cache.
    K2.6's attention reads every cached token of every sequence once per layer:
    61 layers of 576-dim entries."""
    from gitm.planner.registry import main

    assert main(["kimi-k2.6", "--gpu", "H200", "--batch", "32", "--kv-len", "8192",
                 "--tp", "8", "--kv-cache-dtype", dtype, "--json"]) == 0
    nodes = json.loads(capsys.readouterr().out)["nodes"]
    read = sum(n["bytes"] for n in nodes if n["op"] == "attn_score_value")
    assert read == 32 * 8192 * 61 * 576 * width


def test_plan_refuses_a_cache_spelling_no_vllm_backend_accepts(capsys):
    """fp8_inc is in vLLM v0.29.0's CacheDType but in no in-tree attention
    backend's supported_kv_cache_dtypes, so no GPU run starts with it. The
    command priced it as fp8 and exited 0."""
    from gitm.planner.registry import main

    assert main(["kimi-k2.6", "--gpu", "H200", "--kv-cache-dtype", "fp8_inc"]) == 2
    out = capsys.readouterr().out
    assert out.startswith("cannot plan: --kv-cache-dtype fp8_inc is the Intel Gaudi")
    assert out.rstrip().endswith("no attention backend in vLLM v0.29.0 accepts it")


_BACKEND_NOTE = ("--kv-cache-dtype {}: priced by its bytes. Some vLLM v0.29.0 attention "
                 "backend lists this spelling, but the planner does not check that the "
                 "backend for this model and GPU does, so vLLM may refuse it")
_LABEL_NOTE = ("--kv-cache-dtype {0}: the planner's label for {1}, not a vLLM spelling; "
               "vllm serve rejects it")


@pytest.mark.parametrize("model,gpu,dtype,note", [
    ("kimi-k2.6", "H200", "fp8", _BACKEND_NOTE.format("fp8")),
    ("kimi-k2.6", "H200", "fp8_e5m2", _BACKEND_NOTE.format("fp8_e5m2")),
    ("glm-5.2", "H200", "fp8_e5m2", _BACKEND_NOTE.format("fp8_e5m2")),
    ("kimi-k2.6", "H200", "bfloat16", _BACKEND_NOTE.format("bfloat16")),
    ("kimi-k2.6", "H200", "bf16", _LABEL_NOTE.format("bf16", "bfloat16")),
    ("kimi-k2.6", "H200", "fp16", _LABEL_NOTE.format("fp16", "float16")),
])
def test_plan_says_it_did_not_check_backend_support_for_a_cache_dtype(
        capsys, model, gpu, dtype, note):
    """A priced spelling gets a note that the backend for this model and GPU is
    not checked (fp8_e5m2: of the MLA backends only AITER's, on ROCm, list it).
    The planner's own bf16 and fp16 labels get a different note. Text and JSON
    carry it; 'auto' none."""
    from gitm.planner.registry import main

    argv = [model, "--gpu", gpu, "--tp", "8"]
    assert main([*argv, "--kv-cache-dtype", dtype]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == f"  ! {note}"
    assert main([*argv, "--kv-cache-dtype", dtype, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["kv_cache_dtype_caveat"] == note
    assert main(argv) == 0
    assert "! --kv-cache-dtype" not in capsys.readouterr().out


def test_plan_sweep_prints_the_cache_dtype_note_only_when_a_row_was_priced(capsys):
    from gitm.planner.registry import main

    note = f"  ! {_BACKEND_NOTE.format('fp8_e5m2')}"
    assert main(["kimi-k2.6", "--gpu", "H200", "--tp", "8", "--sweep", "1,8",
                 "--kv-cache-dtype", "fp8_e5m2"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == note
    assert main(["kimi-k2.6", "--gpu", "H200", "--tp", "3", "--sweep", "1,2",
                 "--kv-cache-dtype", "fp8_e5m2"]) == 2
    out = capsys.readouterr().out
    assert "cannot plan" in out and "priced by its bytes" not in out


def test_plan_help_says_sparse_mla_stores_more_than_the_fp8_it_prices():
    """FLASHMLA_SPARSE turns any quantised cache into fp8_ds_mla (v0.29.0
    mla_attention.py:349-361): GLM-5.2 stores 656 B per entry where fp8 prices
    576. The help claimed families keep RoPE wider, which only 'auto' does."""
    from argparse import ArgumentParser

    from gitm.planner.registry import add_plan_arguments

    actions = add_plan_arguments(ArgumentParser())._actions
    text = " ".join(next(a.help for a in actions if a.dest == "kv_cache_dtype").split())
    spec = load_spec("glm-5.2")
    priced = kv_entry_bytes(replace(spec, kv_dtype="fp8", kv_rope_dtype="fp8"))
    stored = kv_entry_bytes(replace(spec, kv_dtype="fp8_ds_mla"))
    assert f"{stored:.0f} B per GLM-5.2 entry against the {priced:.0f} priced" in text
    assert "On Hopper, vLLM's sparse-MLA backend stores" in text
    assert "one byte per cached element, RoPE key included" in text
    assert "one-byte layout" not in text and "families keep" not in text
    assert "vLLM may still refuse it (fp8_e5m2 on a CUDA MLA model)" in text


def test_fp8_ds_mla_entry_is_656_bytes():
    """DeepSeek's sparse-MLA layout: 512 fp8 latent + one fp32 scale per 128 + 64 bf16 RoPE."""
    spec = replace(load_spec("kimi-k2.6"), kv_dtype="fp8_ds_mla", kv_rope_dtype="bf16")
    assert kv_entry_bytes(spec) == 512 * (1 + 4 / 128) + 64 * 2 == 656


# ── execution: what a stored format becomes on a SKU ─────────────────────────


def test_nvfp4_on_h200_runs_marlin_w4a16():
    """Hopper has no FP4 tensor cores and NVFP4 has no W4A8 Marlin path, so the
    MACs are bf16, the bytes are the checkpoint's, and no activation is quantised."""
    ex = resolve_execution("nvfp4", H200)
    assert (ex.backend, ex.compute_dtype) == ("marlin", "bf16")
    assert ex.streamed_bytes == ex.resident_bytes == 0.5625
    assert ex.temp_bytes == 0.0 and ex.act_format is None
    assert ex.is_upcast and "marlin_utils_fp4.py" in ex.source


def test_nvfp4_on_b200_runs_w4a4_with_activation_quant():
    ex = resolve_execution("nvfp4", B200)
    assert (ex.backend, ex.compute_dtype) == ("native", "fp4")
    assert ex.act_format is QUANT_FORMATS["nvfp4"]
    assert not ex.is_upcast


def test_mxfp4_on_blackwell_defaults_to_bf16_macs():
    """FLASHINFER_TRTLLM_MXFP4_BF16 is first in the priority list: stored fp4,
    executed bf16, on a part that has fp4 tensor cores. v0.29.0 pads hidden to
    256 and each rank's intermediate to 128 (oracle/mxfp4.py:740-742); v0.19.1
    padded both to 256."""
    ex = resolve_execution("mxfp4", B200)
    assert ex.compute_dtype == "bf16" and ex.is_upcast
    assert (ex.pad_hidden, ex.pad_inter) == (256, 128)


def test_mxfp4_forced_marlin_has_trtllm_bytes_and_padding():
    default = resolve_execution("mxfp4", B200)
    marlin = resolve_execution("mxfp4", B200, backend="marlin")
    assert default.streamed_bytes == marlin.streamed_bytes == 0.53125
    assert (marlin.pad_hidden, marlin.pad_inter) == (default.pad_hidden, default.pad_inter) == (256, 128)


def test_backend_padding_is_applied_to_each_ranks_slice():
    """Finding 2 of Jalon's review. vLLM splits intermediate across TP ranks first
    (fused_moe/layer.py:426) and pads the per-rank width afterwards (:537-538).
    Width 2,880 across 8 ranks with a 128 multiple: split-then-pad is 360 -> 384
    per rank; pad-then-split is 2,944 / 8 = 368, which the kernel pads again.
    The old order under-counted by 4% (368 / 384), and by 25% under v0.19.1's
    256 multiple. Hidden is not split."""
    trtllm = resolve_execution("mxfp4", B200)
    per_rank = expert_pad_factor(trtllm, 2880, 2880, shards=8)
    assert per_rank == pytest.approx((3072 * 384) / (2880 * 360))
    wrong_order = (3072 * (2944 / 8)) / (2880 * 360)
    assert wrong_order / per_rank == pytest.approx(368 / 384)
    marlin = resolve_execution("mxfp4", H200, backend="marlin")
    assert expert_pad_factor(marlin, 2880, 2880, shards=8) == pytest.approx((3072 * 384) / (2880 * 360))
    # Unsharded, hidden and intermediate pad to their own multiples.
    assert expert_pad_factor(trtllm, 2880, 2880) == pytest.approx((3072 * 2944) / 2880**2)
    # Kimi and GLM are exact multiples per rank at TP8, so nothing moves there.
    assert expert_pad_factor(trtllm, 7168, 2048, shards=8) == 1.0
    assert expert_pad_factor(marlin, 7168, 2048, shards=8) == 1.0
    assert expert_pad_factor(trtllm, 6144, 2048, shards=8) == 1.0


@pytest.mark.parametrize("sharding,held_inter,padded_inter,expert_share", [
    (ShardingConfig(tp=1), 2880, 2944, 1.0),
    (ShardingConfig(tp=8), 360, 384, 1.0),
    (ShardingConfig(tp=8, ep=8), 2880, 2944, 1 / 8),
], ids=["tp1", "tp8", "tp8-ep8"])
def test_padded_expert_bytes_flow_through_the_graph_per_rank(sharding, held_inter,
                                                             padded_inter, expert_share):
    """TRT-LLM pads hidden to 256 and each rank's intermediate to 128: a 2,880 x
    360 slice becomes 3,072 x 384, a whole expert under EP 3,072 x 2,944. Padding
    is isolated against 'fp4' experts, which have MXFP4's bytes and no backend
    rule. The old bound, r8 / r1 > 0.15, never ran EP."""
    spec = replace(load_spec("kimi-k2.6"), hidden=2880, moe_intermediate_size=2880)
    unpadded = resolve_execution("fp4", B200)
    assert (unpadded.pad_hidden, unpadded.pad_inter, unpadded.bytes_per_use) == (1, 1, 0.53125)

    def routed_bytes(dtype):
        g = predict_glm_graph(replace(spec, expert_dtype=dtype), B200, BASELINE, sharding)
        return next(n for n in g.nodes if n.op == "moe_routed").prediction.bytes

    e, k = spec.n_routed_experts, spec.num_experts_per_tok
    woken = e * (1 - (1 - k / e) ** BASELINE.batch)
    per_expert = 3 * 0.53125 * (3072 * padded_inter - 2880 * held_inter)
    assert routed_bytes("mxfp4") - routed_bytes("fp4") == pytest.approx(
        woken * expert_share * per_expert)


def test_mxfp8_has_no_hopper_kernel():
    with pytest.raises(UnsupportedExecution, match="sm100"):
        resolve_execution("mxfp8", H200)
    ex = resolve_execution("mxfp8", B200)
    assert ex.compute_dtype == "fp8" and ex.act_format is QUANT_FORMATS["mxfp8"]


def test_block_fp8_quantises_activations_per_128_channels():
    """One fp32 scale per 128 channels per row (GroupShape(1, 128)), not per row."""
    ex = resolve_execution("fp8", H200)
    assert ex.compute_dtype == "fp8"
    assert ex.act_format.bytes_per_elem == 1 + 4 / 128


def test_int4_g32_on_h200_is_marlin_with_unchanged_bytes():
    ex = resolve_execution("int4", H200)
    assert (ex.backend, ex.compute_dtype, ex.bytes_per_use) == ("marlin", "bf16", 0.5625)


def test_emulation_is_temporary_traffic_on_top_of_storage():
    """nvfp4_emulation_utils.py: fp32 unpack, fp32 scale, bf16 cast, matmul read."""
    ex = resolve_execution("nvfp4", H200, backend="emulation")
    assert ex.temp_bytes == 4 + (4 + 4) + (4 + 2) + 2
    assert ex.bytes_per_use == pytest.approx(0.5625 + 20)


def test_unknown_arch_keeps_the_old_ladder():
    """No arch, no rule: the stored bytes stay exact and the rate is a flagged guess."""
    ex = resolve_execution("nvfp4", HardwareSpec())
    assert ex.backend == "unknown" and ex.estimated
    assert roofline("x", 1.0, 1.0, HardwareSpec(), "nvfp4").peak_is_fallback


def test_every_pinned_rule_cites_its_evidence():
    for sku in (H200, B200):
        for dtype in ("fp8", "nvfp4", "mxfp4", "int4"):
            assert resolve_execution(dtype, sku).source, (dtype, sku.arch)


# ── ridges, knees and tiers (H200 first) ─────────────────────────────────────


def test_h200_ridges():
    assert ridge(H200, "bf16") == pytest.approx(989e12 / 4.8e12)
    assert ridge(H200, "fp8") == pytest.approx(1979e12 / 4.8e12)
    assert ridge(H200, "fp32") == pytest.approx(67e12 / 4.8e12)
    assert ridge(H200, "bf16", tier="link") == pytest.approx(989e12 / 900e9)


def test_nvfp4_ridge_follows_execution_not_storage():
    """Marlin NVFP4 on H200 answers to the bf16 ridge (206). The old ladder priced
    it at fp8 (412), doubling its compute peak and flagging it as a fallback."""
    assert ridge(H200, "nvfp4") == ridge(H200, "bf16")
    assert ridge(B200, "nvfp4") == pytest.approx(9000e12 / 7.7e12)
    pred = roofline("moe_routed", 1e12, 1e9, H200, "nvfp4")
    assert pred.compute_dtype == "bf16" and not pred.peak_is_fallback


def test_critical_rows_matches_the_closed_form():
    """AI(r*) equals the ridge exactly, and the large-matrix limit is R w / 2."""
    k, n = 7168, 2048
    r = critical_rows("nvfp4", H200, k, n)
    ai = 2 * r * k * n / (0.5625 * k * n + 2 * r * (k + n))
    assert ai == pytest.approx(ridge(H200, "nvfp4"))
    big = critical_rows("nvfp4", H200, 10**7, 10**7)
    assert big == pytest.approx(ridge(H200, "bf16") * 0.5625 / 2, rel=1e-3)


def test_kimi_decode_is_far_below_the_expert_knee():
    """B=32 wakes 188 of 384 experts: 1.36 rows each, against a knee of ~67 on H200."""
    rows_per_expert = 32 * 8 / distinct_experts(32, 384, 8)
    assert rows_per_expert == pytest.approx(1.36, abs=0.01)
    assert critical_rows("nvfp4", H200, 7168, 2048) > 40 * rows_per_expert


def test_linear_traffic_splits_payload_scales_and_scratch():
    ex = resolve_execution("nvfp4", H200)
    t = linear_traffic(32, 7168, 2048, ex, 2.0)
    w = 7168 * 2048
    assert t.weight_payload == w * 0.5 and t.weight_scales == pytest.approx(w / 16)
    assert t.activations == 2.0 * 32 * (7168 + 2048) and t.temporary == 0.0
    assert t.hbm == pytest.approx(w * 0.5625 + t.activations)


# ── design note 1: the Kimi K2.6 NVFP4 case ──────────────────────────────────


def _case_spec():
    """The case's precision: bf16 cache, shared expert bf16, fp32 router."""
    return replace(
        load_spec("kimi-k2.6"), kv_dtype="bf16", kv_rope_dtype="bf16",
        op_dtype_overrides=(("moe_router", "fp32"), ("moe_shared", "bf16")),
    )


def test_case_expert_and_kv_constants():
    assert 3 * 7168 * 2048 * weight_bytes("nvfp4") == 24_772_608  # 24.77 MB/expert
    assert distinct_experts(32, 384, 8) == pytest.approx(188.2, abs=0.05)
    assert kv_bytes_per_token(_case_spec()) == 61 * 576 * 2 == 70_272


def test_case_fp8_kv_figure_was_the_wrong_layout():
    """The case priced fp8 KV at 640 B/layer (fp8 latent + bf16 RoPE) = 39,040 B/token.
    Dense MLA with --kv-cache-dtype fp8 uses vLLM's generic layout, one byte for all
    576 dims (mla_attention.py:316 head_size = 512 + 64; :1130-1137 cache shape
    (blocks, block_size, head_size)), so 35,136 B/token and 9.21 GB at the baseline."""
    assert kv_bytes_per_token(load_spec("kimi-k2.6")) == 61 * 576 == 35_136
    assert 61 * (512 + 64 * 2) == 39_040


def test_case_expert_row_reproduces_on_b200_tp4():
    """H1 in the case: 1,165.7 MB per layer per rank and 8.74 ms over 60 layers.

    The case assumed 8 TB/s for B200; the catalogue now carries the HGX B200
    datasheet's 7.7, so the reproduction states the case's own bandwidth.
    """
    case_b200 = replace(B200, peak_mem_bw_bytes_per_s=8000e9)
    g = predict_glm_graph(_case_spec(), case_b200, BASELINE, ShardingConfig(tp=4))
    routed = [n for n in g.nodes if n.op == "moe_routed"]
    weight_bytes_per_layer = distinct_experts(32, 384, 8) * 24_772_608 / 4
    assert weight_bytes_per_layer / 1e6 == pytest.approx(1165.7, abs=0.1)
    assert routed[0].prediction.bytes == pytest.approx(weight_bytes_per_layer, rel=0.001)
    assert sum(n.prediction.t_pred_s for n in routed) * 1e3 == pytest.approx(8.74, abs=0.02)


def test_case_router_no_longer_prices_at_a100_fp32():
    """The 13.56 ms planner run carried 0.54 ms of fp32 router compute at A100's
    19.5 TF/s because B200 had no fp32 entry. At B200's 75 TF/s it is 0.14 ms."""
    assert B200.peak_flops_fp32_per_s == 75e12
    g = predict_glm_graph(_case_spec(), B200, BASELINE, ShardingConfig(tp=4))
    flops = 2 * 32 * 7168 * 384
    # Two moe_router nodes per layer share the op name (GEMM, then gating); the
    # GEMM is the one carrying 2 x rows x hidden x experts.
    gemm = [n for n in g.nodes if n.op == "moe_router" and n.prediction.flops == flops]
    assert len(gemm) == 60 and gemm[0].prediction.dtype == "fp32"
    assert sum(n.prediction.t_compute_s for n in gemm) == pytest.approx(60 * flops / 75e12)


def test_case_fit_uses_one_ledger():
    """Workspace was charged in the case's fit but not in its 'available for KV'.
    One ledger: TP4 leaves 162 - 150.5 - 4.5 = 7.0 GB, not 10.9, so 99k tokens
    (12 sequences at 8K rather than 18), and the bf16 baseline does not fit.
    TP8 does. (The planner omits the 0.94 GB vision tower the case counted.)"""
    tp4 = memory_fit(_case_spec(), B200, BASELINE, ShardingConfig(tp=4), workspace_bytes=4.5e9)
    assert tp4.kv_available == pytest.approx(tp4.budget - tp4.weights - 4.5e9)
    assert tp4.kv_tokens == pytest.approx(tp4.kv_available / 70_272)
    assert not tp4.fits
    assert tp4.kv_tokens // 8192 == 12
    tp8 = memory_fit(_case_spec(), B200, BASELINE, ShardingConfig(tp=8), workspace_bytes=4.5e9)
    assert tp8.fits
    # With the fp8 cache vLLM resolves 'auto' to, the case's fp32-router spec
    # still misses at TP4 (the served bf16-router entry leaves 7.3 GB, 25 seqs).
    fp8 = replace(_case_spec(), kv_dtype="fp8", kv_rope_dtype="fp8")
    tp4_fp8 = memory_fit(fp8, B200, BASELINE, ShardingConfig(tp=4), workspace_bytes=4.5e9)
    assert not tp4_fp8.fits and tp4_fp8.kv_tokens // 8192 == 24


# ── design note 2: GLM-5.2 on 8xH200 ─────────────────────────────────────────


def test_glm_ridges_and_kv_per_token():
    """Note §0: 412 / 206 / 14. Note §1 computed 52,618 B/token and flagged it as
    using the weight constant for the cache; the cache format gives its 52,608."""
    assert round(ridge(H200, "fp8")) == 412
    assert round(ridge(H200, "bf16")) == 206
    assert round(ridge(H200, "fp32")) == 14
    glm = load_spec("glm-5.2-fp8")
    assert kv_bytes_per_token(glm) == 78 * (512 + 64 * 2) + 21 * 128 == 52_608


def test_glm_decode_floor_reproduces():
    """B=32, S=8192, TP8/EP8: moe_routed 12.052 ms (note §4.1). The total is the
    note's 16.254 ms with each of the 156 all-reduces at alpha + bytes (5.765 us)
    instead of one launch (2 us), and the logits all-gather at its measured alpha."""
    g = predict_glm_graph(
        load_spec("glm-5.2-fp8"), H200, BASELINE, ShardingConfig(tp=8, ep=8)
    )
    routed = sum(n.prediction.t_pred_s for n in g.nodes if n.op == "moe_routed")
    assert g.total_pred_s * 1e3 == pytest.approx(16.852, abs=0.001)
    assert routed * 1e3 == pytest.approx(12.052, abs=0.001)
    assert not g.has_fallback_peaks


def test_glm_act_quant_charges_a_scale_per_128_channels():
    """Note A.1 priced 0.590 MB (one scale per row). Per-128 groups at hidden 6144
    are 48 fp32 scales a row, 0.596 MB. Still launch-bound, so the floor holds."""
    g = predict_glm_graph(
        load_spec("glm-5.2-fp8"), H200, BASELINE, ShardingConfig(tp=8, ep=8)
    )
    aq = next(n for n in g.nodes if n.op == "act_quant")
    assert aq.prediction.bytes == pytest.approx(32 * 6144 * (2 + 1 + 4 / 128))
    assert aq.prediction.bound == "launch"


def test_dense_ffn_is_priced_once_per_weight():
    """model_weight_bytes multiplied the dense FFN by bytes-per-weight twice, so a
    bf16 dense layer cost 4 B/weight. GLM-5.2's three dense layers carried 1.36 GB
    of it, the whole of the bf16 note's +0.08% against 1,506,659,919,872 B; on
    Kimi the 0.79 GB it added hid the unmodelled 0.94 GB vision tower."""
    glm = load_spec("glm-5.2")
    dense = 3 * 3 * 6144 * 12288 * 2.0
    assert model_weight_bytes(glm) / 1_506_659_919_872 - 1 == pytest.approx(0, abs=2e-4)
    assert dense == pytest.approx(1.359e9, rel=1e-3)
    k26 = load_spec("kimi-k2.6")
    assert 595_148_192_736 - model_weight_bytes(k26) == pytest.approx(0.94e9, rel=0.05)


def test_resident_weights_equal_storage_when_nothing_pads():
    for name, sku in (("kimi-k2.6", H200), ("glm-5.2-fp8", H200), ("kimi-k2.6", B200)):
        spec = load_spec(name)
        assert model_weight_bytes(spec, hw=sku) == pytest.approx(model_weight_bytes(spec))


def test_mi355x_rules_are_read_from_aiter_and_vllm_rocm_sources():
    """CDNA4 rules come from vLLM b1388b1f plus the AITER tag its ROCm image pins
    (v0.1.10.post2) and CK, except the MXFP4 and NVFP4 cells, re-read at vLLM
    v0.29.0 / AITER v0.1.19. None is inferred, though the AITER-gated ones stay
    estimated because the flag is a serving choice the planner cannot see. INT4
    g32 runs the Triton W4A16 kernel (compressed_tensors_moe.py:177-190;
    fused_moe.py:288-289 dequantises in-kernel), block fp8 runs AITER with
    per-token group-128 fp32 activation scales, MXFP4 runs AITER's tuned FlyDSL
    kernels (the ``aiter_ck2stages`` label predates that read) with a separate
    MXFP4 activation quant and per-rank padding to 256. NVFP4 MoE runs on ROCm
    only through the Triton emulation, which no rule prices."""
    assert MI355X.arch == "cdna4" and MI355X.memory_bytes == 288e9
    int4 = resolve_execution("int4", MI355X)
    assert (int4.backend, int4.compute_dtype, int4.act_format, int4.estimated) == (
        "triton_wna16", "bf16", None, False)
    assert int4.bytes_per_use == 0.5625
    fp8 = resolve_execution("fp8", MI355X)
    # AITER is flag-selected (VLLM_ROCM_USE_AITER=1) and the planner cannot see the
    # flag, so the rule is read from source but still marked estimated.
    assert (fp8.backend, fp8.compute_dtype, fp8.estimated) == ("aiter", "fp8", True)
    assert fp8.act_format.name == "fp8_group128"
    mx = resolve_execution("mxfp4", MI355X)
    assert (mx.backend, mx.compute_dtype, mx.estimated) == ("aiter_ck2stages", "fp4", True)
    assert mx.act_format.name == "mxfp4" and (mx.pad_hidden, mx.pad_inter) == (256, 256)
    for dtype in ("fp8", "mxfp4", "int4"):
        assert "aiter/" in resolve_execution(dtype, MI355X).source or "rocm" in resolve_execution(dtype, MI355X).source
    with pytest.raises(UnsupportedExecution, match="Triton emulation"):
        resolve_execution("nvfp4", MI355X)
    with pytest.raises(UnsupportedExecution, match="is_cuda"):
        resolve_execution("int4", MI355X, backend="marlin")


def test_plan_prices_an_explicit_cache_dtype_over_the_resolved_default(capsys):
    """'auto' keeps the catalogue's kv_dtype, which records vLLM's resolution:
    K2.6-NVFP4 declares a static fp8 kv_cache_scheme, so its default is fp8
    (utils/torch_utils.py:262-342). An explicit bf16 prices the wide cache.

    Through the public ``gitm plan`` dispatcher, which rebuilds argv and had
    dropped every flag added here."""
    from gitm.cli import main

    base = ["plan", "kimi-k2.6", "--gpu", "H200", "--batch", "32", "--kv-len", "8192",
            "--tp", "8", "--workspace-gb", "4.5", "--gpu-mem-util", "0.9"]
    assert main(base) == 0
    default = capsys.readouterr().out
    assert main([*base, "--kv-cache-dtype", "bf16"]) == 0
    wide = capsys.readouterr().out
    assert "serial proxy 11.890 ms/step" in default and "35,136 B/token" in default
    assert "serial proxy 13.809 ms/step" in wide and "70,272 B/token" in wide
    assert "4.5 GB workspace" in default and "46.2 GB for KV" in default


_KNEE_PHASES = {
    "decode": (["--batch", "32", "--kv-len", "8192"], 32,
               lambda rows: BatchConfig(batch=rows, kv_cache_len=8192)),
    "prefill": (["--batch", "0", "--kv-len", "0", "--prefill-tokens", "8192",
                 "--prefill-requests", "1"], 8192,
                lambda rows: BatchConfig(batch=0, kv_cache_len=0, prefill_tokens=rows,
                                         prefill_requests=1)),
}


def _rows_per_expert(spec, rows):
    k, e = spec.num_experts_per_tok, spec.n_routed_experts
    return rows * k / (e * (1 - (1 - k / e) ** rows))


def _first_rows_above(spec, target):
    lo, hi = 1, 10**7
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if _rows_per_expert(spec, mid) > target else (mid + 1, hi)
    return lo


def _moe_routed_bounds(g):
    return {n.prediction.bound for n in g.nodes if n.op == "moe_routed"}


@pytest.mark.parametrize("phase", _KNEE_PHASES)
@pytest.mark.parametrize("tp,ep", [(1, 1), (8, 1), (8, 8)], ids=["tp1", "tp8", "ep8"])
@pytest.mark.parametrize("model,gpu", [("kimi-k2.6", "H200"), ("glm-5.2-fp8", "B200")])
def test_plan_expert_knee_is_where_the_graphs_moe_routed_node_flips(capsys, model, gpu,
                                                                     tp, ep, phase):
    """The printed knee is where the graph's own moe_routed node flips: memory-
    bound just below the printed value's rounding interval, compute-bound just
    above. The line printed critical_rows' per-GEMM form instead, 67 for K2.6 on
    H200 at every TP, and 0.00 rows/expert for a prefill-only step."""
    from gitm.planner.registry import _hardware, _load, _predict, main

    argv, rows_now, step = _KNEE_PHASES[phase]
    assert main([model, "--gpu", gpu, "--tp", str(tp), "--ep", str(ep), *argv]) == 0
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "rows/expert" in ln)
    spec, family, _ = _load(model)

    def bounds(rows):
        return _moe_routed_bounds(
            _predict(spec, family, _hardware(gpu), step(rows), ShardingConfig(tp=tp, ep=ep)))

    assert line.split()[0] == f"{_rows_per_expert(spec, rows_now):.2f}"
    knee = float(line.split()[-1])
    below = _first_rows_above(spec, knee - 0.05) - 1
    above = _first_rows_above(spec, knee + 0.05)
    assert bounds(below) == {"memory"}
    assert bounds(above) == {"compute"}


@pytest.mark.parametrize("tp,ep", [(1, 1), (8, 1), (8, 8)], ids=["tp1", "tp8", "ep8"])
@pytest.mark.parametrize("model,gpu", [("kimi-k2.6", "H200"), ("glm-5.2-fp8", "B200")])
def test_moe_routed_cost_is_the_graphs_moe_routed_node(model, gpu, tp, ep):
    """The knee bisects moe_routed_cost, so the graph's moe_routed node has to
    be built from it with the step's rows and woken experts, at every sharding
    the knee test covers. The formula itself is checked by hand below."""
    spec, hw, sh = load_spec(model), _hw(gpu), ShardingConfig(tp=tp, ep=ep)
    batch = BatchConfig(batch=32, kv_cache_len=8192)
    rows = float(batch.positions_per_step)
    distinct = distinct_experts(int(rows), spec.n_routed_experts, spec.num_experts_per_tok)
    flops, byts = moe_routed_cost(spec, hw, sh, rows, distinct)
    nodes = [n.prediction for n in predict_glm_graph(spec, hw, batch, sh).nodes
             if n.op == "moe_routed"]
    assert nodes
    for p in nodes:
        assert p.flops == pytest.approx(flops) and p.bytes == pytest.approx(byts)


@pytest.mark.parametrize("tp,ep,imbalance", [(8, 1, 1.0), (8, 8, 1.25), (4, 2, 1.5)],
                         ids=["tp8", "ep8-skewed", "tp4-ep2-skewed"])
def test_moe_routed_cost_by_hand(tp, ep, imbalance):
    """K2.6: 6*h*inter FLOPs per routed position plus SwiGLU's 4 per element,
    weights read once per woken expert, activations once per row. Under EP the
    experts split across the EP ranks, each rank's slice is unpadded by TP, and
    the busiest rank's skew scales the GEMM FLOPs and weight reads only."""
    spec = load_spec("kimi-k2.6")
    sh = ShardingConfig(tp=tp, ep=ep, ep_imbalance=imbalance)
    h, inter, k = spec.hidden, spec.moe_intermediate_size, spec.num_experts_per_tok
    es, pad_shards, skew = (ep, 1, imbalance) if ep > 1 else (tp, tp, 1.0)
    rows, distinct = 32.0, 100.0
    flops, byts = moe_routed_cost(spec, H200, sh, rows, distinct)
    assert flops == pytest.approx(6 * h * inter * rows * k * skew / es
                                  + 4 * rows * k * inter / es)
    ex = resolve_execution(spec.dtype_for("moe_routed", spec.expert_dtype), H200)
    ew = ex.bytes_per_use * expert_pad_factor(ex, h, inter, pad_shards)
    aw = weight_bytes(spec.act_dtype)
    act = aw * rows * inter * 2 * k / es + 2 * rows * k * inter / es * aw
    assert byts == pytest.approx(3 * h * inter * distinct * ew * skew / es + act)
    # Twice the woken experts adds exactly one more weight read.
    assert moe_routed_cost(spec, H200, sh, rows, 2 * distinct)[1] - byts == pytest.approx(
        3 * h * inter * distinct * ew * skew / es)


def test_expert_knee_moves_with_the_padding_of_the_rank_slice():
    """TRT-LLM pads each rank's intermediate slice, so a 2,880-wide MXFP4 expert
    on B200 carries more padding per weight at TP8 (360 per rank) than at TP1.
    The knee follows that w; the catalogue entries are exact multiples, so their
    knees cannot tell a knee priced at the wrong sharding from the right one."""
    spec = replace(load_spec("kimi-k2.6"), hidden=2880, moe_intermediate_size=2880,
                   expert_dtype="mxfp4")
    knees = {tp: moe_routed_knee(spec, B200, ShardingConfig(tp=tp)) for tp in (1, 8)}
    assert knees[8] > knees[1]
    for tp, knee in knees.items():
        above = _first_rows_above(spec, knee)
        bounds = [_moe_routed_bounds(predict_glm_graph(
            spec, B200, BatchConfig(batch=rows, kv_cache_len=8192), ShardingConfig(tp=tp)))
            for rows in (above - 1, above)]
        assert bounds == [{"memory"}, {"compute"}]


def test_plan_knee_line_prices_the_runs_sharding(capsys, monkeypatch):
    """The same padded expert through `gitm plan`: the printed knee is the one
    at the run's TP, which the catalogue entries cannot show."""
    from gitm.planner import registry

    spec = replace(load_spec("kimi-k2.6"), hidden=2880, moe_intermediate_size=2880,
                   expert_dtype="mxfp4")
    _, family, note = registry._load("kimi-k2.6")
    monkeypatch.setattr(registry, "_load", lambda model: (spec, family, note))
    for tp in (1, 8):
        assert registry.main(["kimi-k2.6", "--gpu", "B200", "--tp", str(tp)]) == 0
        line = next(ln for ln in capsys.readouterr().out.splitlines() if "rows/expert" in ln)
        knee = moe_routed_knee(spec, B200, ShardingConfig(tp=tp))
        assert line.endswith(f"compute-bound above {knee:.1f}")


def test_plan_knee_line_without_routed_experts_per_token(capsys, monkeypatch):
    """With no routed expert per token the node never turns compute-bound, and
    the line says so rather than dividing by zero."""
    from gitm.planner import registry

    spec = replace(load_spec("kimi-k2.6"), num_experts_per_tok=0)
    _, family, note = registry._load("kimi-k2.6")
    monkeypatch.setattr(registry, "_load", lambda model: (spec, family, note))
    assert registry.main(["kimi-k2.6", "--gpu", "H200", "--tp", "8"]) == 0
    assert "moe_routed is compute-bound above never" in capsys.readouterr().out


def test_plan_knee_line_says_so_when_the_node_is_launch_bound_at_the_knee(capsys):
    """A launch cost of 1 ms puts moe_routed on its launch floor at the knee and
    far above it, where the table says launch, so the line must not say
    "compute-bound above". The default 2 us leaves the line as it was."""
    from gitm.planner.registry import main

    argv = ["kimi-k2.6", "--gpu", "H200", "--tp", "8", "--batch", "4096"]
    assert main([*argv, "--launch-overhead", "1e-3"]) == 0
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "rows/expert" in ln)
    assert line.endswith("moe_routed is launch-bound at its 60.3-row knee at this launch cost")
    assert main(argv) == 0
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "rows/expert" in ln)
    assert line.endswith("compute-bound above 60.3")


def test_plan_kv_cache_dtype_applies_to_every_family(capsys):
    """The hybrid family stores a cache too; the flag must not be a silent no-op."""
    from gitm.cli import main

    base = ["plan", "qwen3.6-35b-a3b", "--gpu", "H200", "--batch", "8", "--json"]
    assert main([*base, "--kv-cache-dtype", "bf16"]) == 0
    bf16 = json.loads(capsys.readouterr().out)["total_pred_s"]
    assert main([*base, "--kv-cache-dtype", "fp8"]) == 0
    fp8 = json.loads(capsys.readouterr().out)["total_pred_s"]
    assert fp8 < bf16


def test_fit_counts_the_prefill_chunk():
    """An empty-cache 8,192-token prefill writes 8,192 x 35,136 B = 288 MB of KV
    on Kimi; a decode-only ledger reported zero need for it."""
    k26 = load_spec("kimi-k2.6")
    prefill = BatchConfig(batch=0, kv_cache_len=0, prefill_tokens=8192, prefill_requests=1)
    fit = memory_fit(k26, H200, prefill, ShardingConfig(tp=8))
    assert fit.kv_needed == 8192 * 35_136
    chunk2 = replace(prefill, prefill_context=8192)
    assert memory_fit(k26, H200, chunk2, ShardingConfig(tp=8)).kv_needed == 2 * 8192 * 35_136


def test_fp32_peak_is_carried_by_every_blackwell_entry():
    """The fp32 fallback is not flagged, so a missing entry is a confident wrong
    number: GB200 priced its router at A100's 19.5 TF/s while B200 used 75."""
    for sku in ("B200", "GB200", "B300", "GB300"):
        assert _hw(sku).peak_flops_fp32_per_s == 75e12, sku


def test_estimated_backend_rules_reach_the_prediction():
    """Finding 3 of Jalon's review. An execution rule inferred rather than read
    from source is estimated=True on the rule; before the fix the graph node it
    priced said estimated=False, so the report presented an inferred kernel as
    a derived floor. MXFP4 on Hopper (Triton, triton_kernels not read) is the
    remaining inferred rule."""
    mx = replace(load_spec("kimi-k2.6"), expert_dtype="mxfp4")
    assert resolve_execution("mxfp4", H200).estimated is True
    g = predict_glm_graph(mx, H200, BASELINE, ShardingConfig(tp=8))
    routed = [n for n in g.nodes if n.op == "moe_routed"]
    assert routed and all(n.prediction.estimated for n in routed)
    # A read rule stays a clean floor.
    g = predict_glm_graph(load_spec("kimi-k2.5"), MI355X, BASELINE, ShardingConfig(tp=8))
    assert not any(n.prediction.estimated for n in g.nodes if n.op == "moe_routed")


@pytest.mark.parametrize("sku", ["H200", "MI355X"])
def test_plan_json_carries_estimated_per_node(capsys, tmp_path, sku):
    """The flag has to survive to `gitm plan --json`, the report's input."""
    import yaml

    from gitm.planner.registry import main

    entry = yaml.safe_load(open("gitm/planner/models/kimi-k2.6.yaml"))
    entry["spec"]["expert_dtype"] = "mxfp4"
    p = tmp_path / "kimi-mxfp4.yaml"
    p.write_text(yaml.safe_dump(entry))
    assert main([str(p), "--gpu", sku, "--batch", "32", "--kv-len", "8192",
                 "--tp", "8", "--json"]) == 0
    nodes = json.loads(capsys.readouterr().out)["nodes"]
    assert {n["estimated"] for n in nodes if n["op"] == "moe_routed"} == {True}
    if sku == "MI355X":
        assert any(n["estimated"] for n in nodes if n["op"] == "act_quant")


@pytest.mark.parametrize("tp", [1, 8])
def test_expert_parallel_memory_pads_whole_experts(tp):
    spec = replace(load_spec("kimi-k2.6"), hidden=2880, moe_intermediate_size=2880,
                   expert_dtype="mxfp4")
    sharding = ShardingConfig(tp=tp, ep=8)
    padding_bytes = (model_weight_bytes(spec, sharding, B200)
                     - model_weight_bytes(spec, sharding))
    expected = ((spec.n_sparse_mlp_layers + spec.num_nextn_predict_layers)
                * spec.n_routed_experts * 3 * (3072 * 2944 - 2880**2) * 0.53125 / 8)
    assert padding_bytes == pytest.approx(expected)


def test_expert_parallel_traffic_uses_whole_expert_padding():
    spec = replace(load_spec("kimi-k2.6"), hidden=2880, moe_intermediate_size=2880,
                   expert_dtype="mxfp4")
    baseline = predict_glm_graph(spec, B200, BASELINE, ShardingConfig(tp=1))
    parallel = predict_glm_graph(spec, B200, BASELINE, ShardingConfig(tp=1, ep=8))
    before = next(n.prediction.bytes for n in baseline.nodes if n.op == "moe_routed")
    after = next(n.prediction.bytes for n in parallel.nodes if n.op == "moe_routed")
    assert after == pytest.approx(before / 8)


@pytest.mark.parametrize("sku,model", [("MI355X", "kimi-k2.6"), ("A100", "glm-5.2-fp8")])
def test_uncertain_rules_mark_activation_and_consumer(sku, model):
    spec = load_spec(model)
    if sku == "MI355X":
        spec = replace(spec, expert_dtype="mxfp4")
        assert resolve_execution("mxfp4", MI355X).estimated
    graph = predict_glm_graph(spec, _hw(sku), BASELINE, ShardingConfig(tp=8))
    assert all(n.prediction.estimated for n in graph.nodes if n.op == "moe_routed")
    activation = [n for n in graph.nodes if n.op == "act_quant" and n.layer == 1]
    assert activation and any(n.prediction.estimated for n in activation)


@pytest.mark.parametrize("util,workspace", [
    (0, 0), (-1, 0), (2, 0), (float("nan"), 0), (float("inf"), 0),
    (0.9, -1), (0.9, float("nan")), (0.9, float("inf")),
])
def test_memory_fit_rejects_invalid_inputs(util, workspace):
    with pytest.raises(ValueError):
        memory_fit(load_spec("kimi-k2.6"), H200, BASELINE,
                   gpu_memory_utilization=util, workspace_bytes=workspace)


@pytest.mark.parametrize("flag,value", [
    ("--gpu-mem-util", "2"), ("--gpu-mem-util", "0"), ("--gpu-mem-util", "nan"),
    ("--workspace-gb", "-1"), ("--workspace-gb", "inf"),
])
def test_plan_rejects_invalid_fit_inputs(flag, value):
    from gitm.planner.registry import main

    with pytest.raises(SystemExit) as exc:
        main(["kimi-k2.6", "--gpu", "H200", flag, value, "--json"])
    assert exc.value.code == 2


@pytest.mark.parametrize("dtype,bpt", [("auto", 35136), ("bf16", 70272)])
def test_plan_json_includes_fit_and_resolved_cache(capsys, dtype, bpt):
    from gitm.planner.registry import main

    assert main(["kimi-k2.6", "--gpu", "H200", "--batch", "32", "--kv-len", "8192",
                 "--tp", "8", "--workspace-gb", "4.5", "--gpu-mem-util", "1",
                 "--kv-cache-dtype", dtype, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["kv_cache_dtype"] == ("fp8" if dtype == "auto" else dtype)
    assert data["gpu_memory_utilization"] == 1
    fit = data["memory_fit"]
    assert fit["budget"] == fit["capacity"] == H200.memory_bytes
    assert fit["workspace"] == 4.5e9
    assert fit["kv_needed"] == 32 * 8192 * bpt
    assert fit["kv_available"] == fit["budget"] - fit["weights"] - fit["workspace"]
    assert fit["fits"] == (fit["kv_available"] >= fit["kv_needed"])


def test_plan_json_leaves_fit_unavailable_without_capacity(capsys):
    """An unknown SKU falls back to a spec with memory_bytes 0. The text output
    says the capacity is unknown; the JSON must not turn that into fits: false."""
    from gitm.planner.registry import main

    argv = ["kimi-k2.6", "--gpu", "NOTAGPU", "--batch", "32", "--kv-len", "8192", "--tp", "8"]
    assert main(argv + ["--json"]) == 0
    out = capsys.readouterr().out
    data = json.loads(out[out.index("{"):])
    assert data["memory_fit"] is None
    assert "no HBM capacity" in data["memory_fit_unavailable_reason"]
    assert main(argv) == 0
    assert "fit       no HBM capacity" in capsys.readouterr().out


def test_b200_bandwidth_is_the_hgx_per_gpu_datasheet_figure():
    # NVIDIA Blackwell datasheet, HGX B200 column: 7.7 TB/s per GPU. The GB200
    # GPU's 8 TB/s must not leak into the part NVML calls "NVIDIA B200".
    from gitm.planner.context import hardware_spec_for, peak_for_sku

    assert hardware_spec_for(peak_for_sku("NVIDIA B200")).peak_mem_bw_bytes_per_s == 7700e9
    assert hardware_spec_for(peak_for_sku("NVIDIA GB200")).peak_mem_bw_bytes_per_s == 8000e9

"""What the model filter knows about the model (ENG-225).

The gate used to read only the run (dtype, hardware, GPU count), so it could not
tell an MLA model from a GQA one, an INT4 checkpoint from an fp8 one, or a model
with MTP layers from one without. These facts come from the checkpoint's
``config.json`` (the HF config). Where vLLM decides a fact for itself (MLA, MoE),
the engine's own answer wins over the config; see
``gitm.planner.context._engine_model_facts``.

A fact comes only from a field that defines it (the routed-expert count, the MTP
layer count, the KV heads, the quantization config) or from the engine. Nothing is
inferred from how keys happen to be named. Every fact is ``None`` when it can't be
read, and the gate never rejects on a ``None``: can't tell is not no (ENG-169).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["LINEAR_LAYER_FIELDS", "LINEAR_LAYER_NAMES", "ModelFacts", "attention_kinds",
           "facts_from_config"]

#: HF config keys for the routed-expert count, by family.
_EXPERT_KEYS = ("n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts")
_DTYPES = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}
#: Quant methods whose name alone gives the weight format. Any other method is
#: read from its own fields below, or is ``None``.
_FORMAT_BY_METHOD = {"fp8": "fp8", "mxfp4": "mxfp4"}


@dataclass(frozen=True)
class ModelFacts:
    """Model facts the gate reads. Field names match :class:`GateContext`'s."""

    #: Routed experts.
    is_moe: bool | None = None
    #: Multi-head latent attention. From the config this is only ever True
    #: (``kv_lora_rank`` is set) or None: engines decide MLA from model-type lists
    #: of their own, and disagree (DeepSeek V4 is MLA to vLLM, MHA to SGLang
    #: 0.5.23), so an absent key is not proof of anything. The engine settles it.
    is_mla: bool | None = None
    #: The config declares more than one kind of attention layer: sliding-window
    #: layers, or several distinct ``layer_types``. Engines pick a backend per
    #: layer kind (vLLM 0.31: ``attention_config.backend_per_kind``).
    mixed_layers: bool | None = None
    #: Some layers are linear attention, state space or short convolution, which keep a
    #: fixed-size state per request beside the KV cache.
    linear_layers: bool | None = None
    #: KV heads in the checkpoint (``num_key_value_heads``). vLLM compares this
    #: with TP for decode context parallelism on non-MLA models.
    num_kv_heads: int | None = None
    #: MTP (next-n prediction) layers shipped with the checkpoint.
    mtp_layers: int | None = None
    #: The checkpoint's weight format: "fp8", "int4", "bf16", ... A quant method
    #: the filter doesn't read is ``None``, never the method's name. For a
    #: quantized MoE checkpoint this is the routed experts' format, since they
    #: are what the quantization targets (K2.6 leaves attention, shared experts
    #: and dense MLPs in bf16 and packs the routed experts as INT4).
    weight_format: str | None = None


def _pos_int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


def _dtype(cfg: Mapping[str, Any]) -> str | None:
    raw = cfg.get("torch_dtype") or cfg.get("dtype")
    if not isinstance(raw, str):
        return None
    return _DTYPES.get(raw.lower().removeprefix("torch."))


def _weight_format(top: Mapping[str, Any], text: Mapping[str, Any]) -> str | None:
    q = text.get("quantization_config") or top.get("quantization_config")
    if q is None:
        return _dtype(text) or _dtype(top)
    if not isinstance(q, Mapping):
        return None
    method = str(q.get("quant_method", "")).lower()
    if method in _FORMAT_BY_METHOD:
        return _FORMAT_BY_METHOD[method]
    if method in ("awq", "gptq"):
        bits = _pos_int(q.get("bits", q.get("w_bit")))
        return f"int{bits}" if bits else None
    if method == "compressed-tensors":
        groups = q.get("config_groups")
        if not isinstance(groups, Mapping):
            return None
        formats = set()
        for group in groups.values():
            w = group.get("weights") if isinstance(group, Mapping) else None
            if not isinstance(w, Mapping):
                return None
            kind = {"int": "int", "float": "fp"}.get(str(w.get("type")))
            bits = _pos_int(w.get("num_bits"))
            if kind is None or not bits:
                return None
            formats.add(f"{kind}{bits}")
        # Groups in more than one format: which one the experts use isn't
        # written down here, so say nothing rather than guess.
        return formats.pop() if len(formats) == 1 else None
    # A method not read above: its name is not a format, and a rule comparing it
    # with "fp8" would reject on a word it doesn't know. Can't tell.
    return None


#: ``layer_types`` words for a layer that isn't softmax attention (sparse and sliding-window
#: attention are softmax).
_LINEAR_WORDS = ("linear", "mamba", "ssm", "conv", "recurrent", "hybrid")
#: Config fields and model names that declare such layers (the scheduler's own list, in
#: ``gitm.scheduler.loop``).
LINEAR_LAYER_FIELDS = ("linear_", "mamba", "ssm_", "conv_kernel", "short_conv",
                       "attn_layer_period", "attn_layer_indices",
                       "full_attention_interval", "hybrid_override_pattern",
                       "layers_block_type", "block_types")
LINEAR_LAYER_NAMES = ("mamba", "jamba", "zamba", "falcon_h1", "nemotron_h", "lfm2",
                      "kimi_linear", "qwen3_next", "hybrid", "rwkv", "recurrent")


def _linear_layers(*configs: Mapping[str, Any]) -> bool:
    """Any layer is linear attention, state space or short convolution, by its config."""
    for cfg in configs:
        kinds = " ".join(map(str, cfg.get("layer_types") or ())).lower()
        names = " ".join(map(str, [cfg.get("model_type"), *(cfg.get("architectures") or ())]))
        if (any(w in kinds for w in _LINEAR_WORDS)
                or any(str(k).lower().startswith(LINEAR_LAYER_FIELDS) for k in cfg)
                or any(n in names.lower() for n in LINEAR_LAYER_NAMES)):
            return True
    return False


def facts_from_config(cfg: Mapping[str, Any]) -> ModelFacts:
    """The model facts in an HF ``config.json``, as a dict.

    A wrapped multimodal checkpoint (K2.6) keeps its text model under
    ``text_config``; that is what is read. A config with neither
    ``num_hidden_layers`` nor ``hidden_size`` wasn't readable, and every fact is
    ``None``.
    """
    from gitm.planner.registry import text_config  # lazy: the planner imports the optimizer

    top = dict(cfg)
    text = text_config(top)
    if not any(k in text for k in ("num_hidden_layers", "hidden_size")):
        return ModelFacts()
    mtp = next((_pos_int(text[k]) for k in ("num_nextn_predict_layers", "mtp_num_hidden_layers")
                if k in text), None)
    kv = _pos_int(text.get("num_key_value_heads"))
    kinds = text.get("layer_types")
    sliding = bool(text.get("sliding_window")) and text.get("use_sliding_window") is not False
    return ModelFacts(
        is_moe=any((_pos_int(text.get(k)) or 0) > 0 for k in _EXPERT_KEYS),
        is_mla=True if text.get("kv_lora_rank") else None,
        mixed_layers=sliding or (isinstance(kinds, list) and len(set(map(str, kinds))) > 1),
        linear_layers=_linear_layers(top, text),
        num_kv_heads=kv or None,
        mtp_layers=mtp,
        weight_format=_weight_format(top, text),
    )


def attention_kinds(is_mla: bool | None, mixed_layers: bool | None) -> frozenset[str] | None:
    """The attention kinds the model's layers run: ``{"mla"}`` or ``{"mha"}``.

    ``"mha"`` is any non-latent attention, full or sliding-window. An MLA model
    with more than one layer kind is ``None``: its other layers may run a latent
    sliding-window kernel or a standard one, and only the engine knows which.
    """
    if is_mla is False:
        return frozenset({"mha"})
    if is_mla is True and mixed_layers is False:
        return frozenset({"mla"})
    return None

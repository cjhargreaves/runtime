"""Planner gate-context: the deployment facts levers are matched against.

The precondition gate (:mod:`gitm.optimizer.preconditions`) and the metrics
module (:mod:`gitm.optimizer.metrics`) both need ground truth about this box:
which SKU, what dtype, how big the KV cache, how many GPUs, NVLink or not, and
the hardware peak FLOP/bandwidth. This module assembles that once, from NVML and
the live engine, so downstream code never guesses.

Everything degrades cleanly: no NVML → read ``GITM_GPU_SKU``; unknown SKU →
``None`` peaks (HFU/MFU simply stay unreported rather than wrong). Engine
introspection is duck-typed so it survives vLLM version drift.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from gitm.optimizer.metrics import HardwarePeak
from gitm.optimizer.model_facts import ModelFacts, facts_from_config
from gitm.optimizer.preconditions import GateContext
from gitm.planner.roofline import HardwareSpec, ShardingConfig
from gitm.planner.sku_catalogue import load_sku_rows

# ---------------------------------------------------------------------------
# Peak tables: datasheet rows from catalogue.yaml, plus fallbacks for SKUs the
# catalogue does not cover yet (AMD, older NVIDIA, Blackwell Ultra). Dense
# figures only (no 2:4 sparsity). Matching is longest-key-first so ``GB200``
# wins over ``B200``, ``L40S`` over ``L40``, and ``L40`` over ``L4``. Datasheet
# only — never ``measured:`` (that would raise residual floors and re-order
# levers). ``GB200`` stays on the fallback row: catalogue compute is ~11% above
# the planner's historical B200 2250e12; keep that understatement until a
# deliberate cutover. Missing interconnect → ``0.0`` (unpriced, not free).
# ---------------------------------------------------------------------------

# Catalogue SKUs whose planner peaks stay on the fallback tables for now.
_CATALOGUE_SKIP = frozenset({"GB200"})

# Fallbacks for SKUs not (yet) driven by catalogue.yaml, and for _CATALOGUE_SKIP.
# Dense fp16/bf16 FLOP/s and HBM bytes/s.
_FALLBACK_PEAKS: dict[str, tuple[float, float]] = {
    "GB300": (2250e12, 8000e9),
    "B300": (2250e12, 8000e9),
    # Intentional: same compute as B200, 8 TB/s HBM (see module comment).
    "GB200": (2250e12, 8000e9),
    # CDNA4 dense matrix bf16 — AMD's 5 PFLOPS quote includes 2:4 sparsity.
    "MI355X": (2500e12, 8000e9),
    "A100-SXM": (312e12, 2039e9),  # also filled from catalogue A100 + SXM variant
    "A100": (312e12, 1555e9),  # PCIe / 40GB — do not replace with SXM catalogue row
    "L40": (181e12, 864e9),  # distinct from catalogue L40S
    "L4": (121e12, 300e9),
    "T4": (65e12, 320e9),
    "V100": (125e12, 900e9),
}

_FALLBACK_QUANT: dict[str, dict[str, float]] = {
    "GB300": {"fp8": 4500e12, "fp4": 15000e12, "fp32": 75e12},
    "B300": {"fp8": 4500e12, "fp4": 15000e12, "fp32": 75e12},
    "GB200": {"fp8": 4500e12, "fp4": 9000e12, "fp32": 75e12},
    # B200 / H100 / H200 quant peaks come from catalogue.yaml (not fallbacks).
    # CDNA4: fp4 is the FP6/FP4 shared path; fp32 is the vector rate (router).
    "MI355X": {"fp8": 5000e12, "fp4": 10000e12, "fp32": 157e12},
}

_FALLBACK_INTERCONNECT: dict[str, float] = {
    "GB300": 1800e9,
    "B300": 1800e9,
    "GB200": 1800e9,
    "MI355X": 1075e9,  # xGMI / Infinity Fabric aggregate bidirectional
    "A100": 600e9,
    # L40 has no NVLink — leave absent so interconnect stays 0.0 (unpriced).
}

# Measured fixed cost of one collective (alpha in alpha + bytes / bandwidth), as
# (kind, world size, seconds), same substring keys. Measured values only: a
# combination with no entry is uncalibrated, and the cost depends on SKU, kind
# and world size, so do not copy one across. Method: experiments/eng250/README.md.
_COLLECTIVE_LATENCY: dict[str, tuple[tuple[str, int, float], ...]] = {
    # Job 574, Kimi K2.6 TP8, vLLM 0.31, CUDA-graph decode at batch 1: 7,560
    # FlashInfer all-reduces of 14 KB on the fastest rank, median 4.96 us
    # (p10-p90 4.67-5.22).
    # Same job, eager decode at batch 1: 62 NCCL logits all-gathers of 573 KB on
    # the fastest rank, median 12.38 us (p10-p90 12.22-12.67), less 1.27 us of
    # bytes at 450 GB/s per direction.
    "H200": (("all_reduce", 8, 5.0e-6), ("all_gather", 8, 11.1e-6)),
}


_FALLBACK_ARCH: dict[str, str] = {
    "GB300": "blackwell",
    "B300": "blackwell",
    "GB200": "blackwell",
    "MI355X": "cdna4",
    "A100": "ampere",
    "L40": "ada",
    "L4": "ada",
    "T4": "turing",
    "V100": "volta",
}

_FALLBACK_MEMORY: dict[str, float] = {
    "GB300": 288e9,
    "B300": 288e9,
    "GB200": 186e9,
    "MI355X": 288e9,
    "A100-SXM": 80e9,
    "A100": 40e9,
    "L40": 48e9,
    "L4": 24e9,
    "T4": 16e9,
    "V100": 32e9,
}


def _ordered(table: dict[str, Any]) -> dict[str, Any]:
    """Longest SKU key first so substring match prefers the more specific row."""
    return dict(sorted(table.items(), key=lambda kv: len(kv[0]), reverse=True))


def _catalogue_table_key(row: dict[str, Any]) -> str | None:
    """Map a catalogue row to a match key without clobbering generic fallbacks.

    Catalogue ``A100`` + ``SXM4-80GB`` → ``A100-SXM`` so ``NVIDIA A100-PCIE-40GB``
    still hits the PCIe ``A100`` fallback (40 GB / 1.555 TB/s), not SXM limits.
    """
    key = str(row.get("sku") or "")
    if not key:
        return None
    variant = str(row.get("sku_variant") or "")
    if key == "A100" and "SXM" in variant.upper():
        return "A100-SXM"
    return key


def _merge_catalogue_tables() -> tuple[
    dict[str, tuple[float, float]],
    dict[str, dict[str, float]],
    dict[str, float],
    dict[str, str],
    dict[str, float],
]:
    peaks = dict(_FALLBACK_PEAKS)
    quant = {k: dict(v) for k, v in _FALLBACK_QUANT.items()}
    interconnect = dict(_FALLBACK_INTERCONNECT)
    arch = dict(_FALLBACK_ARCH)
    memory = dict(_FALLBACK_MEMORY)

    for row in load_sku_rows():
        key = _catalogue_table_key(row)
        if not key or key in _CATALOGUE_SKIP:
            continue
        fp16 = row.get("peak_flops_fp16_per_s")
        hbm = row.get("hbm_bw_bytes_per_s")
        if isinstance(fp16, int | float) and isinstance(hbm, int | float):
            peaks[key] = (float(fp16), float(hbm))
        q: dict[str, float] = {}
        for field, name in (
            ("peak_flops_fp8_per_s", "fp8"),
            ("peak_flops_fp4_per_s", "fp4"),
            ("peak_flops_fp32_per_s", "fp32"),
        ):
            val = row.get(field)
            if isinstance(val, int | float):
                q[name] = float(val)
        if q:
            quant[key] = q
        ic = row.get("interconnect_bw_bytes_per_s")
        if isinstance(ic, int | float):
            interconnect[key] = float(ic)
        if row.get("arch"):
            arch[key] = str(row["arch"])
        cap = row.get("hbm_capacity_bytes")
        if isinstance(cap, int | float):
            memory[key] = float(cap)

    return (
        _ordered(peaks),
        _ordered(quant),
        _ordered(interconnect),
        _ordered(arch),
        _ordered(memory),
    )


_PEAKS, _QUANT_PEAKS, _INTERCONNECT, _ARCH, _MEMORY = _merge_catalogue_tables()


def _first_match(table: dict[str, Any], sku: str | None, default: Any) -> Any:
    if not sku:
        return default
    for key, value in table.items():
        if key.lower() in sku.lower():
            return value
    return default


def quant_peaks_for_sku(sku: str | None) -> dict[str, float]:
    """Low-precision peaks for a SKU string (substring match), else empty."""
    if not sku:
        return {}
    for key, peaks in _QUANT_PEAKS.items():
        if key.lower() in sku.lower():
            return peaks
    return {}


def interconnect_bw_for_sku(sku: str | None) -> float:
    """Per-GPU bidirectional NVLink bandwidth for a SKU, else ``0.0``."""
    if not sku:
        return 0.0
    for key, bw in _INTERCONNECT.items():
        if key.lower() in sku.lower():
            return bw
    return 0.0


@dataclass
class PlannerContext:
    """The assembled deployment facts for one run.

    ``gate`` is what the precondition gate matches levers against; ``peak`` is
    the SKU's dense peaks (``None`` on an unknown SKU). ``sku``/``num_gpus`` are
    surfaced for the report.
    """

    gate: GateContext
    peak: HardwarePeak | None
    sku: str | None
    num_gpus: int
    #: How the SKU was found, or what each source said when it was not. Read by
    #: the graph.hardware degradation, so a run that falls back to A100 peaks
    #: says which detection failed and how (L-18), instead of naming NVML alone.
    sku_source: str = ""


def _query_nvml() -> tuple[str | None, int | None]:
    """(SKU name, device count) via NVML in a single init/shutdown cycle.

    Returns ``(None, None)`` when NVML/pynvml is unavailable. One cycle for both
    queries — they describe the same device set, so there's no reason to init,
    shutdown, and re-init.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            name = pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0))
            name_s = name.decode() if isinstance(name, bytes) else str(name)
            return name_s, int(pynvml.nvmlDeviceGetCount())
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None, None


def _query_nvml_memory(num_gpus: int = 1) -> float | None:
    """Total memory in bytes of the smallest of the run's GPUs, or ``None``.

    The run's GPUs are the first ``num_gpus`` that ``CUDA_VISIBLE_DEVICES`` selects.

    Read by the model filter's TP-down weight-fit check (ENG-225). Kept apart
    from :func:`_query_nvml` so that tuple and its callers stay as they are.
    """
    from gitm.workloads import _nvml_memory_infos  # maps visible devices to NVML indices

    infos = _nvml_memory_infos({"tensor_parallel_size": max(1, num_gpus)})
    return float(min(i.total for i in infos)) if infos else None


def _query_torch() -> tuple[str | None, int | None]:
    """(device name, count) through torch, which speaks both vendors.

    The fallback for :func:`_query_nvml`, which is pynvml and therefore NVIDIA
    only. On ROCm, ``torch.cuda`` *is* the ROCm API and reports the AMD device —
    ``"AMD Instinct MI355X"`` — which ``peak_for_sku`` matches on substring, so
    the peaks already in the table become reachable without a second lookup
    path.

    Without this an 8x MI355X run resolved no SKU, fell through to
    ``HardwareSpec()`` (A100-SXM4-80GB), and priced every roofline floor against
    the wrong silicon while reporting that it had done so.

    ``device_count`` is read before ``get_device_name`` so a box with the
    runtime but no visible device returns ``(None, 0)`` instead of raising.
    """
    global _torch_probe_error
    _torch_probe_error = None
    try:
        import torch

        n = int(torch.cuda.device_count())
        if n <= 0:
            return None, 0
        return str(torch.cuda.get_device_name(0)), n
    except Exception as exc:
        # Kept for the report: "the probe raised X" and "no device" have
        # different fixes, and the returned (None, None) cannot tell them apart.
        _torch_probe_error = f"{type(exc).__name__}: {exc}"
        return None, None


#: The exception the last torch probe raised, if it raised.
_torch_probe_error: str | None = None


def _torch_note(name: str | None, count: int | None) -> str:
    """What the torch probe said, in words, for ``PlannerContext.sku_source``."""
    if name is not None:
        return f"torch reported {name!r}"
    if count == 0:
        return "torch saw no device (device_count=0)"
    return f"torch probe failed ({_torch_probe_error or 'torch unavailable'})"


def _engine_world_size(engine: Any) -> int | None:
    """Ranks in this run, or ``None``.

    Not the box's device count: ``num_gpus`` feeds ``has_collective``, which
    gates levers declaring ``requires_collective``, and a TP=1 job on an
    eight-GPU node has no collectives to speak of. Telling it otherwise admits
    candidates whose whole premise is a collective that will never run — and on
    a cluster that insists on full-node allocation, TP=1 on eight GPUs is a
    normal thing to be doing.

    Duck-typed across vLLM version drift, like every other engine read here.
    """
    if engine is None:
        return None
    # The same list of places the scheduler lookup reads, not a copy of it.
    from gitm.tracer.vllm_stats import engine_config_value

    val = engine_config_value(engine, "parallel_config", "world_size")
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None


#: One directory per kfd node, CPU sockets included. Tests point it at a fake tree.
_KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")

_AMD_PCI_VENDOR = 0x1002

#: PCI device id -> name as libdrm's ``data/amdgpu.ids`` (mesa/drm b97cbde1)
#: spells it, which is where ROCm takes its marketing names from. MI350X and
#: MI355X are both gfx950, so only the device id tells them apart. 0x74A2 and
#: 0x74B6 are left out (libdrm names them by revision, which kfd does not
#: expose), as are the "HF" ids.
_AMD_DEVICE_NAMES: dict[int, str] = {
    # gfx90a (CDNA2)
    0x7408: "AMD Instinct MI250X",
    0x740C: "AMD Instinct MI250X / MI250",
    0x740F: "AMD Instinct MI210",
    0x7410: "AMD Instinct MI210 VF",
    # gfx942 (CDNA3)
    0x74A0: "AMD Instinct MI300A",
    0x74A1: "AMD Instinct MI300X",
    0x74A5: "AMD Instinct MI325X",
    0x74B5: "AMD Instinct MI300X VF",
    0x74B9: "AMD Instinct MI325X VF",
    # gfx950 (CDNA4)
    0x75A0: "AMD Instinct MI350X",
    0x75A3: "AMD Instinct MI355X",
    0x75A8: "AMD Instinct MI350P",
    0x75B0: "AMD Instinct MI350X VF",
    0x75B3: "AMD Instinct MI355X VF",
    0x75B8: "AMD Instinct MI350P VF",
}


def _kfd_properties(node: Path) -> dict[str, int]:
    """A kfd node's ``properties`` file: one ``name value`` line each, decimal."""
    props: dict[str, int] = {}
    for line in (node / "properties").read_text().splitlines():
        key, _, value = line.partition(" ")
        if value.isdigit():
            props[key] = int(value)
    return props


def _gfx_name(version: int) -> str:
    """90500 -> "gfx950". Minor and stepping are hex: 90010 -> "gfx90a"."""
    return f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}"


def _query_amd() -> tuple[str | None, int | None]:
    """(device name, count) from the kfd topology, the fallback after torch.

    A node is a GPU iff its ``gpu_id`` is non-zero. An unlisted device id is
    named ``"AMD gfx950 device id 30127"``, decimal so it cannot spell a
    ``_PEAKS`` key the way hex ``0xa100`` would. The count is every GPU node
    the process can read (EPERM outside the container's device cgroup), with
    ``ROCR_VISIBLE_DEVICES`` not applied. ``(None, None)`` without kfd,
    ``(None, 0)`` with kfd and no GPU node.
    """
    try:
        if not _KFD_NODES.is_dir():
            return None, None
        # Numeric order: node "10" after node "2".
        nodes = sorted(_KFD_NODES.iterdir(), key=lambda p: (len(p.name), p.name))
    except OSError:
        return None, None
    gpus = []
    for node in nodes:
        try:
            if (node / "gpu_id").read_text().strip() in ("", "0"):
                continue
            gpus.append(_kfd_properties(node))
        except (OSError, UnicodeDecodeError):
            continue
    if not gpus:
        return None, 0
    first = gpus[0]
    if first.get("vendor_id") != _AMD_PCI_VENDOR:
        return None, len(gpus)
    device = first.get("device_id", 0)
    name = _AMD_DEVICE_NAMES.get(device)
    if name is None:
        name = f"AMD {_gfx_name(first.get('gfx_target_version', 0))} device id {device}"
    return name, len(gpus)


def peak_for_sku(sku: str | None) -> HardwarePeak | None:
    """Look up dense peaks for a SKU string (substring match), else None."""
    if not sku:
        return None
    for key, (flops, bw) in _PEAKS.items():
        if key.lower() in sku.lower():
            return HardwarePeak(name=sku, peak_flops=flops, peak_bw_bytes_s=bw)
    return None


def hardware_spec_for(peak: HardwarePeak | None) -> HardwareSpec:
    """Roofline :class:`HardwareSpec` for the detected GPU peak.

    Falls back to ``HardwareSpec()`` (A100-SXM4-80GB) when the SKU wasn't
    recognized (unknown NVML name, ``GITM_GPU_SKU`` unset, no GPU) — the same
    default ``predict_graph`` silently used everywhere before this existed.

    Peaks come from ``catalogue.yaml`` datasheet rows (merged at import) plus
    fallbacks for SKUs the catalogue does not cover. ``measured:`` is never
    used here.

    ``peak_flops`` covers fp16/bf16; fp8/fp4 come from the quant table when the
    SKU has them, and stay ``0.0`` otherwise so ``resolve_peak`` can fall back
    and mark the prediction rather than pricing an fp4 GEMM at the bf16 rate.
    fp32 comes from the same table where the SKU has a figure; where it does not,
    it stays at the dataclass default (A100's 19.5 TF/s), which is low for any
    newer part. This matters now that a checkpoint can declare an fp32 op — the
    MoE router's ``.float()`` cast — because a missing fp32 peak is *not* flagged
    the way a missing fp8 one is.
    """
    if peak is None:
        return HardwareSpec()
    quant = quant_peaks_for_sku(peak.name)
    return HardwareSpec(
        name=peak.name,
        peak_flops_fp16_per_s=peak.peak_flops,
        peak_flops_bf16_per_s=peak.peak_flops,
        peak_flops_fp8_per_s=quant.get("fp8", 0.0),
        peak_flops_fp4_per_s=quant.get("fp4", 0.0),
        # Falls back to the dataclass default when the SKU has no figure, which
        # is A100's 19.5 TF/s — correct for A100 and low for everything newer.
        peak_flops_fp32_per_s=quant.get("fp32", HardwareSpec.peak_flops_fp32_per_s),
        peak_mem_bw_bytes_per_s=peak.peak_bw_bytes_s,
        interconnect_bw_bytes_per_s=interconnect_bw_for_sku(peak.name),
        collective_latency_s=_first_match(_COLLECTIVE_LATENCY, peak.name, ()),
        arch=_first_match(_ARCH, peak.name, ""),
        memory_bytes=_first_match(_MEMORY, peak.name, 0.0),
    )


def _engine_model_facts(engine: Any) -> ModelFacts:
    """The model filter's facts for the model this engine serves (ENG-168, ENG-225).

    The HF config gives each fact; where vLLM decides for itself, its own answer
    wins: ``model_config.is_moe`` (what the run record reads) and
    ``model_config.use_mla`` (vLLM picks MLA from a model-type list, so the
    config alone can't say "not MLA"). Anything unread stays ``None``.
    """
    if engine is None:
        return ModelFacts()
    from gitm.tracer.vllm_stats import engine_config_value

    hf = _engine_hf_config(engine)
    facts = facts_from_config(hf) if hf is not None else ModelFacts()
    flags = {f: engine_config_value(engine, "model_config", attr)
             for f, attr in (("is_moe", "is_moe"), ("is_mla", "use_mla"))}
    return replace(facts, **{f: v for f, v in flags.items() if isinstance(v, bool)})


def _engine_hf_config(engine: Any) -> dict[str, Any] | None:
    """The engine's HF config as a plain dict, or ``None``."""
    from gitm.tracer.vllm_stats import engine_config_value

    hf = engine_config_value(engine, "model_config", "hf_config")
    if hf is None:
        return None
    try:
        return dict(hf if isinstance(hf, dict) else hf.to_dict() if hasattr(hf, "to_dict") else vars(hf))
    except (TypeError, ValueError):
        return None


def _engine_launch(engine: Any) -> dict[str, Any]:
    """The launch's layout and memory budget; each is ``None`` when it can't be read."""
    if engine is None:
        return {}
    from gitm.tracer.vllm_stats import engine_config_value

    def positive(section: str, field: str) -> Any:
        v = engine_config_value(engine, section, field)
        return v if isinstance(v, int | float) and not isinstance(v, bool) and v > 0 else None

    ep = engine_config_value(engine, "parallel_config", "enable_expert_parallel")
    return {"tensor_parallel_size": positive("parallel_config", "tensor_parallel_size"),
            "data_parallel_size": positive("parallel_config", "data_parallel_size"),
            "pipeline_parallel_size": positive("parallel_config", "pipeline_parallel_size"),
            "expert_parallel": ep if isinstance(ep, bool) else None,
            "gpu_memory_utilization": positive("cache_config", "gpu_memory_utilization")}


_HF_DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def _engine_weights_per_rank(engine: Any) -> Callable[[int, int, int], float | None] | None:
    """Per-rank weight bytes for a layout, from the planner's model of this checkpoint.

    ``None`` when the planner can't build a spec from the config; the function
    returns ``None`` for a layout the planner rejects.
    """
    hf = _engine_hf_config(engine) if engine is not None else None
    if hf is None:
        return None
    from gitm.planner.registry import spec_from_hf_config, text_config, weights_per_rank

    # An unquantized checkpoint is served at the engine's dtype (--dtype), not the
    # one it was saved in. A quantized one keeps its format.
    launch = _HF_DTYPES.get(_engine_dtype(engine) or "")
    if launch and not (hf.get("quantization_config") or text_config(hf).get("quantization_config")):
        at = {"torch_dtype": launch, "dtype": launch}
        hf = {**hf, **at}
        if isinstance(hf.get("text_config"), dict):
            hf["text_config"] = {**hf["text_config"], **at}
    try:
        spec = spec_from_hf_config(hf)
    except (TypeError, ValueError, KeyError, NotImplementedError):
        return None

    def per_rank(tp: int, ep: int, dp: int) -> float | None:
        try:
            return weights_per_rank(spec, ShardingConfig(tp=tp, ep=ep, dp=dp))
        except (TypeError, ValueError, ZeroDivisionError):
            return None

    return per_rank


def _engine_dtype(engine: Any) -> str | None:
    if engine is None:
        return None
    for path in ("model_config.dtype", "dtype"):
        obj: Any = engine
        for attr in path.split("."):
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None:
            s = str(obj).lower()
            for dt in ("bfloat16", "bf16", "float16", "fp16", "float32", "fp32"):
                if dt in s:
                    return {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(dt, dt)
    return None


def _engine_kv_len(engine: Any) -> int | None:
    if engine is None:
        return None
    for path in ("cache_config.max_model_len", "model_config.max_model_len", "max_model_len"):
        obj: Any = engine
        for attr in path.split("."):
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, int):
            return obj
    return None


def build_planner_context(
    engine: Any = None,
    *,
    workload: str = "vllm-decode",
    num_gpus: int | None = None,
) -> PlannerContext:
    """Assemble the gate context + hardware peaks for this run.

    ``GITM_GPU_SKU`` overrides NVML (useful in CI / on a box without pynvml).
    """
    # Empty is unset. `GITM_GPU_SKU=` in a manifest or an exported-but-unset
    # shell variable arrives as "", which is not None — so every `is None` test
    # below would read it as an answer, skip detection, and leave the SKU to the
    # A100 default on a box NVML could have identified.
    engine = getattr(engine, "llm", engine)
    env_sku = (os.environ.get("GITM_GPU_SKU") or "").strip() or None
    # Settle the count first, from what is already in hand. What gates a
    # collective lever is whether *this run* has collectives, not what the box
    # holds — so an explicit count, then the engine's world size, before any
    # device is asked anything. Deciding this up front is also what keeps the
    # probes below from running for a value already known: with GITM_GPU_SKU
    # set and a live engine, nothing needs to be discovered at all.
    world = num_gpus or _engine_world_size(engine)

    # Only touch NVML if something it provides is actually missing.
    nvml_name = nvml_count = None
    if env_sku is None or world is None:
        nvml_name, nvml_count = _query_nvml()

    # NVML answers for NVIDIA alone, so ask torch where it did not — and only
    # for something still missing. The probe is not free: `get_device_name`
    # initialises a CUDA/HIP context, which is a side effect the planner should
    # not have when it already knows both answers.
    need_sku = env_sku is None and nvml_name is None
    need_count = world is None and nvml_count is None
    torch_name = torch_count = None
    torch_why = "torch not asked"
    if need_sku or need_count:
        torch_name, torch_count = _query_torch()
        torch_why = _torch_note(torch_name, torch_count)

    # kfd is read when no override is set and no name so far has a peak, or
    # when nothing has counted the box. A torch name alone does not settle it:
    # ROCm torch can say "AMD Radeon Graphics", or "", which prices nothing.
    counts = (world, nvml_count, torch_count)
    priced = any(peak_for_sku(name) for name in (nvml_name, torch_name))
    amd_name = amd_count = None
    if (env_sku is None and not priced) or all(c is None for c in counts):
        amd_name, amd_count = _query_amd()

    # The override, then the first name with a peak. Among the rest kfd's table
    # name comes first: it is the same on every run, so history keys the box
    # once however torch spelled it.
    names = (nvml_name, torch_name, amd_name)
    amd_listed = amd_name if amd_name in _AMD_DEVICE_NAMES.values() else None
    sku = (
        env_sku
        or next((x for x in names if peak_for_sku(x)), None)
        or next((x for x in (amd_listed, *names) if x), None)
    )
    if env_sku is not None:
        sku_source = "GITM_GPU_SKU"
    elif sku is not None and sku == nvml_name:
        sku_source = "NVML"
    elif sku is not None and sku == torch_name:
        sku_source = torch_why
    elif sku is not None:
        sku_source = "kfd topology"
    else:
        kfd_why = "no kfd topology" if amd_count is None else f"kfd saw {amd_count} GPU node(s)"
        sku_source = f"GITM_GPU_SKU unset; NVML gave no name; {torch_why}; {kfd_why}"
    # torch's 0 (every device masked) is an answer kfd must not overrule.
    n = next((c for c in (*counts, amd_count) if c is not None), None) or 1
    peak = peak_for_sku(sku)
    dtype = _engine_dtype(engine)
    kv_len = _engine_kv_len(engine)
    facts = _engine_model_facts(engine)

    gate = GateContext(
        workload=workload,
        dtype=dtype,
        hardware=sku,
        kv_cache_len=kv_len,
        num_gpus=n,
        has_collective=n > 1,
        has_interconnect=n > 1,  # refined later by NVLink/IB probe
        hbm_bytes=_query_nvml_memory(n),
        weights_per_rank=_engine_weights_per_rank(engine),
        **_engine_launch(engine),
        **asdict(facts),
    )
    return PlannerContext(gate=gate, peak=peak, sku=sku, num_gpus=n, sku_source=sku_source)

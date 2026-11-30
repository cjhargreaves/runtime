"""Per-phase ceilings from the planner, as a calibration manifest (ENG-214, ENG-238).

    python -m gitm.planner.phase_manifest --hf-config config.json --model Qwen/Qwen3-8B \\
        --revision b968826d9c46dd6066d109eabc6255188de91218 --chip "NVIDIA H200" \\
        --engine-version 0.31.0 --prompt-tokens 512 --output-tokens 32 -o ceilings.json

The workload is sequential: one request at a time (``max_num_seqs`` 1), each with a fixed
prompt and output length and no prefix reuse. That fixes every step the engine runs, so
each phase's ceiling is the planner's own step times summed, with nothing assumed about
how requests share a step:

* **prefill** is the prompt, in chunks of at most ``max_num_batched_tokens``, each chunk
  reading the context before it;
* **decode** is the ``output - 1`` steps after the prefill step, whose cache grows by one
  each step. vLLM emits the first output token from the prefill step, but the collector's
  generation counter counts all of them, so the decode ceiling is ``output`` tokens over
  the time of ``output - 1`` steps. At the ceiling the two phases' shares then add to one.

Per phase, the compute and HBM ceilings are the tokens over the summed compute time and
the summed memory time of every op. The ceiling itself is the tokens over the planner's
step time, each op's larger floor summed (:attr:`Graph.total_pred_s`). It binds on one
resource when every op does, and is ``mixed`` (below both parts) when some ops are
compute-bound and others memory-bound.

Peaks are the catalogue's for the chip: ``measured`` (ENG-135's calibration run, the
default) or ``vendor`` (datasheet). The dense graph prices one unsharded GPU, so the
GPU count is 1.

``config`` in the output is the run config the ceiling applies to. A run record matches
it by :func:`gitm.telemetry.calibration.config_hash`, so the run's harness must build
``baseline_config`` the same way (:func:`run_config`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gitm.planner.calibrate_peaks import default_catalogue_path, load_catalogue, match_sku_row
from gitm.planner.graph import Graph, predict_dense_graph, spec_from_hf_config
from gitm.planner.roofline import BatchConfig, HardwareSpec, ModelSpec

#: vLLM's own default, used when the config doesn't set it.
DEFAULT_MAX_BATCHED_TOKENS = 8192
_SLACK = 1e-9


def traffic(prompt_tokens: int, output_tokens: int) -> str:
    return f"sequential {prompt_tokens}-token prompts, {output_tokens} output tokens"


def run_config(model: str, revision: str, engine_version: str, engine_kwargs: Mapping[str, Any],
               prompt_tokens: int, output_tokens: int) -> dict[str, Any]:
    """The ``baseline_config`` a run of this workload records, and the manifest's config."""
    return {"model": model, "hf_revision": revision, "engine": "vllm",
            "engine_version": engine_version, "engine_kwargs": dict(engine_kwargs),
            "traffic": traffic(prompt_tokens, output_tokens)}


def hardware(chip: str, peaks: str = "measured", catalogue: Path | None = None) -> tuple[HardwareSpec, str]:
    """The chip's peaks from the catalogue, and where they came from."""
    cat = load_catalogue(catalogue or default_catalogue_path())
    row = match_sku_row(cat, chip)
    if row is None:
        raise LookupError(f"no catalogue row for {chip!r}")
    if peaks == "measured":
        src = row.get("measured") or {}
        if not src:
            raise LookupError(f"{row['sku']} has no measured peaks in the catalogue")
        where = f"measured peaks, catalogue run {src.get('run_id', '?')}"
    elif peaks == "vendor":
        src, where = row, "vendor datasheet peaks"
    else:
        raise ValueError(f"peaks must be measured or vendor, not {peaks!r}")
    need = ("peak_flops_fp16_per_s", "hbm_bw_bytes_per_s")
    if any(not src.get(k) for k in need):
        raise LookupError(f"{row['sku']} {peaks} peaks lack {[k for k in need if not src.get(k)]}")
    fp16 = float(src["peak_flops_fp16_per_s"])
    return HardwareSpec(
        name=chip,
        peak_flops_fp16_per_s=fp16,
        peak_flops_bf16_per_s=fp16,
        peak_flops_fp32_per_s=float(src.get("peak_flops_fp32_per_s") or 0.0),
        peak_flops_fp8_per_s=float(src.get("peak_flops_fp8_per_s") or 0.0),
        peak_flops_fp4_per_s=float(src.get("peak_flops_fp4_per_s") or 0.0),
        peak_mem_bw_bytes_per_s=float(src["hbm_bw_bytes_per_s"]),
        interconnect_bw_bytes_per_s=float(src.get("interconnect_bw_bytes_per_s") or 0.0),
        arch=str(row.get("arch") or ""),
        memory_bytes=float(row.get("hbm_capacity_bytes") or 0.0),
    ), where


#: Options that change how many steps a phase takes, or what one step computes. The planner
#: prices plain prefill chunks and one decode step per output token, so a run with any of
#: these set would be matched to a ceiling for work it didn't do. 1 is plain for the
#: parallel sizes; TP is checked on its own.
_STEP_CHANGING = ("speculative_config", "num_speculative_tokens", "speculative_model",
                  "num_scheduler_steps", "pipeline_parallel_size", "data_parallel_size",
                  "enable_expert_parallel")


def _plain(value: Any) -> bool:
    """Unset, off, or a size of 1."""
    if value is None or value is False or value == "" or value == {}:
        return True
    return not isinstance(value, bool) and isinstance(value, int) and value in (0, 1)


_DTYPE_NAMES = {"half": "float16", "fp16": "float16", "float16": "float16",
                "bf16": "bfloat16", "bfloat16": "bfloat16",
                "float": "float32", "fp32": "float32", "float32": "float32"}


def precision_overrides(hf_config: Mapping[str, Any], kwargs: Mapping[str, Any]) -> list[str]:
    """Engine kwargs that run the checkpoint at a precision other than the one it declares.

    The graph prices the checkpoint's own widths and the matching peaks, so a ``dtype`` that
    differs from its ``torch_dtype``, any ``quantization``, or a narrowed KV cache would be
    priced as work the run didn't do.
    """
    out = []
    dtype = kwargs.get("dtype")
    if dtype not in (None, "", "auto"):
        declared = str(hf_config.get("torch_dtype") or hf_config.get("dtype") or "bfloat16")
        if _DTYPE_NAMES.get(str(dtype).lower(), str(dtype)) != _DTYPE_NAMES.get(declared.lower(), declared):
            out.append(f"dtype={dtype!r} (the checkpoint is {declared})")
    if kwargs.get("quantization") not in (None, ""):
        out.append(f"quantization={kwargs['quantization']!r}")
    if kwargs.get("kv_cache_dtype") not in (None, "", "auto"):
        out.append(f"kv_cache_dtype={kwargs['kv_cache_dtype']!r}")
    return out


def prefill_steps(prompt_tokens: int, chunk: int) -> list[BatchConfig]:
    if chunk <= 0:
        raise ValueError(f"max_num_batched_tokens must be positive, not {chunk}")
    steps, done = [], 0
    while done < prompt_tokens:
        p = min(chunk, prompt_tokens - done)
        steps.append(BatchConfig(batch=0, kv_cache_len=0, prefill_tokens=p, prefill_context=done))
        done += p
    return steps


def decode_steps(prompt_tokens: int, output_tokens: int) -> list[BatchConfig]:
    # Step i reads the prompt and the i tokens generated so far.
    return [BatchConfig(batch=1, kv_cache_len=prompt_tokens + i) for i in range(1, output_tokens)]


@dataclass(frozen=True)
class PhaseCeiling:
    phase: str
    tokens: int
    steps: int
    compute_s: float
    memory_s: float
    step_s: float

    @property
    def compute_tok_s(self) -> float:
        return self.tokens / self.compute_s

    @property
    def hbm_tok_s(self) -> float:
        return self.tokens / self.memory_s

    @property
    def ceiling_tok_s(self) -> float:
        return self.tokens / self.step_s

    @property
    def binding(self) -> str:
        lower = min(self.compute_tok_s, self.hbm_tok_s)
        if self.ceiling_tok_s < lower * (1 - _SLACK):
            return "mixed"
        if self.compute_tok_s == self.hbm_tok_s:
            return "tie"
        return "hbm" if self.hbm_tok_s < self.compute_tok_s else "compute"

    def as_manifest(self) -> dict[str, Any]:
        return {"phase": self.phase, "compute_tok_s": self.compute_tok_s, "hbm_tok_s": self.hbm_tok_s,
                "ceiling_tok_s": self.ceiling_tok_s, "binding": self.binding,
                "tokens": self.tokens, "steps": self.steps, "measured": {}}


def _phase(phase: str, tokens: int, graphs: Sequence[Graph]) -> PhaseCeiling:
    for g in graphs:
        if g.has_fallback_peaks:
            raise ValueError(f"{phase}: an op was priced on a fallback peak; the ceiling would be wrong")
    return PhaseCeiling(
        phase=phase, tokens=tokens, steps=len(graphs),
        compute_s=sum(n.prediction.t_compute_s for g in graphs for n in g.nodes),
        memory_s=sum(n.prediction.t_memory_s for g in graphs for n in g.nodes),
        step_s=sum(g.total_pred_s for g in graphs),
    )


def phase_ceilings(model: ModelSpec, hw: HardwareSpec, prompt_tokens: int, output_tokens: int,
                   max_batched_tokens: int = DEFAULT_MAX_BATCHED_TOKENS) -> tuple[PhaseCeiling, PhaseCeiling]:
    if prompt_tokens < 1 or output_tokens < 2:
        raise ValueError("a decode ceiling needs at least 2 output tokens, and a prompt")
    pre = [predict_dense_graph(model, hw, b) for b in prefill_steps(prompt_tokens, max_batched_tokens)]
    dec = [predict_dense_graph(model, hw, b) for b in decode_steps(prompt_tokens, output_tokens)]
    return _phase("prefill", prompt_tokens, pre), _phase("decode", output_tokens, dec)


def build_manifest(hf_config: Mapping[str, Any], *, model: str, revision: str, chip: str,
                   engine_version: str, engine_kwargs: Mapping[str, Any], prompt_tokens: int,
                   output_tokens: int, peaks: str = "measured", catalogue: Path | None = None,
                   gpu_count: int = 1) -> dict[str, Any]:
    kwargs = dict(engine_kwargs)
    tp = int(kwargs.get("tensor_parallel_size", 1))
    if gpu_count != 1 or tp != 1:
        raise ValueError(f"the dense graph prices one unsharded GPU; got {gpu_count} GPUs, TP{tp}")
    if int(kwargs.get("max_num_seqs", 0)) != 1:
        raise ValueError("the ceiling assumes one request at a time; set max_num_seqs to 1")
    changed = sorted(k for k in _STEP_CHANGING if not _plain(kwargs.get(k)))
    if changed:
        raise ValueError(f"engine kwargs {changed} change the engine's steps, which the planner "
                         "doesn't model (it prices one plain step per token); no ceiling for them")
    overrides = precision_overrides(hf_config, kwargs)
    if overrides:
        raise ValueError(f"engine kwargs {overrides} change the precision the checkpoint runs at; "
                         "the planner prices its declared widths and peaks, so no ceiling for them")
    spec = spec_from_hf_config(dict(hf_config), name=model)
    if spec.dtype_bytes == 4:
        raise ValueError(f"{model} declares FP32 weights; the dense graph prices math at the FP16 "
                         "compute peak, so it has no FP32 ceiling")
    hw, where = hardware(chip, peaks, catalogue)
    chunk = int(kwargs.get("max_num_batched_tokens", DEFAULT_MAX_BATCHED_TOKENS))
    pre, dec = phase_ceilings(spec, hw, prompt_tokens, output_tokens, chunk)
    config = run_config(model, revision, engine_version, kwargs, prompt_tokens, output_tokens)
    return {
        "source": "gitm.planner.phase_manifest: the dense planner graph, generated, not hand-edited.",
        "chip": chip,
        "gpu_count": gpu_count,
        "driver_version": None,
        "runtime_version": None,
        "ceiling_method": (f"planner dense roofline ({where}): per-op larger of compute and HBM "
                           f"time, summed over each phase's steps"),
        "config": config,
        "runs": [{"run_id": f"planner-{model.split('/')[-1].lower()}-{prompt_tokens}x{output_tokens}",
                  "measured_at": None, "phases": [pre.as_manifest(), dec.as_manifest()]}],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gitm.planner.phase_manifest",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--hf-config", type=Path, required=True, help="the checkpoint's config.json")
    parser.add_argument("--model", required=True, help="Hugging Face id, as the run records it")
    parser.add_argument("--revision", required=True, help="the checkpoint revision the run serves")
    parser.add_argument("--chip", required=True, help='GPU name as nvidia-smi gives it, e.g. "NVIDIA H200"')
    parser.add_argument("--engine-version", required=True)
    parser.add_argument("--engine-kwargs", type=json.loads,
                        default={"tensor_parallel_size": 1, "max_num_seqs": 1, "max_num_batched_tokens": 4096},
                        help="JSON, as the run passes them to vLLM")
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--peaks", choices=("measured", "vendor"), default="measured")
    parser.add_argument("--catalogue", type=Path, help="default: the packaged catalogue.yaml")
    parser.add_argument("-o", "--out", type=Path, help="default: stdout")
    args = parser.parse_args(argv)
    try:
        manifest = build_manifest(
            json.loads(args.hf_config.read_text(encoding="utf-8")), model=args.model,
            revision=args.revision, chip=args.chip, engine_version=args.engine_version,
            engine_kwargs=args.engine_kwargs, prompt_tokens=args.prompt_tokens,
            output_tokens=args.output_tokens, peaks=args.peaks, catalogue=args.catalogue)
    except (LookupError, ValueError) as e:
        print(f"phase_manifest: {e}", file=sys.stderr)
        return 2
    text = json.dumps(manifest, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

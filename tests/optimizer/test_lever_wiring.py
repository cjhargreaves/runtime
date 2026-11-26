"""ENG-204: every vLLM lever in library.yaml is picked up for interventions.

A lever can carry every field and still never run: the loop has to load it for
the workload, find its knob on the engine, expand it into a candidate with a
value, and not gate it out on every GPU the team runs. No GPU and no vLLM
needed.
"""

from __future__ import annotations

import itertools

import yaml

from gitm.agents.policy import Policy, select_interventions
from gitm.kernels.library import _library_path, load_library
from gitm.optimizer.preconditions import GateContext
from gitm.optimizer.vllm_knobs import expand_relative_candidates, resolve_knob
from gitm.tracer.schema import KernelEvent, Trace

#: Levers whose current value the loop cannot read yet, with the reason.
_KNOWN_GAPS = {
    # No engine path in vllm_knobs. vLLM 0.33 keeps it on UVAOffloadConfig
    # (vllm/config/offload.py); where older versions keep it is not checked.
    "cpu_offload_gb_4": "knob cpu_offload_gb is not in vllm_knobs",
}

#: Every workload a lever may name. A typo here means no loop ever loads it.
_WORKLOADS = {"vllm-decode", "sglang-decode"}

_GPUS = ("NVIDIA H200", "NVIDIA B200", "AMD Instinct MI300X", "AMD Instinct MI355X")
#: What the engine can report as the run dtype. fp8 is never one of them.
_DTYPES = ("bf16", "fp16")

#: Selection may still turn a lever down for these. That is policy, not wiring.
_POLICY_REASONS = ("policy.", "safety.")


def _trace() -> Trace:
    event = KernelEvent(name="void gemm_kernel", start_ns=0, end_ns=1000, stream_id=7,
                        device_id=0, correlation_id=1)
    return Trace(workload_id="vllm-decode", fingerprint="fp", run_id="r", device_count=1,
                 vendor="nvidia", captured_at_ns=0, duration_ns=1000, events=[event])


def _unwired(specs) -> dict[str, str]:
    """Lever name -> why the loop would not pick it up."""
    out: dict[str, str] = {}
    for spec in specs:
        missing = [k for k in spec.knob_values if resolve_knob(k) is None]
        if missing:
            out[spec.name] = f"knob {', '.join(missing)} is not in vllm_knobs"
            continue
        candidates = expand_relative_candidates(spec, None)
        if not candidates or any(v is None for c in candidates for v in c.knob_values.values()):
            out[spec.name] = "expands to no candidate with a value"
            continue
        why = _gated_out_everywhere(candidates)
        if why:
            out[spec.name] = why
    return out


def _gated_out_everywhere(candidates) -> str | None:
    """The rejection, if selection turns the lever down on every team GPU."""
    why = None
    for gpu, dtype in itertools.product(_GPUS, _DTYPES):
        ctx = GateContext(workload="vllm-decode", dtype=dtype, hardware=gpu, num_gpus=8,
                          has_collective=True, has_interconnect=True)
        ranked = select_interventions(_trace(), candidates, Policy(), ctx=ctx)
        reasons = [r.rejected_reason for r in ranked
                   if r.rejected_reason and not r.rejected_reason.startswith(_POLICY_REASONS)]
        if len(ranked) == len(candidates) and not reasons:
            return None
        why = f"rejected on every team GPU: {reasons or 'dropped'}"
    return why


def test_every_vllm_lever_is_picked_up():
    assert _unwired(load_library(workload="vllm-decode")) == _KNOWN_GAPS


def _odd_workloads(specs) -> dict[str, list[str]]:
    return {s.name: s.applicability.workloads for s in specs
            if not s.applicability.workloads
            or not set(s.applicability.workloads) <= _WORKLOADS}


def test_every_lever_names_a_workload_some_loop_loads():
    assert _odd_workloads(load_library()) == {}


def test_a_lever_with_no_workload_fails_the_check(tmp_path):
    raw = yaml.safe_load(_library_path().read_text())
    lever = next(e for e in raw["interventions"] if e["name"] == "async_scheduling")
    lever["applicability"]["workloads"] = []
    p = tmp_path / "library.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert _odd_workloads(load_library(p)) == {"async_scheduling": []}


def test_a_lever_no_team_gpu_passes_fails_the_check(tmp_path):
    raw = yaml.safe_load(_library_path().read_text())
    lever = next(e for e in raw["interventions"] if e["name"] == "async_scheduling")
    lever["applicability"]["requires_hardware"] = ["A100"]
    p = tmp_path / "library.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert _unwired(load_library(p, workload="vllm-decode"))["async_scheduling"].startswith(
        "rejected on every team GPU")


def test_a_lever_with_an_unknown_knob_fails_the_check(tmp_path):
    raw = yaml.safe_load(_library_path().read_text())
    lever = next(e for e in raw["interventions"] if e["name"] == "async_scheduling")
    lever["knob"] = "not_a_vllm_knob"
    p = tmp_path / "library.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert _unwired(load_library(p, workload="vllm-decode"))["async_scheduling"] == (
        "knob not_a_vllm_knob is not in vllm_knobs")


def test_a_lever_with_no_value_fails_the_check(tmp_path):
    raw = yaml.safe_load(_library_path().read_text())
    lever = next(e for e in raw["interventions"] if e["name"] == "async_scheduling")
    del lever["value"]
    p = tmp_path / "library.yaml"
    p.write_text(yaml.safe_dump(raw))
    assert _unwired(load_library(p, workload="vllm-decode"))["async_scheduling"] == (
        "expands to no candidate with a value")

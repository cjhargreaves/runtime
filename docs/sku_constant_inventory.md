# H200 constant inventory

Where every H200-specific number lives today in the ceiling model, the
collector, and the lever library. Spec table (all six SKUs filled from
datasheets): [`gitm/planner/catalogue.yaml`](../gitm/planner/catalogue.yaml).
Hopper/Blackwell counter map: [`collector_counter_map.md`](collector_counter_map.md).
Live peak measurement (`gitm calibrate-peaks`): [`peak_calibration.md`](peak_calibration.md).

Ceiling rates are **per second**; traces use **nanoseconds**. Do not mix them
in the catalogue.

---

## Ceiling — all peaks in one file

[`gitm/planner/context.py`](../gitm/planner/context.py) is the source of truth.
Wired into `HardwareSpec` via `hardware_spec_for` (lines 389–420).

| Line | What | Value |
|---:|---|---|
| 47 | dense fp16/bf16 FLOP/s, HBM B/s | `989e12`, `4800e9` |
| 96 | fp8 / fp32 FLOP/s (no fp4 on Hopper) | `1979e12`, `67e12` |
| 114 | NVLink 4 B/s | `900e9` |
| 131 | arch tag | `"hopper"` |
| 149 | HBM capacity (SXM) | `141e9` |

These match the H200 SXM datasheet as **dense** peaks (NVIDIA’s page lists the
sparsity-doubled figures). SM count and L2 are not in the planner.

Same numbers also appear in a few tests and design notes; those are copies, not
a second source.

---

## Collector — nothing H200-specific

[`gitm/telemetry/collector.py`](../gitm/telemetry/collector.py) and the NVIDIA
backend are SKU-agnostic NVML. The only nearby constant is a global 1 Hz poll
(`interval_s = 1.0`, line 20).

---

## Levers — no H200 numeric ranges

[`gitm/kernels/library.yaml`](../gitm/kernels/library.yaml) uses shared relative
grids. Batch / KV / TP / PP are not derived from SKU peaks.

H200 only shows up in `requires_hardware` allow-lists on these levers
(search the lever `name:` — line numbers drift):

- `kv_cache_dtype_fp8`
- `attention_backend_flashinfer`
- `tensor_parallel_size_2`
- `pipeline_parallel_size_2`
- `enable_expert_parallel`

---

## Not in this inventory

[`deploy/h200/`](../deploy/h200/) node-health thresholds (thermals, `/dev/shm`,
etc.) are Slurm deploy gates — see [`h200_node_health.md`](h200_node_health.md).

# H200 constant inventory

Where every H200-specific number lives today in the ceiling model, the
collector, and the lever library. Spec table (all six SKUs filled from
datasheets): [`gitm/planner/catalogue.yaml`](../gitm/planner/catalogue.yaml).
Hopper/Blackwell counter map: [`collector_counter_map.md`](collector_counter_map.md).
Live peak measurement (`gitm calibrate-peaks`): [`peak_calibration.md`](peak_calibration.md).

Peak rates are **per second**; traces use **nanoseconds**. Do not mix them
in the catalogue.

---

## Ceiling — datasheet catalogue (not measured)

[`gitm/planner/catalogue.yaml`](../gitm/planner/catalogue.yaml) datasheet rows are
loaded by [`gitm/planner/sku_catalogue.py`](../gitm/planner/sku_catalogue.py) and
merged into [`gitm/planner/context.py`](../gitm/planner/context.py) at import.
`hardware_spec_for` builds the roofline `HardwareSpec`.

H200 has **no** remaining hardcoded peaks in the context fallbacks. Values
(identical to the former inventory):

| Field | Value |
|---|---|
| dense fp16/bf16 FLOP/s | `989e12` |
| HBM B/s | `4800e9` |
| fp8 FLOP/s | `1979e12` |
| fp32 FLOP/s | `67e12` |
| fp4 | none (`0.0` in spec) |
| NVLink 4 B/s | `900e9` |
| arch | `"hopper"` |
| HBM capacity (SXM) | `141e9` |

`measured:` in the catalogue is calibration-only — never wired into
`HardwareSpec` (would change residual floors / lever ranking).

Regression: [`tests/planner/test_h200_catalogue_identity.py`](../tests/planner/test_h200_catalogue_identity.py).

---

## Collector — nothing H200-specific

[`gitm/telemetry/collector.py`](../gitm/telemetry/collector.py) and the NVIDIA
backend are SKU-agnostic NVML. The only nearby constant is a global 1 Hz poll
(`interval_s = 1.0`).

---

## Levers — relative ranges (unchanged)

[`gitm/kernels/library.yaml`](../gitm/kernels/library.yaml) still uses shared
relative grids (`value_multiplier_grid`, fixed TP/PP=2). H200 only appears in
`requires_hardware` allow-lists on: `kv_cache_dtype_fp8`,
`attention_backend_flashinfer`, `tensor_parallel_size_2`,
`pipeline_parallel_size_2`, `enable_expert_parallel`.

---

## Not in this inventory

[`deploy/h200/`](../deploy/h200/) node-health thresholds (thermals, `/dev/shm`,
etc.) are Slurm deploy gates — see [`h200_node_health.md`](h200_node_health.md).

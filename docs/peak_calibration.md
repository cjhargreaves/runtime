# SKU peak calibration

`gitm calibrate-peaks` measures achievable peaks on the live GPU and compares
them to the matching row in [`gitm/planner/catalogue.yaml`](../gitm/planner/catalogue.yaml).

## What is measured

| Probe | Method | Catalogue field |
|---|---|---|
| Compute | Large square GEMMs (`torch.matmul`; FP8 via `_scaled_mm` when available), sizes ~4k–16k | `peak_flops_{fp16,fp8,fp4,fp32}_per_s` (bf16 folds into fp16) |
| HBM | Device-to-device `copy_` of multi-GB buffers; traffic = read + write (`2 * nbytes / t`) | `hbm_bw_bytes_per_s` |
| NVLink | Overlapping peer `copy_` on dual CUDA streams (`cuda:0`↔`cuda:1`, independent buffers) | `interconnect_bw_bytes_per_s` |

Dtypes whose datasheet peak is `null` (e.g. FP8 on A100, FP4 on Hopper) are
skipped. Interconnect is skipped with a note when fewer than two GPUs are
visible.

Ratios are `measured / datasheet` and only emitted when both sides are non-null.

## Outputs (`--out`)

- `peak_calibration.json` — sku, datasheet, measured, ratios, skipped dtypes,
  timestamps, `SLURM_JOB_ID`, minted `run_id`
- `peak_calibration.measured.yaml` — drop-in `measured:` block for the catalogue row

Stdout prints a summary table.

The packaged catalogue is not rewritten in-place (container installs are
read-only). After a successful run, paste the YAML snippet into the matching
SKU’s `measured:` block (or let CI do it from the artifact).

## Submit on H200

`--model` is required by `gitm-submit` today; use a placeholder slug:

```bash
./deploy/h200/gitm-submit run \
  --name peak-cal-h200 \
  --model unused/peak-cal \
  --gitm-ref <this-branch> \
  --max-hours 1 \
  -- gitm calibrate-peaks --out /out
```

Artifacts land under `/var/lib/gitm/results/<jobid>/`. Soft probe budget defaults
to 45 minutes (`--max-minutes`) so install + run stay under one hour.

## After the run

1. Confirm the job finished in &lt; 1h and JSON has non-null FP16/BF16, FP8,
   FP32, HBM, and NVLink measurements plus ratios.
2. Copy `peak_calibration.measured.yaml` into the H200 row’s `measured:` block
   in `catalogue.yaml` (keep the `run_id`).
3. Commit that catalogue update in a follow-up.

Measured peaks are **not** wired into `HardwareSpec` / `context.py` yet; this
harness only records them next to the datasheet.

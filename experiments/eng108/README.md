# ENG-108 · Kimi K2.6 interconnect ceiling

This replay is specific to Job 574 and verifies its frozen raw manifest. The job ran Kimi K2.6 on one 8×H200 node with tensor parallelism of eight and two sequential 512-token prompts. Each request generated 32 tokens. The prefill step produces the first output token, so the decode count is 62. The scheduler and CUPTI audits verify the same cold prompt work on all eight ranks.

| Phase | Steps | Scheduled tokens | Compute ceiling | HBM ceiling | NVLink ceiling | Tightest modeled limit |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Prefill | 2 | 1,024 | 100,857.18 | 31,992.97 | 160,939.77 | HBM |
| Decode | 62 | 62 | 95,212.64 | 791.17 | 19,047.70 | HBM |

Each rate is in scheduled tokens/s for its phase. The compute and HBM values use explicit peak inputs and a conditional streamed-weight model. The ENG-104 resource pricer takes the largest floor for each resource across all eight ranks on each step. Prefill uses the absorbed-MLA path from the pinned vLLM 0.31 backend and the source rule for queries of 512 tokens or fewer. The historical database record retains the earlier 102,874.23 prefill compute estimate. The replay uses 100,857.18. HBM and NVLink agree with the historical calculation. [ENG-104 method and source](https://github.com/GitM-Labs/runtime/pull/255)

## NVLink derivation

For each step, compute the before/after delta in each rank's TX and RX endpoint counter. NVML fields 140/141 report data plus protocol overhead in KiB. The probe uses the sum across active links on each GPU, so convert each delta to bytes with a factor of 1,024. Fields 138/139 give DATA deltas for the separate operation-model checks. [NVML field definitions](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlFieldValueEnums.html)

```text
step_floor_s = max_over_ranks(max(raw_tx_bytes / tx_capacity,
                                  raw_rx_bytes / rx_capacity))
phase_ceiling = phase_scheduled_tokens / sum(step_floor_s)
```

Defaults are 450 GB/s per GPU in each direction, interpreting the H200 SXM rating of 900 GB/s as full-duplex aggregate capacity. Pass custom TX and RX capacities in bytes/s with their source. Using the maximum permits overlap of the two directions and avoids treating TX and RX views of the same transfer as separate fabric transfers. The default phase floors are 6.363 ms for prefill and 3.255 ms for decode, summed over the sequential workload. With the observed bytes held fixed and symmetric endpoint capacity, the NVLink and HBM estimates would tie at about 89.45 GB/s in prefill and 18.69 GB/s in decode. These are sensitivity points, without a measurement of effective link rate. [H200 capacity reference](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html)

The observed collectives are a mix of ring AllGather, FlashInfer multicast and PyTorch multimem. The job's topology capture reports NV18 paths between every GPU pair. TP8 uses the whole HGX node, and the endpoint model assumes its non-blocking NVSwitch fabric and full-duplex GPU links. On a different topology, a constrained link, switch path or inter-node fabric can impose a tighter bound. A backend or routing change can also change the byte volume.

## Decode collective timing

| Job 574 batch-1 decode, 62 steps | Mean of per-step rank minima | Mean of per-step rank maxima |
| --- | ---: | ---: |
| CUPTI collective kernel occupancy | 0.861 ms | 1.668 ms |
| CUPTI non-collective kernel occupancy | 5.868 ms | 5.956 ms |
| CUPTI non-collective occupancy outside collective intervals | 5.851 ms | 5.945 ms |

On each GPU, union the CUPTI intervals of collective kernels and separately union the intervals of non-collective kernels. Total kernel union minus collective union gives the time occupied exclusively by non-collective kernels. Take the minimum and maximum across the eight ranks for each step, then average those extrema across steps. The replay writes all rank-step timings and bounds in `decode-timing.json` and the summary in the run record. Each decode rank-step has 123 FlashInfer collective kernels and one NCCL AllGather.

The largest collective union was below the smallest non-collective union in all 62 steps. HBM remains the tightest resource in the peak-rate model, with a 1.264 ms mean decode floor. Collective intervals can include synchronization and fused work and can overlap other kernels. The trace comparison leaves transport latency and the end-to-end bottleneck unclassified. [Yiming’s review](https://github.com/GitM-Labs/runtime/pull/292#pullrequestreview-5942290747)

## What the validation covers

- **Phase volumes.** The counter pass waits for GPU completion around each step and is excluded from throughput timing. Prompt hashes and scheduler positions associate it with the traced pass. On all eight ranks the summed RAW step bytes reconcile with independent whole-request and paired prefill/decode windows to within 2.39% in the worst comparison. The generated token IDs differ between passes. The comparison is qualified by scheduled work, shape and aggregate reconciliation. Content equivalence and tracer overhead are unverified.
- **NCCL coverage.** The audit matches 512 NCCL 2.30.7 profiler events to 512 traced AllGather calls and uses CUPTI intervals for execution duration. `nccl.coll.coverage = 1.0` applies to NCCL calls only. NCCL supplies one of 124 recognized collective kernels per decode rank-step. The ceiling uses **RAW endpoint counters**, which also cover traffic from FlashInfer and symmetric memory.
- **Timing.** Engine elapsed minus the attributed GPU kernel interval union is a per-rank residual. Host work, launch gaps, synchronization, and omitted activity can contribute. It is unsuitable as a direct communication duration.
- **Collector.** The shared read-back confirmed one run, one window, 384 DCGM rows, and 64 NCCL rows with matching window IDs and zero rows outside that window or unlinked. Yiming accepted the approximately 1 Hz co-sampling of NVLink, SM and DRAM in the DCGM load pass and the NCCL summaries by rank and phase. The updated timing is in the replay-generated record. The read-back is for the historical import. [Pamela’s read-back](https://linear.app/git-machine/issue/ENG-108#comment-a99cdc17-b077-4e1e-b4e2-7669114ecf87) · [Cadence review](https://linear.app/git-machine/issue/ENG-108#comment-056b3ac4-7087-45a6-ace7-15da033c9124)

## Replay

Download the raw Job 574 capture and exact probe source from ENG-108. The capture and source archives have SHA-256 `b44fd94edcedcd31e68e0dbbc8d0a5982f296d65361f9f7006628cc757c861ee` and `89d76e3189e6da211142cc7340bcc0da58b4bfd5f68428a1d9af6bb2293c7cd3`, respectively. The separate **Job 574 extended collective audit** attachment holds the per-op byte models, graph-replay joins, and their validation outputs. Its SHA-256 is `f3d40c708dff64cd452b7c524232be71c446dc61744206182c4ea8dd37eb10ca`. The replay here uses raw step counters for the ceiling and attributed CUPTI intervals for measured occupancy. [ENG-108 evidence and review](https://linear.app/git-machine/issue/ENG-108)

The HBM/compute comparison uses the work model and resource pricer from PR #255 pinned at `c91782880a8fdf1ab1dc8ac57e13d7c90f2ecc7c`. Supply a checkout at that commit. The example JSON provides nominal H200 SXM peaks, using the dense half of the advertised sparse BF16 rate rounded to match ENG-104. Supply another JSON with the same fields and an evidence string to use different peaks. Optional `by_rank` entries keyed by rank number override the defaults for individual GPUs. [NVIDIA specifications](https://www.nvidia.com/en-us/data-center/h200/)

Run from the repository root with Python 3.10+ and GitM's Python dependencies available.

```sh
python experiments/eng108/replay.py /path/to/extracted/eng108-probe \
  /path/to/new-results --eng104-checkout /path/to/pinned-eng104 \
  --peaks experiments/eng108/job574-nominal-peaks.json
```

The replay checks all 107 raw file hashes and writes the per-rank audits, per-step decode timing, phase comparisons, and local run record to the new directory. No GPU or database access is required.

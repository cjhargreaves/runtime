# ENG-250 · Collective latency (alpha) on 8×H200

The planner prices a collective as `alpha + bytes / interconnect bandwidth`.
`alpha` is measured per SKU, collective kind and world size, in
`_COLLECTIVE_LATENCY` in `gitm/planner/context.py`. A combination with no
measurement is uncalibrated, and `Graph.uncalibrated_collective_ops` names it.

| SKU | Kind | World | alpha | Source |
|---|---|---:|---:|---|
| H200 | all-reduce | 8 | 5.0 µs | Job 574, 7,560 batch-1 decode all-reduces |
| H200 | all-gather | 8 | 11.1 µs | Job 574, 62 batch-1 decode logits all-gathers: 12.38 µs median, less 1.27 µs of bytes at 450 GB/s |

## Method

Every rank runs the same collectives in the same order, so the k-th call of a
backend on each rank is the same collective. For each call:

1. Align it across ranks. Aligned calls end within about a microsecond of each
   other; a call whose ranks end more than 5 µs apart is dropped and counted.
2. Take the fastest rank's kernel time. That rank arrived last and waited
   least; the other ranks' extra time is skew, not the collective.
3. Take the median over calls, and report p10–p90.

`alpha` comes from the smallest message, where the bytes term is negligible, so
it does not depend on the bandwidth assumed.

## Results

Fastest rank per call, µs:

| Job | Backend / mode / phase | Message on the wire | Calls kept | Dropped | p10 | median | p90 |
|---|---|---:|---:|---:|---:|---:|---:|
| 574 | FlashInfer / graph / decode | 25 KB | 7,560 | 4 | 4.67 | **4.96** | 5.22 |
| 678 | multimem / graph / decode | 1.6 MB | 395,210 | 100,158 | 9.82 | **10.14** | 46.46 |

Both jobs are Kimi K2.6, TP8 on one 8×H200 node, vLLM 0.31: Job 574 at batch 1
(ENG-108 raw capture), Job 678 at batch 64. "Message on the wire" is the
ring-equivalent bytes per rank, `2 (n-1)/n × S`, which is what the planner counts.

## Replay

```sh
# Job 574: the ENG-108 raw capture, extracted
python experiments/eng250/measure_fastest_rank.py eng108 /path/to/eng108-probe

# Job 678, on gitmachine-2 (standard library only, ~30 GB, a few minutes)
python3 experiments/eng250/measure_fastest_rank.py shards /var/lib/gitm/results/678/trace.jsonl.31670*
```

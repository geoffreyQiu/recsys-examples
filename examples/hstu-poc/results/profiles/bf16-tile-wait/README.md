# Per-tile delivery in BF16 attention

The measured baseline changes the wait granularity on the same CPU-verbs no-relay transport. The whole-layer gate waits for the last chunk. The per-tile gate releases delivered KV in attention consumption order. Each case uses 4,096 history tokens and 256 candidates per user. The diagrams identify physical SM/CTA assignments, producer and consumer phases and actual publication token ranges.

| Model and batch | Request saving, µs | Layer 1 saving, µs | Timeline |
|---|---:|---:|---|
| S / 1 | 53.65 | 53.75 | [S/B1](b1/S/s-b1-4k-warpgroup-waits.pdf) |
| M / 1 | 85.26 | 84.66 | [M/B1](b1/M/m-b1-4k-warpgroup-waits.pdf) |
| L / 1 | 83.35 | 87.58 | [L/B1](b1/L/l-b1-4k-warpgroup-waits.pdf) |
| M / 4 | 82.7 | 84.7 | [M/B4](b4/m-b4-4k-warpgroup-waits.pdf) |

Request savings use uninstrumented controls. Lightweight entry/exit probes measure layer saving. The union of overlapping timestamp intervals measures a different quantity from critical-path latency saved. Each case retains timing controls, per-lane and per-replay waits, publication map and display-selected events. [B1 comparison](b1/comparison.csv) · [M/B4 controls](b4/wait-controls.csv) · [M/B4 publications](b4/m-b4-4k-kv-publications.csv)

Eos jobs 6834059 (B4) and 6838023 (B1) are archived under the project-relative paths `work/m4k-wait-trace/runs/6834059` and `work/b1-model-wait-trace/runs/6838023`. The acquisition and analysis directories preserve the original source preparation, hardware instrumentation, exporters and plotting code. [B4 source](../../../tools/plain_results/profiles/bf16-tile-wait/b4/) · [B1 source](../../../tools/plain_results/profiles/bf16-tile-wait/b1/)

[Indexed raw inputs and SHA-256 hashes](raw-index.csv)

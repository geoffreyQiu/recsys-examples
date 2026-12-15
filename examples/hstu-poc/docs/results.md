# Remote history KV for HSTU inference

The latency advantage of fetching history depends on the history length, the candidate count and the bytes sent per token. At fixed model, batch and history length, each additional candidate increases attention work while leaving the BF16 wire payload unchanged. Storing FP8 history roughly halves that payload. [Complete results PDF](results.pdf)

![Measured latency ratio as a function of history for Model M, batch four, four candidate-count and precision configurations](figs/candidates-m-b4.png)

At **four users and 4,096 history tokens per user**, each row below compares isolated requests from one campaign. Fetch uses CPU verbs, per-tile waits and no GPU relay. Larger ratios favor fetch. The points in the figure are physical measurements at the 12 histories shared by all four campaigns.

| Candidates per user | Stored history KV | Payload | Fetch | Full recompute | Recompute / fetch |
|---:|---|---:|---:|---:|---:|
| 256 | BF16 | 512 MiB | 10.916 ms | 7.354 ms | 0.67× |
| 1,024 | BF16 | 512 MiB | 10.964 ms | 8.989 ms | 0.82× |
| 2,048 | BF16 | 512 MiB | 11.200 ms | 10.969 ms | 0.98× |
| 1,024 | FP8 with scales | 260 MiB | 5.649 ms | 8.954 ms | 1.59× |

[BF16, 256](../results/bf16/c256/paired/cells.csv) · [BF16, 1,024](../results/bf16/c1024/matrix.csv) · [BF16, 2,048](../results/bf16/c2048/matrix.csv) · [FP8, 1,024](../results/fp8/c1024/breakeven/breakeven-matrices.csv)

---

## 1. Workload and timing

A request scores candidates for a batch of users. Full recompute embeds and projects history and candidate tokens in every HSTU layer. History attention is causal. Each candidate attends to the history and itself. With remote KV, the inference node computes candidate rows and fetches previously computed history K and V for every layer. A local hit, where shown, means the history KV is already on the inference GPU. [Model diagram](figs/hstu-model.png)

| Model | Layers | Hidden width | Attention heads × width | BF16 history KV per user token, all layers |
|---|---:|---:|---|---:|
| S | 3 | 512 | 4 × 128 | 6 KiB |
| M | 8 | 1,024 | 4 × 256 | 32 KiB |
| L | 8 | 2,048 | 8 × 256 | 64 KiB |

Two Eos H100 servers are connected by InfiniBand. One H100 SXM performs inference through its paired ConnectX-7 NIC. The peer supplies registered host memory. The host times a warmed, isolated CUDA Graph replay, from request issue to observed GPU score completion. Offline KV preparation, registration, graph capture, input staging and score readback are outside the timer. The six batch sizes correspond to 1, 2, 4, 8, 16 and 32 users per request.

## 2. Transfer and attention

| Implementation | Who issues the RDMA READs? | When can attention use the history? |
|---|---|---|
| Basic CPU verbs | Host posts to the NIC. | A preceding GPU wait releases the layer after all its history is ready. |
| CPU verbs, per tile | Host posts newest rows first, polls completions and publishes tagged progress into GPU memory with GDRCopy. | The attention producer checks progress before loading each needed tile. |
| Raw GDAKI, per tile | GPU posts work and rings the NIC doorbell. | A publisher warp polls NIC completion tickets and updates the progress word checked by attention. |

Per-tile publication can move attention work ahead of the last transfer. At M/B4/H4,096 with 256 candidates, changing just the wait threshold on the same CPU-verbs path saved **82.7 µs per request**. The observed overlap on one warpgroup can differ from time saved across the full request because other workgroups run concurrently. [Measured SM/CTA timeline](../results/profiles/bf16-tile-wait/b4/m-b4-4k-warpgroup-waits.pdf) · [Per-tile implementation](per-tile-walkthrough.md) · [RDMA mechanisms](rdma-101.md)

## 3. Reading the comparisons

A break-even cell divides measured recompute latency by measured fetch latency. A value above one favors fetch. The cause matrices hold the transport fixed to isolate the wire floor, local compute and delivery dependencies. The implementation matrices instead compare fetch variants against basic CPU verbs. Each campaign documents its timing statistics, controls and tie policy.

---

## 4. Plain-run latency

### 4.1 Recompute vs remote fetch

![256-candidate BF16 request cost per user versus history at batch sizes one and sixteen](figs/cost-per-user.png)

At 256 candidates, the cost per user of a sufficiently large BF16 fetch is essentially the wire time. For Model M each additional 1,024 history tokens adds 32 MiB per user, or about 0.675 ms at the hardware payload ceiling. Batching improves recompute efficiency and changes where it becomes faster to fetch.

![256-candidate BF16 break-even matrices for models S, M and L](figs/breakeven.png)

These are the original measured BF16 coarse grids. The dots show latency crossings. The dashed overlay estimates a capacity ceiling from bandwidth and batched compute. The original grid contains 214 physical fetch shapes. The 24,576- and 32,768-token L/B32 payloads exceeded the available memory in that campaign. The dense Model M, B4 CPU-verbs comparison brackets its upper crossing at 13,568–13,824 history tokens. [Dense S/M/L rooflines and measurement tables](../results/bf16/c256/roofline/README.md)

---

### Why a BF16 fetch can lose

![Cause matrix for the 256-candidate BF16 CPU-verbs per-tile workflow versus full recompute](figs/rdma-cause-map.png)

The payload size divided by **49.685 GB/s** gives the earliest possible arrival of the last byte. At M/B4/H4,096 the 512 MiB payload alone takes **10.806 ms**, already 3.452 ms longer than the measured 256-candidate recompute. At 2,048 candidates, that wire time fits narrowly inside the 10.969 ms recompute latency, but physical fetch takes 11.200 ms. The two ideal-delivery controls also lose there. Additional overlap has to respect the ordering between tile arrival, consumption and the remaining computation. [Paired BF16 measurements](../results/bf16/c256/paired/cells.csv) · [2,048-candidate controls](../results/bf16/c2048/cause-controls.csv)

| Candidates | Shapes compared | CPU per-tile fetch wins | Wire floor alone exceeds recompute | Other measured losses |
|---:|---:|---:|---:|---:|
| 256 | 214 | 68 | 136 | 10 |
| 1,024 | 216 | 132 | 63 | 21 |
| 2,048 | 216 | 176 | 10 | 30 |

At 1,024 and 2,048 candidates, both studies measure all 216 coarse shapes. Separate dense CPU-per-tile roofline sweeps cover 54 histories per batch for S, 49 for M and 58 for L. Short measurement intervals near equality can change the winner across allocations. [1,024-candidate six-figure report](../results/bf16/c1024/plain-c1024.pdf) · [2,048-candidate six-figure report](../results/bf16/c2048/plain-c2048.pdf)

---

### 4.2 The fastest RDMA implementation

![256-candidate BF16 fastest implementation relative to basic CPU verbs, including CPU-free variants](figs/best-impl.png)

At 256 candidates, **44 shapes** have a lower mean for raw GPU per-tile but fall within the 0.46% repeat-based tie margin of CPU verbs per-tile. The left column labels those cells with the CPU per-tile time and its improvement over basic. Raw GDAKI leads CPU per-tile beyond the margin at S/B1/H512, S/B1/H1,024, S/B2/H512 and M/B1/H512.

At 1,024 candidates, the three-implementation comparison selects basic / CPU tile / raw tile in **50 / 162 / 4** shapes. At 2,048 candidates the counts are **57 / 152 / 7** under the same display rule. Repeat variability rose to 1.45% at the 95th percentile in the 2,048-candidate small grid. The signed per-cell timings are available for other tie thresholds. [1,024-candidate matrix](../results/bf16/c1024/c1024-fastest.png) · [2,048-candidate matrix](../results/bf16/c2048/c2048-fastest.png)

---

## 5. FP8 history and fused BF16 attention

The remote store encodes each K or V head vector as E4M3FN bytes plus a separate FP32 scale per token and head. The GPU converts delivered tiles to BF16 inside attention. Depending on shape, each output CTA decodes its own tile or a helper CTA shares decoded data through Hopper distributed shared memory. Some shapes use both policies on different history segments. Decoded tiles stay on chip. Each query tile retains one owner, and the BF16 recompute control uses the same selected register budget as its paired fetch. [Implementation](../plain/README.md)

![Measured break-even of the fastest of three FP8 fetch transports and quota-matched BF16 recompute](../results/fp8/c1024/breakeven/fastest-of-three.png)

With 1,024 candidates, **the fastest of three fetch paths wins 418 of 450 shapes** (25 histories × six batches × three models). CPU per-tile wins 417. At its 33 losses, packed KV wire time alone fits inside recompute latency. With the 0.46% tie band, 417 cells display CPU per-tile, 25 raw per-tile and eight basic verbs. The three transports select identical decoders at 87 shapes. Elsewhere the comparison includes both transport and decoder effects. [Cause matrix](../results/fp8/c1024/breakeven/causes.pdf) · [Both break-even matrices](../results/fp8/c1024/breakeven/breakeven-matrices.pdf) · [Fastest vs basic verbs](../results/fp8/c1024/fastest/fastest-vs-basic.pdf)

---

## 6. Roofline and accuracy

![Model M batch-four FP8 fetch and BF16 recompute, measured and modeled speed versus per-request modeled HBM arithmetic intensity](../results/fp8/c1024/roof/m-b4-speed.png)

For each workflow, arithmetic intensity is useful Tensor Core FLOPs divided by modeled HBM reads and writes. Speed is the workflow’s useful FLOPs divided by its own request time. The model follows operator dependencies and permits per-tile overlap with RDMA. Within each operator independent resource service can overlap at peak rates. Measured fetch curves use CPU verbs per-tile throughout, including at shapes where raw GDAKI has a lower mean. The median achieved fraction of modeled speed is **87.1% for fetch** and **39.7% for recompute** across 450 shapes. The bound assumes ideal cache reuse and assigns zero service time to DSM copies. [All 18 rooflines](../results/fp8/c1024/roof/speed-rooflines.pdf) · [Speed and intensity data](../results/fp8/c1024/roof/speed-rooflines.csv)

On Model M, replacing BF16 history by independently quantized then decoded FP8 history changed the native BF16 attention output by **0.326% median relative L2** (maximum 0.520%). This isolates quantization error at one scale per token and head. Separate tests check the fused implementation against independently decoded FP8 inputs and exercise delayed KV publication. The weights are synthetic, so downstream ranking accuracy on trained models remains open. [Numerical validation and scale-grouping comparison](../results/fp8/c1024/accuracy/README.md)

---

## 7. Diagnosing the short-history gap

At B1, 1,024 candidates and histories of 512, 1,024 and 2,048, S and M fall far below the modeled speed on both workflows. Exposing a measured operator gap and explaining its cause require different controls.

| Observation | FP8 fetch | BF16 full recompute |
|---|---|---|
| End-to-end diagnosis | Moving real RDMA posting and delivery ahead of the timer saves 3.7–10.3 µs. The original request gaps are 223–779 µs. Most of the excess remains in local GPU execution. | The two projections contribute the largest measured operator gap in all six cases. They process history and candidates with below-peak GEMMs and separate normalization, activation, gating and copy kernels. |
| Attention parallelism | The 1,024 candidates occupy 32 output-owner CTAs. Helpers can prepare KV on other SMs, but the two math warpgroups for one output stay on its owning SM. | At the three histories, 48, 64 and 96 CTAs receive output work. Causal history queries have unequal amounts of work. A candidate CTA finishes math last in every observed layer. |
| M/H1,024 | Predelivery saves 4.6 µs per request. Fused attention and the projections contribute approximately 354 and 277 µs of the live-model gap across eight layers. | Both projections take 598 µs against 184 µs modeled. Attention contributes a further 202 µs of excess. Its longest CTA alone needs at least 20.1 µs of Tensor Core work at the model clock, versus 7.3 µs modeled and 32.4 µs measured per layer. |

FP8 helpers spend 3.39–3.70 µs per 32 KiB K or V plane in the probed load, conversion and shared-store region. Helpers run concurrently. Multiplying this time by the number of planes would overstate the exposed dequantization cost. In the BF16 recompute traces, S spends most consumer time in score scaling, masking, SiLU and casting. For M, QK and PV issue and completion form the largest measured consumer phase. Absolute timings come from the stock kernel. Sparse probes time operation groups, and detailed probes establish the order and overlap.

| Measurements | Report | Evidence |
|---|---|---|
| FP8 fetch | [Six-case operator and attention analysis](../results/profiles/fp8-fetch/fp8-b1-gap.pdf) | [Stock and ready-KV controls](../results/profiles/fp8-fetch/README.md) |
| BF16 recompute | [Six-case operator and attention analysis](../results/profiles/bf16-recompute/bf16-recompute-b1.pdf) | [Six CTA/SM timelines](../results/profiles/bf16-recompute/attention/attention-timelines.pdf) |

[Implementation and benchmark](../plain/README.md) · [Archive and capture provenance](archive.md)

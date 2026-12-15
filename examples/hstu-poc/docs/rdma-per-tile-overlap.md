# Overlapping remote KV fetch with attention in recommender inference

Customer B’s recommender uses a remote host-memory pool for its KV cache. Inference nodes have no local GPU or host KV cache. To score candidates, an HSTU request can recompute the user’s history or fetch its cached keys and values (K/V) over InfiniBand into GPU memory.

The POC benchmarks a direct RDMA implementation against **speed-of-light (SoL) request latency**, the bound set by peak hardware rates and data dependencies. We measure the fetch path directly on one H100 and one 400 Gb/s ConnectX-7 NIC, without integrating it into a serving framework or KV-cache library. With KV bytes and model output fixed, we vary when reads are posted and where the attention kernel waits.

## RDMA and attention across two layers

HSTU attention reads history newest first, so we post RDMA reads in that order. A **chunk** is the transfer unit. A **tile** is a block of attention work. Before loading a tile, the kernel checks that all chunks covering its K and V have arrived.

Each layer in this example has 384 history tokens. Within each layer, A covers tokens 257–384 (newest), B covers 129–256, and C covers 1–128. **L2-A** labels layer 2’s newest chunk. The NIC row shows when each chunk arrives in GPU memory. The GPU rows show when attention computes the tiles that use it. Intervals are schematic.

```text
Interval              |  1   |  2   |  3   |  4   |  5   |  6   |  7   |  8   |  9   |
NIC delivers K/V      | L1-A | L1-B | L1-C | L2-A | L2-B | L2-C |
GPU, whole-layer wait | wait | wait | wait | L1-A | L1-B | L1-C | L2-A | L2-B | L2-C |
GPU, per-tile wait    | wait | L1-A | L1-B | L1-C | L2-A | L2-B | L2-C |
```

At interval 4, the whole-layer schedule starts layer 1 while the NIC delivers layer 2. Per-tile waits also allow overlap **within** each layer. At interval 5, attention is already using L2-A while L2-B arrives.

## Posting and completion

| RDMA path | Who posts the reads? | How does attention see progress? |
|---|---|---|
| CPU ibverbs | The CPU posts the first layer before the CUDA graph launch and the rest just after. | A CPU worker polls completions and writes a request-tagged progress word into GPU memory via GDRCopy. |
| GPU-initiated RDMA (raw GDAKI) | The raw GDAKI posting graph runs on a side stream and issues the reads. | A publisher warp polls the completion queues in GPU memory and releases a tagged progress word. Attention acquires it before loading each tile. |

## Measured request latency

- Across 214 isolated-request configurations, CPU ibverbs with per-tile waits beat its fused whole-layer wait at 125 and tied at 89. Latency fell **0.8%** at the median and up to **9.5%**. With NCCL GIN-GDAKI, flushing each chunk step could double small-model request latency relative to its whole-layer wait. [HSTU measurements](results.md)
- For Model M, four users and 4,096 history tokens, a 512 MiB BF16 payload takes at least **10.806 ms** to deliver. Measured dense-sweep fetch takes **10.919 ms** and full recompute **7.366 ms**. Per-tile scheduling can hide part of delivery. The transfer floor still sets the outcome at this shape. [Dense roofline](../results/bf16/c256/roofline/README.md)
- Packing history K/V in FP8 reduces wire bytes and adds per-head scales and on-chip decoding. The final comparison keeps the BF16 attention output assignment and applies the same register policy to full recompute. [FP8 results](../results/fp8/c1024/README.md)

[Layer and tile publication schedules](figs/fetch-timeline.png) · [Posting and completion ownership](figs/fetch-who.png)

# Request and attention bounds for S/M at batch 1

The six cases use 1,024 candidate tokens, one FP32 scale per token per head for each FP8 history K and V, CPU verbs, and per-tile system-scope readiness without a GPU relay. Each [released roofline row](cases.csv) identifies the frozen decode policy and the uninstrumented kernel hash. All six reconstructed request latencies agree with the release to a relative tolerance of 10⁻¹².

## Where time goes in the ideal request

| Model / history | Published measured request, µs | Request SoL, µs | Payload at wire peak, µs | All fused attention incl. exposed waits, µs | Other request phases, µs | Fully ready attention per layer, µs |
|---|---:|---:|---:|---:|---:|---:|
| S / 512 | 267.55 | 40.41 | 32.65 | 21.34 | 19.07 | 2.34 |
| S / 1,024 | 308.98 | 73.06 | 65.29 | 53.98 | 19.07 | 3.70 |
| S / 2,048 | 361.54 | 138.35 | 130.58 | 119.27 | 19.07 | 5.87 |
| M / 512 | 914.17 | 182.71 | 171.48 | 61.35 | 121.36 | 4.68 |
| M / 1,024 | 1,133.43 | 354.19 | 342.95 | 232.83 | 121.36 | 7.41 |
| M / 2,048 | 1,415.56 | 697.14 | 685.90 | 575.78 | 121.36 | 11.75 |

The two additive columns are fused attention and the other request phases. Wire time overlaps both. The NIC starts 3.35 µs after request issue and streams each layer's history tail first at 49.684619 GB/s. In all six cases the modeled GPU-to-host completion is 4.41 µs (S) or 7.89 µs (M) after the last payload byte. Between the first and last byte the NIC also consumes HBM write bandwidth. A tagged update publishes 128 history rows. One such update releases one native 128-row S tile or two native 64-row M tiles. M at H2,048 privately decodes the newest 64 rows and shares the other 1,984. The other five configurations share every history tile.

The request model uses 989.4 TFLOP/s dense BF16, 3.35 TB/s HBM3, 33.454 trillion FP32 lane instructions/s and 3.865 trillion SFU lane operations/s. It assigns 1.2 µs to each host notification. Work and compulsory bytes overlap within the modeled operator. Its projection and output projection each bundle the associated normalization and pointwise operations. The model idealizes repeated packed reads through cache, numeric conversions, packing, DSM delivery and synchronization. Host graph calls, GPU kernel dispatch and gaps between actual launches require physical measurements. [Published methodology](../../../fp8/c1024/roof/roofline-method.md)

The per-layer and per-tile ledgers include two schedules. `wire` reproduces the published model. `ready` places every KV tile in GPU memory before the request and removes simultaneous NIC writes. It retains the same FP8 data format, dependency edges, decode policy, model bytes demanded by the GPU and hardware peaks. In the ready schedule later GPU work cannot hide an earlier network delay, which makes its attention duration comparable to an isolated ready-tag kernel replay. In the live request, a slower preceding kernel can allow more payload to arrive before attention starts. Differences between observed and ideal exposed wait can have either sign.

## How much work fits onto the 32 attention owners?

Batch 1 has eight 128-row query blocks for each of four heads. Each output tile stays on one CTA. In the fitted grid, 32 CTAs execute query math and 88 assist tile preparation and delivery across 15 clusters. Each math-owning CTA can execute on at most one SM. The two 128-thread math warpgroups of that CTA share its Tensor Cores. The published all-SM peak uses 132 SMs. The 32-owner tensor ceiling at that reference frequency is 239.85 TFLOP/s if owners issue continuously across 32 distinct SMs. No helper is counted as a math owner.

For a native query tile of 128 rows, key tile of N rows and head dimension d, QK and PV each issue 2 × 128 × N × d dense BF16 FLOPs. S uses N=128, d=128. M uses N=64, d=256. Both issue **8,388,608 FLOPs for a visited key tile per query owner**. Every history row is valid for every candidate. In the candidate region the diagonal mask retains one self-pair per candidate, while WGMMA still issues for every visited dense rectangle. The critical query owner can consequently have more rectangles to process than the average. At M/H1,024 the eight query blocks visit 2, 4, 6, 8, 10, 12, 14 and 16 candidate tiles, in addition to 16 history tiles each. The longest owner has 32 tile pairs to issue. [Per-owner counts](query_owners.csv)

| Model / H | Published ready-KV SoL, µs | 32-owner tensor floor, µs | Longest owner tensor floor, µs | Ready-KV graph measurement, µs |
|---|---:|---:|---:|---:|
| S / 512 | 2.34 | 6.99 | 10.07 | 29.06 |
| S / 1,024 | 3.70 | 13.99 | 17.91 | 41.78 |
| S / 2,048 | 5.87 | 22.94 | 26.86 | 58.18 |
| M / 512 | 4.68 | 13.99 | 20.14 | 46.18 |
| M / 1,024 | 7.41 | 27.98 | 35.81 | 70.96 |
| M / 2,048 | 11.75 | 45.89 | 53.72 | 104.15 |

The native target group size is one. A candidate at absolute row r can read every column below H and its own column r. The score mask removes earlier candidate columns while the causal mask removes later columns. The source applies these masks *after* issuing QK and calls PV on the dense tile. For a query block starting at candidate-local row q ≤ H the consumer walks backward through all candidate key blocks up to q+127 and into history. At q > H it visits the current block's diagonal candidate tiles, then jumps directly to history. This condition uses the local q index, while the score mask uses absolute row H+q. Consequently whole dead candidate rectangles are really skipped for q=640, 768, 896 at H512. For H1,024 and H2,048 the jump never fires. In Model M at H1,024 the q=896 owner issues 16 candidate tiles, two intersect the self-diagonal and 14 are entirely masked. All 16 history tiles are unmasked. The canonical source files beside all three exact release binaries were checked. Target group in the selected wrapper (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-followup/build/registers/j80pc8s8pushqfitinterleaved/matched.py:65`) · Jump predicate and K/Q offsets (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-followup/build/registers/j80pc8s8pushqfitinterleaved/objects/128/attn/hstu_hopper/hstu_fwd_kernel.h:177`) · Causal and target mask (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-followup/build/registers/j80pc8s8pushqfitinterleaved/objects/128/attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1141`) · QK, mask, SiLU and PV (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-followup/build/registers/j80pc8s8pushqfitinterleaved/objects/128/attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1329`) · Consumer tile walk (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-followup/build/registers/j80pc8s8pushqfitinterleaved/objects/128/attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1358`) · Mixed M/H2,048 variant (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-followup/build/boundary/bdqfitmr64/objects/128/attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1371`)

The 32-owner floor equals total issued attention FLOPs divided by 32 times the peak of one SM. The longest-owner floor equals its issued FLOPs divided by one SM's peak and accounts for the native schedule's imbalance. Both assume free inputs, no instruction stalls and continuously saturated Tensor Cores. Dividing 989.4 TFLOP/s by 132 gives 7.495 TFLOP/s per SM, equivalent to 4,096 dense BF16 FLOPs/clock at 1.830 GHz. These floors use the release clock convention. For an upper clock of f GHz the longest-owner floor in µs is the corresponding cycle count in [geometry.csv](geometry.csv) divided by 1,000 × f. The profiled device reports a 1.980 GHz clock-rate property. At that clock the six longest-owner floors are 9.31, 16.55, 24.82 µs for S and 18.62, 33.10, 49.65 µs for M. These imply 26.1–41.0% of the gap above the released ready SoL. A CUDA device property does not measure the instantaneous replay clock. [Device properties](../request/hardware.csv)

Relative to the fully ready all-SM SoL, the longest owner's compute alone establishes an additional **7.74–20.98 µs for S** and **15.47–41.97 µs for M**, depending on history length. At the release's clock this explains at least 29–45% of the observed ready-graph gap. The interval left after this bound includes partial issue efficiency, conversion, data movement, pipeline synchronization, cluster completion and replay overhead. Its attribution requires traces.

| Model / H | Ready measurement ÷ ready SoL | Geometry floor's excess as share of ready gap | Above longest-owner floor, µs |
|---|---:|---:|---:|
| S / 512 | 12.43× | 28.9% | 18.99 |
| S / 1,024 | 11.28× | 37.3% | 23.87 |
| S / 2,048 | 9.90× | 40.1% | 31.32 |
| M / 512 | 9.88× | 37.3% | 26.03 |
| M / 1,024 | 9.58× | 44.7% | 35.15 |
| M / 2,048 | 8.86× | 45.4% | 50.43 |

The share equals (longest-owner tensor floor − ready SoL) / (ready measurement − ready SoL). It describes the ready-kernel comparison at the common reference clock. Request-level accounting uses the live wire schedule and measured operator intervals.

The ready-KV measurements use the identical released binary SHA and exact runtime tile-selection policy, C=1,024, system-scope tagged wait mode 4, native Q strides and a prepublished completion tag. Isolated captured attention graphs reuse warmed input/output buffers. Each archive row is a median of CUDA event timing blocks with multiple graph replays. When several screens timed a shape, the table reports the median of their medians. The measurements include any inter-replay submission gaps inside a timing block. The per-receipt values, job IDs, counts, hashes and min/max spread are available in [released_ready_attention.csv](released_ready_attention.csv) and [geometry.csv](geometry.csv).

Job 6865624 supplies an independent check inside the actual full graph, prepublishing the same physical KV before starting each request. The median-duration Nsight request has mean per-layer attention **28.13, 39.94, 55.90 µs for S** and **44.53, 72.10, 107.26 µs for M**, in increasing history order. These are within 4.5% of the older isolated ready-graph measurements. [New request controls](../request/summary.csv)

## Reproduction and fields

From the workspace root run these scripts after exporting the request traces. The non-attention comparison also reads the recorded CUDA memcpy sizes and kinds from the raw Nsight SQLite files.

```sh
python3 work/fp8-b1-gap/model/ideal_schedule.py
python3 work/fp8-b1-gap/model/owner_geometry.py
python3 work/fp8-b1-gap/model/nonattention.py
```

- [nonattention.md](nonattention.md) compares the physical projection kernels, layer normalization, gating and output copy with the ideal fused operator times.
- [cases.csv](cases.csv) records released coordinates, binary identities and both schedules.
- [operations.csv](operations.csv) partitions each complete ideal request into disjoint intervals.
- [attention.csv](attention.csv) partitions every modeled fused attention call into candidate work, exposed publication wait, uncovered helper time after publication, history-owner service, aggregate-capacity tail and final output write. These components sum to each kernel duration.
- [tiles.csv](tiles.csv) records the ideal publication time, helper service, owner service and exposed owner waits for each native tile. Overlapping helper and owner intervals cannot be added.
- [operator_demand.csv](operator_demand.csv) records useful and scheduled FLOPs, modeled GPU HBM bytes and instruction demand. History FP32 demand reflects the selected sharing multiplicity. Total modeled HBM bytes equal the GPU bytes in this ledger plus one NIC deposit of the packed wire payload.
- [query_owners.csv](query_owners.csv) gives the candidate and history rectangles that each query owner visits. Counts repeat independently for each head.

# Why remote KV fetch loses below the plain-run break-even

Isolated HSTU inference on one H100 and one ConnectX-7 NDR link, with the KV pool in the other node’s host memory. The fetch arm is CPU verbs, four QPs, split posting, a GDRCopy progress word per layer, and system-scope tile waits inside attention. C is 256 candidates per user. All timings below refer to one B-user forward. [Explore any shape, kernel, or host call](casebook.html#M-1-4096) · [Side-by-side kernel and host-call breakdown for every shape](paired_breakdown.csv) · [All measured points](cells.csv)

The measured transport is fixed at `verbs.t4s.tile` across the entire sweep. Registration, connection setup, graph capture and population of the remote cache precede the request clock. The fetched payload contains both BF16 K and V for all users and all layers. The timing ends when the host observes the scored candidates. [Implementation choice and original break-even study](../../docs/results.md)

**Peak link bandwidth already explains most losses.** In the published grid this exact fetch implementation lost at 146/214 points. At **135/146**, sending the required bytes at the full **49.685 GB/s payload rate** would finish after the observed recompute forward. Even granting all 50 GB/s of raw signaling bandwidth to payload leaves 133 such losses. On the fresh same-pair sweep of those 214 shapes there were **146 losses, 136 proved by payload time alone**. These are signs of measured differences. The new wire floor exceeds recompute by more than 1% in 135 of the losing cases. [Counts and sensitivity](audit.json)

| Model | Original fetch losses | Original losses proved by wire time | Fresh fetch losses | Fresh losses proved by wire time |
|---|---|---|---|---|
| S | 49 | 42 | 49 | 43 |
| M | 51 | 50 | 51 | 50 |
| L | 46 | 43 | 46 | 43 |

Among the 10 fresh original-grid losses whose bytes could fit, both independent peak-delivery controls still favor recompute in 10 with the current candidate kernels. Short cases divide into two regimes. In one, cache staging and the cached forward already consume the savings. In the other, even perfect streaming leaves too much dependent candidate work at the end. The finer sweep tests whether a few microseconds can change the winner. [Per-case experiments and margins](root_causes.csv)

The sign of the physical fetch–recompute comparison reproduced at every one of the 214 original shapes.

For the 121 fresh losing original-grid shapes with at least 2 ms of wire time, the median interior observed rate is **49.56 GB/s**, with a 10th–90th percentile range of **49.55–49.57 GB/s**. This is the rate between progress observations, excluding initial posting and the GPU suffix. Dividing bytes by total request time measures a different quantity. [Per-shape worker measurements](timelines_us.csv)

Three comparisons answer different engineering questions. The strict payload floor grants fetch free posting, free notification, and free GPU compute. The empirical ideal-tile graph grants peak delivery from time zero and runs the real candidate kernels. The fully fused roofline also grants the GPU peak compute and memory rates. Keep the first two against measured recompute when deciding whether fixing RDMA software alone could reverse a result. [Margins and additive loss decomposition for every case](root_causes.csv)

## M / 1 user / 4,096 tokens

Each of the eight layers fetches 16 MiB of BF16 history K/V. The 128 MiB payload takes **2.701 ms** at peak. Actual fetch took **2.776 ms**, recompute **2.129 ms**, and the local-KV hit **1.184 ms**. Thus **572 of the 647 µs loss** is present before accounting for a single instruction of fetch software. The residual **75 µs** includes useful GPU work. With instantaneous compute and signaling the NIC would need at least **63.0 GB/s** of payload to tie this recompute result. The ideal-tile control, which actually executes the cached forward, took **2.746 ms** against **2.119 ms** of matched GPU recompute. [M/4K evidence](casebook.html#M-1-4096)

![Matched single-request GPU, transfer and host timelines for M/4K](m4k-timeline.png)

The two parts of the table use independent measurements on the same GPU. The native graph-node durations include waits inside attention. In the lower rows, the normal host clock and the CPU worker record posting and completion milestones. CPU and GPU lanes overlap.

| Time in µs | CPU verbs fetch | Recompute | Local KV hit |
|---|---|---|---|
| GEMM kernels | 115.2 | 609.5 | 108.4 |
| LayerNorm kernels | 64.4 | 212.1 | 65.6 |
| HSTU attention kernels, including any waits | 2,216.9 | 799.9 | 802.3 |
| Elementwise / copy kernels | 90.0 | 398.7 | 88.5 |
| Gather / scatter kernels | 54.6 | 15.0 | 53.7 |
| Graph gaps between GPU nodes | 60.4 | 94.1 | 58.9 |
| GPU span after final attention exits (nested interval) | 38.5 | 84.2 | 38.3 |
| Host pre_replay, including first-layer posting | 9.1 | 0.1 | 0.2 |
| Host graph replay call | 4.3 | 23.9 | 3.5 |
| Host post_replay, including remaining posts | 19.5 | 0.1 | 0.1 |
| Record completion event | 7.0 | 5.4 | 5.5 |
| GPU graph end to host-observed completion | 4.2 | 4.6 | 4.7 |

The measured fetch call chain is `VerbsKVSource.pre_replay → post_reads_tiled → plan_tiled / post_tiled_layers`, then `CUDAGraph.replay`, then `VerbsKVSource.post_replay → post_rest → post_tiled_layers`. For M/4K each layer reads K and V in 128-row steps. The lists contain 512 signaled RDMA READ work requests, submitted in 32 chained `ibv_post_send` calls across four QPs. In parallel, `worker_main → poll_tiled` polls up to 64 completion entries at a time and publishes contiguous progress through aligned 8-byte GDRCopy-mapped stores followed by an x86 store fence. The kernel waits on that word. Recompute and local hit launch the graph directly. The native timers bracket posting phases. They cannot separate library call CPU cycles from list construction inside each phase. [Measured transport source](../../csrc/verbs_kv.cpp) · [Host dispatch source](../../hstu_poc/kvsource.py)

The host trace leaves **20.8 µs** before first publication in excess of its byte time and **-2.4 µs** of excess between the first and final publications. The unmodified local graph still executes **38.3 µs** of dependent GPU work after its last attention exits. Physically faster completion notification can move the start of that work. The current graph still needs the final output projection and scoring head. A comparison charging all attention time to math would also count time that its resident thread blocks spend waiting for the next KV tile.

In the native diagnostic timeline the request thread begins posting at **3.1 µs**, finishes the first layer’s posts at **8.5 µs**, and finishes the rest at **32.7 µs** after issue. The worker first observes a CQE at **26.6 µs**. The interior 10–90% of progress runs at **49.49 GB/s**. The final publication is **18.4 µs** beyond the wire floor, followed by **53.2 µs** to output. Of that suffix, **6.8 µs** is before the last attention exits and **46.4 µs** follows it. Adding CPU post duration or transfer duration to GPU kernel time would count overlap twice. The worker timestamp is an observation after completion, not a hardware timestamp of a packet. [Host and transfer clocks](timelines_us.csv) · [Ordered kernel symbols and durations](kernels.csv.gz) · [Matched UVQK, attention and output kernels by layer](matched_kernel_ops.csv)

## Why the winner changes with history

KV traffic scales with B × history × layers × head width. Cached attention executes 256 candidate queries per user. Full recompute also projects every history token and evaluates causal history-to-history attention, with history × (history + 1) / 2 query–key pairs per user per layer. The higher recompute cost eventually outweighs the linear transfer. Batching can make recompute cheaper per user while the NIC still moves every user’s bytes.

For M/B1/4,096 the operator model counts 675.8 billion tensor FLOPs for recompute and 56.2 billion for fetch. Each remote byte saves 4,616 tensor FLOPs. At 14,336 tokens the same calculation gives 9,736 FLOPs saved per byte. A compute-heavy history makes caching *more* attractive as history grows. At 4K this GPU can finish all the arithmetic and memory work before a single NDR link can deliver the saved state. [Per-operator FLOP, HBM, SFU and instruction rooflines](modeled_operations.csv)

| Model / B / history | Fetch ms | Recompute ms | Wire ms | Fetch attention ms, waits included | Recompute attention ms | Recompute GEMMs ms |
|---|---|---|---|---|---|---|
| [M / 1 / 4096](casebook.html#M-1-4096) | 2.776 | 2.129 | 2.701 | 2.217 | 0.800 | 0.609 |
| [M / 1 / 12288](casebook.html#M-1-12288) | 8.198 | 7.994 | 8.104 | 7.604 | 4.177 | 1.534 |
| [M / 1 / 14336](casebook.html#M-1-14336) | 9.553 | 9.741 | 9.455 | 8.962 | 5.138 | 1.781 |
| [M / 1 / 16384](casebook.html#M-1-16384) | 10.909 | 11.634 | 10.806 | 10.288 | 6.194 | 2.016 |
| [M / 8 / 4096](casebook.html#M-8-4096) | 21.768 | 14.089 | 21.611 | 20.726 | 4.190 | 4.164 |

![Plain-run latency ratios and measured ideal tile arrivals by model and batch](break-even.png)

The table gives measured **upper-history crossover brackets**, in actual tokens. The left endpoint favors recompute and the right favors fetch. The blocked and rotating columns use the *same live graphs, inputs and real remote K/V*. Each uses isolated requests and includes the host issue-to-completion interval. The blocked protocol repeats one workflow on the GPU. The rotating protocol alternates all three workflows. Both protocols run twice, reversing arm order. Adaptive sampling resolves their observed crossings to 256 tokens. A repeated sign change can produce several brackets. [Brackets and endpoint margins for the execution-order test](order_crossings.csv) · [Full sweep across all batch sizes and ideal GPU control](crossings.csv)

| Model | B | Full sweep, untraced host | Same graph, blocked host | Same graph, rotating host | Ideal tile release vs full, GPU |
|---|---|---|---|---|---|
| S | 1 | 10,240–10,496 | 10,240–10,496 | 10,240–10,496 | 8,192–9,728, 9,984–10,240 |
| S | 8 | 12,800–13,056 | 13,056–13,312† | 14,336–14,592 | 13,056–13,312 |
| M | 1 | 13,056–13,312 | 13,056–13,312 | 16,640–16,896 | 13,056–13,312 |
| M | 8 | 13,824–14,080 | 14,336–14,592† | 16,128–16,384 | 14,592–14,848 |
| L | 1 | 8,192–8,448 | 8,192–8,448 | 10,240–10,496 | 8,192–8,448, 8,704–8,960 |
| L | 8 | 9,216–9,472 | 9,728–9,984 | 11,008–11,264 | 9,984–10,240 |

† At least one endpoint changes sign between the two reversed same-graph blocks. Its bracket describes the average of the two blocks. The CSV preserves both endpoint ranges.

### At the crossing, the recompute operating point matters

![Model M crossover under both execution orders. Shading spans the two reversed block measurements.](order-crossover.png)

| Model / B / history | Order | Fetch ms | Full ms | Fetch − full µs | SM MHz¹ | Power W¹ |
|---|---|---|---|---|---|---|
| [M / 1 / 4096](casebook.html#M-1-4096) | blocked | 2.775 | 2.135 | 640 | 1,980 | 474 |
| [M / 1 / 4096](casebook.html#M-1-4096) | rotate | 2.775 | 2.140 | 634 | 1,980 | 296 |
| [M / 1 / 14336](casebook.html#M-1-14336) | blocked | 9.551 | 9.775 | -225 | 1,770 | 561 |
| [M / 1 / 14336](casebook.html#M-1-14336) | rotate | 9.551 | 9.170 | 381 | 1,980 | 384 |
| [M / 1 / 16384](casebook.html#M-1-16384) | blocked | 10.907 | 11.622 | -715 | 1,736 | 539 |
| [M / 1 / 16384](casebook.html#M-1-16384) | rotate | 10.907 | 10.775 | 132 | 1,972 | 384 |
| [M / 8 / 14336](casebook.html#M-8-14336) | blocked | 75.941 | 75.940 | 1 | 1,680 | 640 |
| [M / 8 / 14336](casebook.html#M-8-14336) | rotate | 75.942 | 70.883 | 5,060 | 1,882 | 435 |

¹ NVML samples cover the timed recompute-only window for blocked runs and the whole mixed window for rotating runs. Values summarize both block orders. At M/B1/14,336 the fetch time is stable while recompute changes enough to reverse the winner. Both alternating blocks favor recompute and both single-workflow blocks favor fetch. The GPU event interval follows the host interval. The higher sampled clocks in the mixed window are consistent with the kernel timing change. This experiment leaves GPU clocks under normal power management, so it cannot isolate clock frequency from every other effect of prior work. M/B1/4,096 stays well inside the recompute-winning region under both protocols. [Host, CUDA event, score and telemetry evidence](same_graph_order.csv) · [Reversed block repeats](order_by_block.csv)

| Shape | Workflow | GPU span ms, blocked / rotating | Attention ms | GEMM ms | LayerNorm ms | Elementwise / copy ms |
|---|---|---|---|---|---|---|
| [M / 1 / 4096](casebook.html#M-1-4096) | verbs.t4s.tile | 2.614 / 2.581 | 2.215 / 2.183 | 0.116 / 0.114 | 0.065 / 0.065 | 0.090 / 0.090 |
| [M / 1 / 4096](casebook.html#M-1-4096) | recompute | 2.173 / 2.373 | 0.798 / 0.799 | 0.605 / 0.607 | 0.210 / 0.210 | 0.398 / 0.399 |
| [M / 1 / 14336](casebook.html#M-1-14336) | verbs.t4s.tile | 9.385 / 9.387 | 8.969 / 8.973 | 0.123 / 0.122 | 0.064 / 0.064 | 0.098 / 0.098 |
| [M / 1 / 14336](casebook.html#M-1-14336) | recompute | 9.816 / 9.250 | 5.500 / 5.120 | 1.872 / 1.776 | 0.692 / 0.634 | 1.440 / 1.407 |
| [M / 8 / 14336](casebook.html#M-8-14336) | verbs.t4s.tile | 75.775 / 75.770 | 74.921 / 74.868 | 0.300 / 0.317 | 0.118 / 0.127 | 0.212 / 0.224 |
| [M / 8 / 14336](casebook.html#M-8-14336) | recompute | 75.108 / 70.613 | 42.684 / 39.433 | 14.164 / 13.611 | 5.375 / 4.916 | 11.280 / 11.051 |

The order-specific Nsight capture repeats the comparison with the same real K/V and warmed graphs. Each cell contains blocked / rotating measurements. Graph span starts at the first GPU node. See the host table above for the unprofiled wall time. The underlying export includes all three workflows and the ordered host API calls for each. [Native layer-by-layer operators](order-native/matched_kernel_ops.csv) · [All native nodes](order-native/kernels.csv.gz) · [Host CUDA API sequence](order-native/cuda_host_timeline.csv)

For M/B1/14,336, the full-recompute GPU span falls by 566 µs under rotation. Its attention kernels account for 380 µs of that decrease, GEMMs for 96 µs, and layer normalization for 59 µs. The physical fetch GPU span changes by only 1.8 µs. This locates the winner reversal in the recompute kernels.

A separate counterfactual gives *both* workflows ideal GPU kernels, including perfect fusion, peak BF16/HBM throughput and full payload bandwidth. Its B=1 upper crossover is about **35,833 tokens for S, 33,911 for M, and 28,910 for L**. The S and M values extrapolate beyond the longest measured history of 32,768. At M/4K the recompute roofline is 0.707 ms. These projections measure what optimizing the GPU side of both workflows could change. [Hardware and operator model](../../docs/sol.md)

If both modeled workflows also pay zero fixed startup and return cost, the model favors recompute on **146/146 fresh losing original-grid shapes**. At M/B1/4,096 the resulting modeled times are 2.703 ms fetch and 0.705 ms recompute. This comparison assumes each operator attains its modeled tensor-core, SFU or memory limit and the prescribed layer order. Only the bytes-over-peak-link test above is independent of GPU implementation.

## The eleven original losses that wire time alone cannot settle

The first numeric column is the measured host difference for identical inputs, fetch minus recompute. The next four columns are paired GPU controls. The ideal Δ equals (local hit − full) + (all-ready gate − local hit) + (ideal gate − all-ready gate). This separates the saving from cached computation, the cost of changing the attention code path, and the exposed cost of even perfect tile delivery. The last three columns come from the physical transfer timeline. Bulk excess measures the first-to-last publication interval above the wire time for those bytes. CQ polling, out-of-order completions and coalesced progress can make a small interval residual negative. [Complete timelines for each row](casebook.html) · [Ideal-control samples](ideal_controls.csv) · [Same-input results](matched_inputs.csv)

| Model / B / history | Physical host Δ µs | Ideal GPU Δ µs | Local − full µs | Gate path µs | Delivery exposed µs | Start excess µs | Bulk excess µs | After final publication µs |
|---|---|---|---|---|---|---|---|---|
| [S / 1 / 512](casebook.html#S-1-512) | 11.5 | 6.5 | 4.0 | 2.5 | 0.0 | 13.1 | -4.2 | 131.6 |
| [S / 1 / 3072](casebook.html#S-1-3072) | 28.0 | 17.4 | -118.3 | 2.5 | 133.2 | 14.4 | -3.4 | 44.6 |
| [S / 1 / 8192](casebook.html#S-1-8192) | 40.4 | 29.1 | -525.9 | 2.6 | 552.4 | 16.5 | -1.5 | 45.8 |
| [S / 2 / 1024](casebook.html#S-2-1024) | 23.5 | 14.4 | -57.2 | 2.9 | 68.8 | 14.8 | -4.4 | 45.8 |
| [S / 2 / 12288](casebook.html#S-2-12288) | 77.9 | 10.0 | -2,395.1 | 3.5 | 2,401.6 | 31.0 | -4.6 | 49.5 |
| [S / 4 / 512](casebook.html#S-4-512) | 21.1 | 15.0 | -60.9 | 1.2 | 74.6 | 13.7 | -3.5 | 49.9 |
| [S / 4 / 12288](casebook.html#S-4-12288) | 340.3 | 137.4 | -5,295.9 | 4.7 | 5,428.6 | 39.5 | -0.9 | 53.8 |
| [M / 1 / 1536](casebook.html#M-1-1536) | 66.0 | 54.6 | -273.4 | 14.1 | 313.9 | 19.8 | -7.2 | 53.3 |
| [L / 1 / 1024](casebook.html#L-1-1024) | 25.1 | 15.8 | -590.0 | 32.8 | 573.0 | 30.1 | -17.0 | 60.3 |
| [L / 4 / 512](casebook.html#L-4-512) | 153.1 | 46.2 | -1,504.0 | 24.6 | 1,525.6 | 15.0 | 2.3 | 82.6 |
| [L / 8 / 512](casebook.html#L-8-512) | 377.5 | 187.5 | -3,236.2 | 24.4 | 3,399.3 | 20.5 | 5.2 | 118.9 |

**Compute-bound cached forward.** For S/B1/512, the wire floor is only 63.3 µs. The physical traces average 0.0 of 3 layers with a spinning data wait. The ideal-gated graph takes 174.4 µs and its all-ready twin 174.4 µs. Delivery is hidden. The measured local hit, host pre-post time, and later first attention explain why small launch or kernel costs can decide this case. Counting its entire 131.6 µs after publication as a transport penalty would misattribute candidate work already in progress. [Three timelines](casebook.html#S-1-512)

At this small shape, native gather/scatter kernels take 21.7 µs on fetch and 6.8 µs on recompute. Attention takes 50.8 vs 40.9 µs. Fetch saves time on GEMMs (29.3 vs 37.8 µs). Those opposing differences explain why eliminating a few microseconds of posting does not guarantee a win. [Native kernel groups](kernel_groups.csv)

**Exposed bytes and final-layer work.** At S/B1/8,192 the wire floor leaves only 23.9 µs before the primary recompute finishes. After the actual final publication the forward still takes 45.8 µs. Keeping the real candidate kernels and forcing peak tile delivery gives 1,050.3 µs versus 1,021.2 µs in the paired GPU control. Infer the size of a signaling optimization from the posting and publication lanes. The useful output block, head and final attention work still have to execute. [Paired layer and host clocks](casebook.html#S-1-8192)

**Near ties.** The last decimal in a crossing depends on host vs GPU boundaries, input fixture, and run-to-run timing. The control’s all-ready vs unmodified-local difference measures its change in instruction path. Near that difference, a sign from the ideal gate is evidence about this implementation and measurement, not proof that every possible software schedule loses. [Per-cell all-ready calibration](ideal_controls.csv)

### Independent peak-link control with the production attention binary

A single pre-launched GPU thread publishes sequence-tagged tile credits to GPU memory on the ideal byte schedule. The original CPU-verbs mode-4 attention kernel reads these credits with the same system-scope acquire and the same tile order as a real fetch. The forward’s GPU timer starts the synthetic link. No CPU posts or CQ worker run. All-ready uses the same stock kernel and pre-published credits. Every score matches full recompute. A GPU thread occupies resources during synthetic delivery, and its observed release lag is recorded. This provides a second estimate with a different source of measurement error from the in-attention timer. [All stock-binary measurements and release errors](stock_ideal.csv)

| Shape | In-attention timer Δ µs | Stock consumer Δ µs | Stock all-ready − local µs | Median worst tile lag µs | Median last tile lag µs |
|---|---|---|---|---|---|
| [M / 1 / 4096](casebook.html#M-1-4096) | 627.0 | 637.1 | 32.6 | 1.97 | 1.49 |
| [S / 1 / 512](casebook.html#S-1-512) | 6.5 | 9.3 | 3.5 | 1.66 | 1.52 |
| [S / 1 / 3072](casebook.html#S-1-3072) | 17.4 | 22.4 | 2.6 | 1.75 | 1.52 |
| [S / 1 / 8192](casebook.html#S-1-8192) | 29.1 | 35.0 | 4.3 | 1.72 | 1.50 |
| [S / 2 / 1024](casebook.html#S-2-1024) | 14.4 | 16.2 | 2.6 | 1.70 | 1.50 |
| [S / 2 / 12288](casebook.html#S-2-12288) | 10.0 | 14.5 | 3.0 | 1.99 | 1.48 |
| [S / 4 / 512](casebook.html#S-4-512) | 15.0 | 15.9 | 3.6 | 1.74 | 1.50 |
| [S / 4 / 12288](casebook.html#S-4-12288) | 137.4 | 100.3 | 1.9 | 2.36 | 1.48 |
| [M / 1 / 1536](casebook.html#M-1-1536) | 54.6 | 59.3 | 13.9 | 1.94 | 1.47 |
| [L / 1 / 1024](casebook.html#L-1-1024) | 15.8 | 15.8 | 30.5 | 2.04 | 1.50 |
| [L / 4 / 512](casebook.html#L-4-512) | 46.2 | 55.6 | 24.3 | 2.24 | 1.49 |
| [L / 8 / 512](casebook.html#L-8-512) | 187.5 | 140.3 | 31.9 | 2.03 | 1.50 |

Both independent peak-delivery controls still favor recompute in all eleven original headroom cases.

At L/B1/1,024 the in-attention timer loses by 15.8 µs while changing its all-ready attention path costs 32.8 µs. The stock binary yields 1,405.2 µs for peak-paced fetch against 1,389.4 µs for full recompute, with a median final-tile release lag of 1.50 µs. The two experiments measure what these kernels can achieve with idealized arrivals. Only the payload floor proves an implementation-independent loss. [L/B1/1,024 kernel and host comparison](casebook.html#L-1-1024)

Across all 282 freshly measured shapes, 16 physical fetch losses leave headroom under the byte floor. At 3 of these, at least one ideal-delivery control makes fetch faster. Both controls make fetch faster at 1. This is the region where transport software and scheduling could change the winner on the present GPU. [Every shape and residual component](root_causes.csv)

| Shape | Actual host Δ µs | In-attention timer Δ µs | Stock consumer Δ µs | First-publication excess µs | Bulk excess µs | Exposed suffix µs |
|---|---|---|---|---|---|---|
| [S / 1 / 9728](casebook.html#S-1-9728) | 8.7 | -0.9 | 2.3 | 17.1 | -1.1 | 46.3 |
| [S / 1 / 9984](casebook.html#S-1-9984) | 7.7 | 1.2 | -3.2 | 18.2 | -0.9 | 45.8 |
| [S / 1 / 10240](casebook.html#S-1-10240) | 3.7 | -4.2 | -3.6 | 16.7 | -0.8 | 46.4 |

At S/B1/10,240 both controls reverse the physical result by about four microseconds. The two neighboring lengths change sign in only one control each. These are measured possibilities for a faster physical implementation. A gain that small would need physical validation against the same recompute block. [Per-request control distributions](stock_ideal.csv)

## What was measured

- One matched H100/GPU-0 and CX-7/mlx5_0 pair on two Eos nodes, four QPs, C=256, isolated graphs. The two-node allocation was 6781887. The base grid has 214 feasible S/M/L × B × history points. The new campaign measured **282 distinct shapes**, with **56,796 untraced forwards** over the three arms and **8,634 diagnostic forward timelines**. [Raw study and drivers](../../tools/plain_sol/) · [Replay instructions](reproduction.md)

- The primary latency includes host issue, posting, graph replay, completion event, and host observation. Per case the table uses the median of independent block means for each arm on the same GPU. The two focused confirmations reverse workflow order. Per-request samples, block means, and within-run variation are retained. Absolute extrema or signs at sub-percent margins are unsuitable as hardware limits. [Block measurements](run_blocks.csv)

- GPU operator stamps, the CPU-verbs worker, and host-call milestones come from a separate instrumented graph. Its GPU clock is mapped to host monotonic time anew for each cell. Additive tables use means over traces. Nsight Systems independently traces native kernels, copies, memsets, and CUDA calls of the ordinary graph, averaging three warmed replays per case and arm. Nsight can delay graph launch and change how much of the transfer overlaps attention. Use the lighter trace for host and critical-path attribution; use Nsight to identify actual kernels. [Layer clocks](layers_us.csv) · [Native CUDA API timeline](cuda_host_timeline.csv) · [Kernel names](symbols.csv)

- Each casebook entry aligns UVQK, attention, output and head kernels by model role and layer when their dependency order matches. Kernel implementations may use different launch dimensions for the two shapes of query work. The native graph-node listing keeps every additional gather, scatter, copy and normalization in execution order. Ordered CUDA host calls also retain every individual warmed replay. [All per-replay native host calls](cuda_host_samples.csv.gz)

- The original-format timing grid rotates eight user sets in the 40 GiB store and checks sampled KV words. A separate **76-shape** semantic control uses one scattered user set per shape, identical weights, IDs, positions and candidate actions, and actual K/V generated from those histories. Storage-side setup finishes before timing. It checks **all history K/V elements in every layer**, every fetched candidate score against the local hit, and against full recompute (largest absolute score difference **0**). All arms measure the same candidate output. This control keeps the positive/negative gap of each interleaved repeat. [Matched-input audit](matched_inputs.csv)

- For the empirical peak-wire intervention, the same HSTU graph reads pre-resident K/V. A GPU globaltimer deadline holds each reverse-order history tile until all its modeled bytes could have landed at 49.685 GB/s from time zero. There are no verbs posts, CQ polls, NIC startup latency, or CPU progress stores. Deadlines use the actual implementation’s chunk size and layer order. The primary ideal comparison times both workflows from their first GPU timestamp to their last. The all-ready control uses the same compiled gate with zero deadlines. This is a counterfactual on real GPU kernels, not a measured physical NIC transfer. [Timing and controls](ideal_controls.csv)

- The fixed-byte bound assumes one NDR link and the actual BF16 cache layout. One user moves 6,144 bytes per history token for S, 32,768 for M, and 65,536 for L across all layers. The lower bound is bytes divided by peak payload bandwidth. The per-request identity is wire time plus first-publication excess plus bulk excess plus the observed suffix. It is additive on the host/worker clock. The suffix may include computation that would exist for a local hit; the bulk residual can include observer effects. [Cell-level bytes, bounds and required bandwidth](cells.csv)

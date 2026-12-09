# Full recompute serving under a common p99 budget

The sweep used the six published history lengths and S, M and L. Each accepted point includes every arrival on every active stream in its latency check. Each server rebuilt the full history K/V needed for scoring from the incoming tokens and original model weights. The server used no cross-request history cache, filler kernels, or secondary workload.

![Throughput and GPU busy time by p99 budget](foreground_curves.png)

[Interactive curves and same-GPU controls](foreground_curves.html) · [All budgets, policies and supporting repeats](capacity.csv) · [PDF](foreground_curves.pdf)

The fastest verified configuration on the tested load grid is available for **1,111 of 1,566** model, history and p99-budget combinations. At 13 of the tightest combinations, the stock control was the only measured policy to pass. The policy table includes its capacity and GPU busy time at those budgets. Blank rows mark cutoffs. Each selected profile specifies the readout, scheduler, request limit and maximum batch size. GPU batch depth was two throughout. [Serving policy by p99 budget](serving_policy.csv)

## GPU utilization before saturation

The prior study had 244 supported model/history/budget combinations below 50% GPU busy. For their contributing arrival traces, the median fraction of the observation window with no live request was at least **89.3%**. Across all published points below 95% busy, even the largest difference between the time a request could have been outstanding and the measured GPU busy time was **1.54 percentage points**. This estimates dispatch headroom at the original arrivals and completions; faster inference can support a higher offered load. [Per-case dispatch headroom](dispatch_headroom.csv)

The published empty-time bound treats the interval until the first measured response as occupied, accounting conservatively for warm-up requests. In the new runs all starts and completions were available, so the no-request fraction uses the exact union of request lifetimes clipped to the measurement window. Among the 498 tuned points below 95% GPU busy, the time with a request outstanding exceeded GPU busy time by a median of 0.66 percentage points. The largest gap was 2.00 points for S at 1,024 tokens and a 0.7 ms budget. Both estimates include host completion handling and device sampling uncertainty. [Tuned request and GPU timing](tuned_dispatch_headroom.csv)

Among 575 points supported by both sweeps where the previous busy time was below 95%, **0 reached at least 99% GPU busy** and **0 reached 100%**. These counts describe p99 budgets; adjacent budgets can select the same measured runs. The new full grid and the published grid can select different rates. The contemporaneous comparison restricts both arms to identical offered rates, devices and arrival seeds: among 571 comparable tight-budget points, throughput rose by more than 5% at 372 and fell by more than 5% at 0. The median throughput change on that grid was +13.7%. [Performance by original utilization range](by_prior_utilization.csv)

At exactly the same offered rate and seed, 144 case/load groups had a majority of seeds stable in both arms. The median across those groups of the paired p99 change was -19.4%, and GPU busy time changed by -2.7 percentage points. [Matched same-load measurements](same_offered_load.csv)

These examples compare the highest supported rates on the common load grid. Each row uses the same p99 budget for stock and tuned inference.

| Model | History | p99 budget (ms) | Stock req/s | Tuned req/s | Stock GPU busy | Tuned GPU busy |
|---|---:|---:|---:|---:|---:|---:|
| S | 1,024 | 0.7 | 1,188.25 | 2,970.58 | 27.71% | 54.25% |
| S | 8,192 | 5 | 573.65 | 828.69 | 57.27% | 63.38% |
| L | 8,192 | 100 | 65.81 | 80.87 | 66.14% | 74.68% |
| L | 32,768 | 100 | 0.13 | 0.13 | 0.92% | 0.84% |

## 100 ms p99

Throughput is in requests/s per inference GPU. The last column is the fraction of the tuned point’s measurement window with zero requests live, including arrivals waiting in the host queue.

| Model | History | Published req/s | Tuned req/s | Published GPU busy | Tuned GPU busy | No live request |
|---|---:|---:|---:|---:|---:|---:|
| S | 1,024 | 10,885.77 | 11,776.56 | 98.8% | 98.9% | 0.0% |
| S | 2,048 | 6,158.87 | 6,516.60 | 98.6% | 98.6% | 0.1% |
| S | 4,096 | 2,885.03 | 3,148.81 | 99.2% | 98.3% | 0.5% |
| S | 8,192 | 1,173.74 | 1,499.57 | 98.9% | 98.9% | 0.3% |
| S | 16,384 | 411.50 | 561.89 | 95.3% | 97.0% | 2.2% |
| S | 32,768 | 114.74 | 168.51 | 83.8% | 92.3% | 7.1% |
| M | 1,024 | 2,240.20 | 2,358.99 | 99.5% | 98.7% | 0.1% |
| M | 2,048 | 1,138.87 | 1,225.10 | 99.2% | 98.4% | 0.2% |
| M | 4,096 | 545.73 | 575.15 | 98.7% | 98.7% | 0.8% |
| M | 8,192 | 220.44 | 239.16 | 96.5% | 92.8% | 6.5% |
| M | 16,384 | 59.67 | 68.95 | 66.0% | 71.2% | 28.0% |
| M | 32,768 | 8.22 | 10.49 | 27.2% | 31.6% | 67.9% |
| L | 1,024 | 843.42 | 892.08 | 98.4% | 97.4% | 1.6% |
| L | 2,048 | 440.74 | 475.43 | 96.3% | 97.5% | 1.9% |
| L | 4,096 | 205.61 | 216.31 | 94.2% | 91.9% | 7.3% |
| L | 8,192 | 70.71 | 84.83 | 71.8% | 78.7% | 20.7% |
| L | 16,384 | 14.64 | 17.81 | 35.6% | 40.8% | 58.7% |
| L | 32,768 | 0.29 | 0.29 | 2.1% | 1.9% | 98.1% |

[100 ms values and matched-control comparison](at_100ms.csv)

## What changed

1. The pilot compared stock graph submission against immediate submission of queued work. It also tested decoupled graph-capture variants. Fixed sequence positions can prepare their position embeddings once; each request still reads its token and action embeddings. Candidate-only readout rebuilds final-layer history K/V, computes the final-layer results needed by the scores, and omits unused history-row outputs. All earlier layers process the whole sequence. Other candidates kept the full attention or original projection shape. Pilots compared both input variants at each probed batch size with the original full-forward BF16 scores. Mismatching candidates were ineligible for promotion.
2. The first two-stream implementation had output mismatches in 313/500 two-stream screening runs. Both lanes owned separate CUDA graph pools, but captured using a shared capture stream. The repair explicitly captures the secondary graphs on their own persistent stream. A simultaneous mixed-batch stress check now validates both lanes at startup. The corrected two-stream screening had mismatches in 0/500 runs. Any mismatch during tuning removes the entire two-stream profile for that backend and case. [Correctness across iterations](screening_correctness.csv)
3. The tuner compared stock lead-time submission, immediate submission on one GPU stream, and dispatching bursts of ready foreground requests to a second CUDA stream. The second stream owns an independent CUDA graph workspace and completion event and shares read-only weights. The application can keep two batches outstanding in total. A completed request is timestamped on its own event even if another batch finishes later. All dispatch modes serve the same FIFO arrival sequence.
4. Two independent screening seeds determined the finalist in each load region for each case. The confirmation sweep used fresh seeds, repeated both arms on the same physical GPU and exactly matched arrivals at selected loads, and retained the verified stock option. Every group needed zero output errors across all its measured repeats. Raw pilot discrepancies by candidate (cases with a failed output check): {'positions': 0, 'queries': 0, 'queries_pos': 0, 'rows': 0, 'rows_pos': 0, 'stock': 0}. [Pilot results](pilot.json) · [Selected profiles](plans.json)

## Acceptance and telemetry

- One L/8,192 startup stress check interrupted a worker before it served the affected configuration. On the same GPU, intentionally sharing the two capture stream handles reproduced wrong outputs in four out of four stress runs. Distinct handles passed all four. The launcher now checks the underlying handles explicitly and can select serial execution if the startup stress check fails. During measured confirmation 0 runs took that fallback. Interrupted one-sided controls are paired again on the same GPU before comparison. [Controlled capture-stream check](capture_check.json)
- Latency begins at the externally scheduled arrival and ends when the host observes the verified GPU output. We checked pooled and per-active-stream p99 twice: over the normal post-warm-up window and over all sent requests including warm-up. Every check must meet the target. A stream with very few arrivals still participates. No stream has an exemption, drop policy or separate latency class.
- Every measured arrival must drain; achieved throughput must be at least 97% of offered load, and second-half p99 growth must stay within the previous benchmark’s stability threshold. Within each load/profile group a strict majority (3/5 or 6/10) must jointly support throughput and latency. Neither warm-up completions nor screening trials count toward reported throughput. The previous published curve used pooled post-warm-up p99; the same-device controls use the new, stricter rule.
- GPU utilization is interval-weighted native NVML device busy time on the winning repeats, from the end of warm-up through the later of window end and drain. A reported 100% refers to this sampled metric over those windows. The no-live-request fraction is independently reconstructed from original arrivals and completions. Different CPU and GPU timestamp boundaries and NVML sampling resolution can introduce small differences between the two measures.
- There were 4,130 confirmation runs (3,140 tuned and 990 paired controls), 30,342,405 post-warm-up requests, 32,569,265 total completions including warm-up, and 0 request errors. 2100 confirmation runs used two streams. The longest interval between NVML samples intersecting a measured window was 211.4 ms. [Per-run metrics](runs.csv) · [Raw per-request timing and stream IDs (Eos capture index)](../../eos-captures.md) · [Reproduction bundle](reproduction.zip)

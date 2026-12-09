# High-load B=1 serving with full history recompute

The previous random-arrival study had 511 supported p99 budgets below 95% GPU busy. The high-load senders met 511 of those same budgets. **At least three of five repeats reached 99% device busy at 504 budgets and exactly 100% at 0.** When selecting the highest supported throughput, GPU busy time averaged at least 99% at 338 of those budgets. Across the 511 shared budgets the median ratio of high-load to previous throughput was 1.81×. Adjacent budgets can select the same measured repeats.

With the original two-batch GPU depth, 504 budgets already supported 99% busy. Allowing four outstanding foreground batches added 0 budgets at that threshold.

On the shared budgets the high-load capacity exceeded the previous rate by more than 5% at 510 points and fell by more than 5% at 0. These rates describe different arrival patterns measured on the same H100 cluster. They should be compared as serving scenarios.

At the finer thresholds, 420 budgets sustained at least 99.5% busy and 0 sustained at least 99.9%, with the same p99 and repeat requirement. [Coverage by utilization threshold](threshold_coverage.csv)

![Stable serving throughput and GPU utilization](high_load_curves.png)

[Interactive results by sender](high_load_curves.html) · [All budgets and supporting repeats](capacity.csv) · [Saturation thresholds by model and history](saturation_by_case.csv)

## L with 32,768 history tokens at 100 ms p99

The last column is the slowest pooled or per-stream p99 across the repeats supporting the selected high-load rate.

| Sender or selection | Stable req/s | GPU busy | Supporting p99 |
|---|---:|---:|---:|
| Previous random arrivals | 0.29 | 1.87% | — |
| Completion-driven | 13.67 | 98.92% | 73.86 ms |
| Independent paced | 13.52 | 97.80% | 81.96 ms |
| Highest supported rate | 13.67 | 98.92% | 73.86 ms |
| Highest supported GPU utilization | 13.55 | 99.64% | 84.96 ms |

The anticipate-12 profile maximized repeat-supported GPU busy time for this L/32,768 budget. Native NVML intervals reading 100% covered 64.9% of its contributing windows. Across all earlier non-saturated budgets, the largest repeat-supported average under the utilization-first selection was 99.660% at L/16,384 and a 110 ms budget.

The independently randomized control sent 28.32 requests/s for this same model and history. Median device busy time across its five runs was 99.59% and median run p99 was 13.06 seconds.

## Tight budgets that stayed below 99%

These are the 7 earlier non-saturated budgets where fewer than three repeats of every tested configuration reached 99% and passed p99 jointly. The table shows the utilization-first configuration's average GPU busy time and jointly supported rate.

| Model | History | p99 budget (ms) | GPU busy | Stable req/s | Profile |
|---|---:|---:|---:|---:|---|
| S | 32,768 | 5.5 | 79.10% | 147.38 | paced-solo80 |
| S | 32,768 | 6 | 98.92% | 173.23 | refill-1 |
| M | 16,384 | 11 | 85.89% | 81.86 | sustained-pace-90 |
| L | 8,192 | 10 | 84.86% | 88.29 | sustained-pace-90 |
| L | 16,384 | 25 | 76.10% | 33.00 | paced-solo80 |
| L | 32,768 | 70 | 67.09% | 9.96 | sustained-pace-73 |
| L | 32,768 | 75 | 98.97% | 13.52 | refill-1 |

## Sender and serving behavior

- **Immediate refill.** Each simulated client creates its first singleton request at time zero. When its response is observed, it immediately creates another. Trials use 1, 2, 3, 4, 6, 8, 12 or 16 clients. Every generated request enters the regular inference queue. Client count includes requests waiting there, submitted to the GPU or waiting for their verified response.
- **Anticipatory refill.** One extra singleton can be sent shortly before the predicted completion, at 4%, 12% or 30% of the estimated service period ahead. Seven model/history cases still short of 99% at a tight budget received additional 0.5%, 1.2% and 2.5% lookahead trials. The sender updates its estimate from observed completions. It timestamps the request at its scheduled release even if the polling thread notices it later. One GPU stream executes these requests in order. The second dispatch experiment allows both GPU streams to take auto-batches, with separate graph workspaces and verified outputs.
- **Independent pacing.** A fixed clock issues B=1 requests at evenly spaced times with a randomized starting phase. Absolute rates span 80–105% of the earlier single-request service rate and 90–110% of the earlier batched ceiling. A second paced sweep uses 60%, 73%, 90%, 97% and 99% of the sustained one-client throughput measured in the first sweep. Issuance continues through backlog. An additional randomized control offers twice the earlier batched ceiling. Among its 90 runs, 0 met the stability rule. [Per-profile measurements](profiles.csv)
- The completion-driven senders supported 506 of the earlier non-saturated budgets. Independent pacing supported 511. These measure different source behaviors. With completion-driven demand, a future request is created only when the sender releases it. With independently paced or random arrivals, waiting from the original scheduled arrival through completion is included. All modes count the full server queue.
- The server uses the verified candidate readout, full history K/V recomputation, eager graph submission, automatic power-of-two batching up to eight, two outstanding GPU batches by default and at most sixteen submitted individual requests. The four-lane trial raises the limit to four batches, with a separate workspace, completion event and p99 gate per stream. The depth2 columns in the capacity table retain the original depth constraint. A request stays in the same foreground service class on either stream. Payloads alternate the POC’s two verified token histories with 256 candidates per request.

## Matched p99 budgets across cases

| Model | History | Previous req/s | High-load req/s | Previous GPU busy | High-load GPU busy | High-load profile at 100 ms |
|---|---:|---:|---:|---:|---:|---|
| S | 1,024 | 11,776.56 | 12,251.67 | 98.92% | 98.46% | parallel-16 |
| S | 2,048 | 6,516.60 | 6,902.91 | 98.56% | 98.37% | parallel-16 |
| S | 4,096 | 3,148.81 | 3,233.40 | 98.29% | 98.95% | parallel-16 |
| S | 8,192 | 1,499.57 | 1,554.38 | 98.91% | 99.43% | parallel-16 |
| S | 16,384 | 561.89 | 571.62 | 97.00% | 99.54% | parallel-16 |
| S | 32,768 | 168.51 | 186.57 | 92.31% | 99.52% | fourlane-4-b1 |
| M | 1,024 | 2,358.99 | 2,400.06 | 98.73% | 98.85% | parallel-16 |
| M | 2,048 | 1,225.10 | 1,247.19 | 98.41% | 98.93% | parallel-16 |
| M | 4,096 | 575.15 | 586.32 | 98.69% | 99.23% | parallel-16 |
| M | 8,192 | 239.16 | 256.93 | 92.81% | 99.47% | parallel-16 |
| M | 16,384 | 68.95 | 95.06 | 71.20% | 98.95% | refill-8 |
| M | 32,768 | 10.49 | 30.37 | 31.64% | 99.53% | dual-2 |
| L | 1,024 | 892.08 | 912.79 | 97.44% | 98.93% | parallel-16 |
| L | 2,048 | 475.43 | 485.81 | 97.48% | 98.93% | refill-8 |
| L | 4,096 | 216.31 | 235.28 | 91.90% | 98.94% | refill-8 |
| L | 8,192 | 84.83 | 103.58 | 78.65% | 99.24% | fourlane-4-b1 |
| L | 16,384 | 17.81 | 40.43 | 40.78% | 99.48% | dual-2 |
| L | 32,768 | 0.29 | 13.67 | 1.87% | 98.92% | refill-1 |

## Measurement

The campaign used 3,345 runs and 28,725,026 foreground completions, including warm-up, with 0 request errors. Each point requires a stable throughput and a passing p99 in at least three of five repeats of the same configuration, plus zero errors in all five. The gate checks pooled and per-active-stream p99 over both the steady window and all requests including warm-up. Individual latencies, request births and completions were audited from each raw trace. For deterministic refill trials the independent repetitions capture device and host timing variation. Independent paced trials also vary starting phase.

Throughput is the number of post-warm-up requests divided by the measured window including drain. Open-loop runs must deliver at least 97% of the scheduled load and pass the previous half-window p99 drift check. Closed-loop runs must conserve all sender credits, pass that drift check, and sustain at least 90% of the first half’s issuance count in the second half with allowance for one client population at the boundary.

GPU busy is native, interval-weighted NVML device utilization on the repeats jointly supporting the reported throughput and p99. The highest-throughput and highest-utilization selections are available separately. A threshold of exactly 100% requires the native samples covering each of at least three qualifying run windows to read 100%. This measures time with a kernel active. Each run serves one workload per GPU.

[Individual runs](runs.csv) · [First sender sweep (Eos capture index)](../../eos-captures.md) · [Refinement sweep (Eos capture index)](../../eos-captures.md) · [Four-lane sweep (Eos capture index)](../../eos-captures.md) · [Benchmark and analysis sources](reproduction.zip)

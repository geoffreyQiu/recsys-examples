# HSTU full-recompute serving

Each B=1 arrival recomputes its entire history and 256 candidates through every HSTU layer on one H100, using model configurations S, M and L. The server auto-batches arrivals. The interactive figure pairs throughput with measured GPU utilization for every supported p99 budget. [Interactive throughput and GPU utilization](serving_capacity_by_p99.html) · [All points and contributing run IDs](capacity_by_target.csv)

![Stable throughput for six history lengths under full recompute](serving_capacity_by_p99.png)

![GPU busy time at each corresponding throughput point](gpu_utilization_by_p99.png)

## Capacity and GPU utilization

Throughput is measured in requests/s per inference GPU. The cutoff is the tightest measured run-p99 threshold that any load and policy passed in a strict majority of repeats. A dash indicates that no tested load qualified at that budget.

| Model | History tokens | Cutoff p99 (ms) | At 100 ms (req/s) | GPU busy | At 2 s (req/s) | GPU busy |
|---|---:|---:|---:|---:|---:|---:|
| S | 1,024 | 0.39 | 10,885.77 | 98.8% | 11,285.64 | 98.7% |
| S | 2,048 | 0.49 | 6,158.87 | 98.6% | 6,228.34 | 98.8% |
| S | 4,096 | 0.52 | 2,885.03 | 99.2% | 2,885.03 | 99.2% |
| S | 8,192 | 1.06 | 1,173.74 | 98.9% | 1,189.14 | 99.3% |
| S | 16,384 | 2.29 | 411.50 | 95.3% | 421.61 | 98.6% |
| S | 32,768 | 7.04 | 114.74 | 83.8% | 126.74 | 94.8% |
| M | 1,024 | 1.12 | 2,240.20 | 99.5% | 2,240.20 | 99.5% |
| M | 2,048 | 1.26 | 1,138.87 | 99.2% | 1,159.43 | 99.4% |
| M | 4,096 | 2.17 | 545.73 | 98.7% | 554.20 | 99.3% |
| M | 8,192 | 4.73 | 220.44 | 96.5% | 229.89 | 98.8% |
| M | 16,384 | 10.75 | 59.67 | 66.0% | 78.64 | 91.9% |
| M | 32,768 | 32.57 | 8.22 | 27.2% | 25.13 | 89.9% |
| L | 1,024 | 1.42 | 843.42 | 98.4% | 858.12 | 99.1% |
| L | 2,048 | 2.28 | 440.74 | 96.3% | 462.30 | 99.5% |
| L | 4,096 | 4.82 | 205.61 | 94.2% | 216.19 | 97.7% |
| L | 8,192 | 9.92 | 70.71 | 71.8% | 84.75 | 87.9% |
| L | 16,384 | 24.39 | 14.64 | 35.6% | 33.16 | 86.9% |
| L | 32,768 | 73.27 | 0.29 | 2.1% | 11.56 | 90.9% |

## How to read a point

- **Capacity.** For each load and policy, a passing repeat has zero request errors, completes all arrivals, achieves at least 97% of the offered rate, meets the p99 budget, and limits second-half p99 growth to the larger of two nominal service intervals and 1% of the observation window. Capacity uses the third-highest achieved rate among passes for a five-seed group, or sixth-highest for a ten-seed group. The maximum across tested groups gives the marker. Unsupported budgets have blank throughput and GPU utilization.
- **GPU utilization.** NVIDIA's device-level GPU busy counter measures the fraction of time that at least one GPU kernel is executing. For each repeat we integrate its own GPU’s timestamped samples from the end of warm-up through the later of the scheduled window end and the last response. We weight the partial sampling periods at both ends by their overlap. At each plotted point we pool busy seconds and divide by pooled observation seconds, using only repeats of the winning policy that attained **both** the published p99 budget and the published throughput. The CSV includes the contributing run IDs and the range of their individual averages. [NVIDIA metric definition](https://docs.nvidia.com/deploy/nvml-api/620/api/structnvmlUtilization__t.html)
- **Future RDMA comparison.** Use this same per-GPU counter, interval, and repeat-selection rule. A kernel polling an RDMA completion flag can count as busy while waiting. The metric describes kernel-active wall time. SM occupancy, useful arithmetic throughput and available capacity for a co-tenant require separate measurements.
- **Batching.** GPU batch depth is two throughout, matching the prior RDMA curves. The sweeps tune the individual active-request limit and batch cap up to 16, subject to capture size. The sender schedules users individually; the server forms power-of-two compute batches. The question of tuning outstanding auto-batched **batches** independently of admitted requests is recorded for a later study.
- **Workload.** Inputs are synthetic (two alternating token histories, deterministic across batch choices). Each request executes embedding, all HSTU layers, attention, and candidate scoring, then compares its BF16 outputs with precomputed eager full-forward references of the same batch shape. The references are used only to check scores. Token inputs and model weights are on the GPU. No cached history K/V or remote reads are used. Latency runs from scheduled arrival through host observation of the verified GPU output.
- **Grid.** The sweep uses the same 87 p99 budgets from 0.25 ms to 2 s. Additional marker budgets cover the rise through 95% of each case's 2 s capacity. All supported budgets are present in the interactive plot and CSV. A separate seed screened policies. There are five confirmation seeds per load/policy and ten at the selected 25% and 80% anchor policies. Each run has at least eight measured seconds. The 1% and 3.5% loads target 120 and 220 requests per seed, other sub-10% loads target 400, and the remaining loads target 800. p99 near the cutoff has greater finite-sample uncertainty.
- **Coverage.** 18 model/history pairs, 558 case/load combinations, 684 case/load/policy groups, and 3,600 confirmation runs. These runs yielded 28,032,740 post-warm-up latencies and 0 request errors. 757 runs failed stability. The additional 630 screening trials recorded 0 errors. The report contains 1,110 supported throughput/utilization pairs. Allocation(s) 6764896 used 16 H100s on eos0057, eos0060. Each GPU was an H100 80GB HBM3 with a 700 W configured power limit and driver 535.129.03. One worker used each GPU. The slow histories were distributed across GPUs, and repeats of a policy can come from different devices.
- **Telemetry quality.** Methods and confirmation-run counts were {'native': 3600}. Every measured window has bracketing samples. The maximum interval between adjacent samples intersecting a window was 211.4 ms. The largest observed wall-clock versus monotonic-clock duration difference was 0.00 ms.

[Case summaries](case_summary.csv) · [Run measurements](runs.csv) · [Raw per-request timings, calibration, screening and GPU samples (Eos capture index)](../../eos-captures.md) · [Throughput PDF](serving_capacity_by_p99.pdf) · [GPU utilization PDF](gpu_utilization_by_p99.pdf) · [Analysis and reproduction](reproduction.zip)

# HSTU remote KV serving throughput before saturation

The [six-history chart and results](../serving-with-2048/study.md) include the measured 2,048-token curves for S, M and L.

The two-node InfiniBand sweep added **287 offered loads** across all 15 model and history-length combinations. It also repeated 30 earlier load/policy combinations with fresh arrival seeds. The largest gap between adjacent offered loads below the earlier plateau fell from 20.8% to 4.2% of plateau throughput for the median case.

![Stable requests per second at each p99 budget for S, M and L](serving_capacity_by_p99.png)

One marker gives the highest measured stable completion rate per inference GPU at that p99 budget. The table and interactive chart evaluate **87 budgets**. The figure shows the extra budgets through the first measured threshold that supports 95% of each case’s capacity at 2 s, and keeps the original budgets through 2 s. Each point requires a strict majority of repeats at the same offered load and policy to meet the latency, throughput, stability and output checks together. [Inspect exact points](serving_capacity_by_p99.html) · [PDF](serving_capacity_by_p99.pdf) · [Capacity and supporting repeats](capacity_by_target.csv)

## Capacity on the rising part of the curve

The latency columns give the tightest measured budget at which the server sustained 50%, 80% or 95% of its measured 2 s capacity. These thresholds use the per-run observations at full precision. The 95% threshold is an operational definition of the start of the plateau.

| Model | History tokens | At 10 ms (req/s) | At 100 ms (req/s) | At 2 s (req/s) | p99 at 50% (ms) | p99 at 80% (ms) | p99 at 95% (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S | 1,024 | 7,065.7 | 7,451.9 | 7,451.9 | 0.90 | 1.73 | 12.22 |
| S | 4,096 | 1,634.7 | 1,935.1 | 1,935.1 | 2.55 | 5.37 | 18.30 |
| S | 8,192 | 707.8 | 970.3 | 970.3 | 5.21 | 10.05 | 30.10 |
| S | 16,384 | 278.2 | 473.3 | 481.5 | 8.04 | 20.70 | 62.91 |
| S | 32,768 | 55.1 | 226.3 | 236.6 | 16.02 | 41.56 | 59.92 |
| M | 1,024 | 1,177.8 | 1,457.1 | 1,457.1 | 3.46 | 7.07 | 21.75 |
| M | 4,096 | 154.2 | 354.3 | 355.9 | 10.59 | 27.53 | 49.57 |
| M | 8,192 | 14.2 | 169.1 | 177.0 | 22.23 | 58.27 | 79.86 |
| M | 16,384 | — | 73.0 | 85.6 | 47.38 | 85.57 | 183.96 |
| M | 32,768 | — | 27.2 | 44.0 | 78.40 | 156.24 | 355.21 |
| L | 1,024 | 478.4 | 725.1 | 728.0 | 6.12 | 12.58 | 31.87 |
| L | 4,096 | 14.2 | 169.1 | 177.0 | 22.20 | 57.74 | 79.66 |
| L | 8,192 | — | 73.0 | 85.6 | 47.37 | 85.47 | 183.57 |
| L | 16,384 | — | 27.2 | 44.0 | 78.41 | 156.25 | 355.18 |
| L | 32,768 | — | 4.6 | 21.9 | 191.41 | 302.26 | 697.36 |

Among the 119 original case/budget pairs that had a measured capacity in both campaigns and lay below the updated 95% threshold, 66 rose by more than 1% and 0 fell by more than 1%. 1 previously unsupported original case/budget pair now qualifies. The measured 2 s capacity stayed the same in 15 of 15 cases. The changes on the rising curve reflect finer measurements of the same serving implementation. [Coverage, spacing and exact thresholds](case_summary.csv)

## Repeatability and request correctness

The 1,585 new confirmation and repeat-check runs sent 6,915,495 requests including warm-up and completed 6,915,495. The measured windows contained 6,455,650 post-warm-up request latencies. Runs with request errors totaled 0. A total of 5 runs fell outside the stability bounds. The 302 additional policy-screening runs had 0 error-bearing runs.

At the matched repeat checks, the median absolute change across the 30 median run p99s was **11.1%**. The median absolute change in achieved throughput was **0.02%**. A majority finished stable and error-free in 30/30 earlier checks and 30/30 fresh checks. The stability verdict agreed in 30/30.

The largest p99 difference was model L with 32,768 history tokens at 18.4 offered req/s. Its median run p99 went from 302.3 to 473.9 ms. Longer observation windows, fresh arrival sequences and different physical nodes can all affect these comparisons. The CSV includes the capacity under an 80%-of-repeats rule to show how individual target decisions depend on repeatability. [All 30 matched checks](repeat_checks.csv)

## Measurement

- **Serving path.** Each externally scheduled arrival represents one user and 256 candidates. The HSTU inference GPU fetches its history from remote host memory over InfiniBand using CPU verbs, per-tile GDRCopy publication and direct waits in attention. The in-process generator times scheduled arrival through host observation of verified output. Both nodes have eight H100 GPUs and matched NICs. Each case retains its original GPU/NIC index. Up to eight cases share node memory bandwidth and fabric. The whole-layer control is available in the [earlier study](../serving-study.md).
- **New loads.** The measurement plan used the preceding results to fill gaps below each case’s measured plateau. At a new rate, the candidate concurrency and auto-batch policies came from the strongest stable neighboring policies. When two policies differed, a separate seed screened them before confirmation. The screening seed contributes no capacity points. The sender remained B=1.
- **New samples.** Five fresh arrival seeds were used per load. The measured window was at least 8 s with at least 400 requests below 10% load or 800 from 10% upwards. The observed range was 400–58,104 measured requests per run. p99 is a finite-sample estimate, especially near the tightest budget.
- **Acceptance.** A run must drain all arrivals, achieve at least 97% of the offered rate, have zero request errors, and limit second-half p99 growth to the larger of two nominal service intervals and 1% of the observation window. Each request’s output is compared against stock attention with fully landed, byte-verified history. Every case also passes a delayed-producer and slot-reuse check before load testing.
- **Combining repeats.** Each new load and each unrepeated original policy has five runs and needs three passes. The matched policies at 25% and 80% load have ten runs and need six passes. At each target the reported throughput is the highest rate jointly supported by that majority. For sensitivity, the CSV also gives the rate supported by 80% of repeats. Blank capacities indicate that no tested rate qualified.

[New run-level data](new_runs.csv) · [Raw request timings, campaign plan and logs (Eos capture index)](../../eos-captures.md) · [Reproduction scripts and patch](reproduction.zip) · [Prior run-level data](../confirmation_runs.csv)

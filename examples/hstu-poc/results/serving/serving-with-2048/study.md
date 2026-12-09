# HSTU serving throughput with 2,048-token histories

The figure compares six history lengths on each of S, M and L. Every marker gives the highest measured stable requests/s per inference GPU at its p99 latency budget. The red pluses are the new 2,048-token histories.

![Stable throughput per GPU for six history lengths across S, M and L](serving_capacity_by_p99.png)

The interactive chart covers all 87 tested latency budgets. The static figure uses the same dense budgets up to 95% of each curve’s measured 2 s capacity, then follows the original budget grid. Each curve begins at its first supported budget. [Interactive chart](serving_capacity_by_p99.html) · [PDF](serving_capacity_by_p99.pdf) · [All capacities and winning settings](capacity_by_target.csv)

## Measured capacity at 2,048 tokens

Throughput is in requests/s per GPU. The cutoff and 95% threshold use the measured run p99s before rounding. A dash means no tested load met the budget in enough repeats.

| Model | Tightest supported p99 (ms) | At 5 ms | At 10 ms | At 100 ms | At 2 s | p99 for 95% of 2 s capacity (ms) |
|---|---:|---:|---:|---:|---:|---:|
| S | 0.33 | 3,270.5 | 3,532.9 | 3,774.4 | 3,774.4 | 13.04 |
| M | 1.58 | 301.8 | 478.4 | 719.0 | 726.8 | 33.34 |
| L | 3.31 | 12.9 | 154.2 | 354.3 | 355.7 | 49.80 |

## Measurement

The sender issued individually scheduled B=1 requests with 256 candidates. Each inference GPU fetched remote host KV over InfiniBand using CPU verbs, per-tile GDRCopy publication and direct waits in attention. p99 covers scheduled arrival through verified output, including queueing. Each model had its own calibrated load scale and sweeps of maximum in-flight requests and server-side batch cap. Up to three GPU/NIC pairs shared this two-node allocation. The previous five histories were measured with up to eight pairs active.

The 2,048-token per-tile path contributed **780 measured runs** (S 250, M 260, L 270) and **4,477,970 post-warm-up request latencies**. These runs recorded **0 request errors**. Their count includes the B=1 batching controls. Another 195 whole-layer runs served as paired controls. Across the initial and dense sweeps there were 119 separate policy-screening trials. Screening trials and whole-layer controls do not contribute to the plotted throughput.

The dense sweep added 57 offered loads below saturation and repeated 6 exact load/policy pairs. Five fresh seeds per load ran for at least 8 s, with at least 400 measured requests below 10% of the calibrated rate and 800 from 10% upward. A run qualifies when it meets the p99 budget, completes all arrivals with zero errors, achieves at least 97% of offered throughput, and passes the queue-growth check. The reported rate requires joint support from 3 of 5 runs at a single load and policy, or 6 of 10 at a pooled repeat check. The tightest supported p99 reflects the lowest qualifying measurement in this sweep.

[All 18 case summaries](case_summary.csv) · [Matched repeat checks](repeat_checks.csv) · [Primary per-run measurements](confirmation_runs.csv) · [Dense per-run measurements](new_runs.csv) · [Raw 2,048-token request timings and logs (Eos capture index)](../../eos-captures.md) · [Measured load plan](plan.json) · [Five-length study](../dense-serving/study.md) · [Reproduction files](reproduction.zip)

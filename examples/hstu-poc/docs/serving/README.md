# Serving and throughput study · paused 2026-12-07

The remote-KV and full-recompute campaigns below are complete. No serving job was queued or running at the pause. The working topic returns to isolated forward latency. Model M with 4,096 history tokens is the reference example for discussion. Keep all S/M/L cases in the results.

## Serving results to reopen

| Campaign | What was measured | Report and primary table |
|---|---|---|
| Remote KV over IB | CPU verbs per tile with no GPU relay adopted in the serving ring. Whole-layer waits, singleton execution and automatic batching were controls. The dense sweep plus the 2,048-token extension cover 18 cases and 87 budgets. For M/4K the final table gives 154.25 req/s at 10 ms, 354.29 at 100 ms and 355.89 at 2 s. | [Six-history results and curves](../../results/serving/serving-with-2048/study.md) · [All budgets](../../results/serving/serving-with-2048/capacity_by_target.csv) · [Controls and batching](../../results/serving/serving-study.md) |
| Full recompute, random arrivals | Every request recomputes its history with no KV cache. This established the baseline for per-point GPU busy measurements. M/4K at 100 ms delivered 545.73 req/s at 98.7% busy. | [Results and curves](../../results/serving/recompute-serving/study.md) · [Per-point data](../../results/serving/recompute-serving/capacity_by_target.csv) |
| Tuned full recompute, random arrivals | Verified candidate readout, precomputed position features, eager graph submission and an optional second stream. On 571 matched previously under-95%-busy budgets the median throughput gain was 13.7%. M/4K at 100 ms reached 575.15 req/s. | [Matched controls and curves](../../results/serving/foreground-serving/study.md) · [Winning policies](../../results/serving/foreground-serving/serving_policy.csv) |
| Full recompute, high load | Immediate refill, one-request lookahead, independent fixed-rate pacing and random overload. Across 3,345 runs, all 28,725,026 requests including warm-up completed with zero observed errors. Of 511 previously under-95%-busy budgets, 504 supported ≥99% busy and 420 supported ≥99.5%. None supported ≥99.9% on a majority of repeats. The original two-batch depth already covered all 504. | [Report and curves](../../results/serving/high-load-serving/study.md) · [Winning rate, p99, busy, batch sizes and seeds](../../results/serving/high-load-serving/capacity.csv) · [Individual runs](../../results/serving/high-load-serving/runs.csv) |

**M/4K explains the throughput curve.** At a 2.25 ms budget, a single stream with B=1 and a slightly early refill delivers 480.95 req/s at 99.34% busy. At 4 ms, two clients on two streams, still B=1, deliver 542.87 req/s at 99.25% busy. At 7.5 ms, mean batch size two delivers 563.25 req/s. At 15 ms, batches of eight deliver 578.91 req/s. From 40 ms through 2 s, the same two-stream, 16-client configuration delivers 586.32 req/s, with a supporting p99 of 35.04 ms. Looser budgets reuse the same repeats once the best tested configuration qualifies. On the earlier random-arrival curve, the corresponding rates at 4 and 100 ms were 59.31 and 575.15 req/s. Changing the sender changes the workload. [Matched rates and measured p99](../../results/serving/high-load-serving/capacity.csv)

## Measurement contract and user requirements

- Each sender request is one user (B=1) with 256 candidates. The server auto-batches. Preserve S/M/L and histories of 1,024, 2,048, 4,096, 8,192, 16,384 and 32,768 tokens. Plot one point per tested p99 budget per curve, giving the largest measured stable **completed requests/s per inference GPU**. Leave tighter unsupported budgets blank. A cutoff can reflect latency or queue instability even when all outputs are correct.
- All streams serve foreground inference. Include every measured arrival exactly once in throughput, even when it exceeds the budget or finishes during drain. Latency starts at request birth or the independent sender's originally scheduled arrival, includes queueing, and ends at observed completion. The throughput window starts after warm-up and includes drain. A warm-up arrival finishing in the window can contribute GPU busy time and full-run p99 while remaining outside the throughput numerator.
- The user accepts a strict majority of repeated runs jointly passing the p99 target, stability checks and zero request errors at a given policy and load. The high-load study also required zero errors across **all five** and checked pooled and per-active-stream p99 for both post-warm-up and full-run populations. A p99 target permits individual requests above the budget. The plotted budget filters measured runs offline. The sender does not run a live p99 controller.
- Immediate refill creates the next request when a client observes a completion. Lookahead can issue one successor shortly before predicted completion. A fixed-rate or random open-loop sender starts each clock at the original scheduled arrival even under overload. Use an open-loop arrival pattern that represents the intended workload when making claims about independent users. Starting the clock at GPU dispatch measures a different latency. Keep any upstream wait when a request already exists.
- Compare GPU utilization using native NVML kernel-active wall time, weighted over the same qualifying runs and warm-up-to-drain windows. This counter can include a kernel stalled on RDMA and does not establish arithmetic utilization. Keep the maximum-throughput and maximum-busy selections identified separately.

## Code, scripts and evidence

The runtime, native transport and Slurm entry points are included in this checkout. The phase archives preserve the sources and plotting commands used for each campaign.

| Entry point | What to use |
|---|---|
| Serving runtime | [FetchServer and RecomputeServer](../../hstu_poc/serving2.py) · [Verbs transport](../../csrc/verbs_kv.cpp) · [Readout](../../hstu_poc/recompute_readout.py) · [Dispatcher](../../hstu_poc/recompute_dispatch.py) · [Senders](../../hstu_poc/load_senders.py) · [Four-stream implementation](../../hstu_poc/foreground_lanes.py) |
| Run drivers | [RDMA Slurm entry](../../scripts/serving_study.sbatch) with [base](../../bench/serving_campaign.py), [dense](../../bench/serving_dense.py) and [2,048 extension](../../bench/serving_history.py). [Recompute baseline entry](../../scripts/recompute_study.sbatch) and [tuning/high-load entry](../../scripts/util_study.sbatch). The high-load stages are `high_load_study`, `high_load_refine`, and `high_load_lanes`. |
| Rebuild or replot | Start with the [base RDMA patch](../../results/serving/serving-study.patch). Each phase's ZIP has its README, patch and analysis or plotting scripts. [Dense RDMA](../../results/serving/dense-serving/reproduction.zip) · [2,048 extension](../../results/serving/serving-with-2048/reproduction.zip) · [Recompute](../../results/serving/recompute-serving/reproduction.zip) · [Foreground optimization](../../results/serving/foreground-serving/reproduction.zip) · [High load and independent checker](../../results/serving/high-load-serving/reproduction.zip) |
| Raw evidence | The [Eos capture index](../../results/eos-captures.md) records the path, size and SHA-256 of each per-request archive. |

## Offline verification

From `examples/hstu-poc`, the independent checker reconstructs the high-load capacity selections from individual run summaries, checks each plotted trace, and resolves the report links.

```sh
python3 tools/serving/check_high_load_report.py results/serving/high-load-serving
```

The [base RDMA per-run view](../../results/serving/serving_runs.pdf) shows individual repetitions. Use the [six-history budget curves](../../results/serving/serving-with-2048/serving_capacity_by_p99.pdf) for the final RDMA sweep. Each phase’s reproduction archive contains the measurement and analysis sources for that phase.

## Open serving questions for a later return

1. **What does X bound?** The user's X means outstanding **auto-batched batches**. The RDMA curves swept individual requests holding KV-ring slots with a separate GPU depth of two. Decide whether a fetch batch becomes outstanding at first prefetch or at GPU submission. Then vary batch depth, individual request/slot cap and batch-size cap independently. Four-stream recompute tested a larger compute depth only.
2. **How busy is the GPU on the RDMA path under matched conditions?** The comparable per-point telemetry exists for recompute. RDMA still needs the same collector, timing window, arrival pattern, repeat rules and workload for a direct comparison. Interpret kernel-active waits alongside the existing RDMA timelines.
3. **Which arrival process should define the serving claim?** For independent users, retain end-to-end open-loop latency and specify burstiness. For a bounded client population, report refill concurrency and creation semantics. Compare the two separately. An online p99-aware admission or pacing controller has not been evaluated.
4. **What does auto-batching buy within the latency budget?** The measured winning batch sizes and controls are available. Separate request supply, execution-stream concurrency and batch-size effects in any subsequent tuning. Use M/4K as the representative case and retain the extreme workloads as boundary cases.

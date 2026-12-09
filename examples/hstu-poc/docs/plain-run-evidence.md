# Reproducing the isolated latency results

Run the CPU-side analysis from `examples/hstu-poc` with Python, NumPy and Matplotlib. Supply a fresh output directory outside the checkout. The first command regenerates the report figures, including both cause matrices and the fastest-implementation matrix. The second also writes the comparison tables.

```sh
bash tools/make_figs.sh /tmp/hstu-figures /tmp/hstu-views
bash work/final_md/analyze.sh /tmp/hstu-analysis
```

| Measurement | Inputs and reproduction |
|---|---|
| Final plain-run grid | [Same-pair measurements](../results/p2final/) · [Campaign](../tools/final_campaign.sh) · [Per-implementation grid](../tools/p2t_grid.sh) · [Slow-producer output checks](../logs/p4f_check_final.log) · [No-delay output checks](../logs/p4g_check_v20.log) |
| No-relay CPU verbs and raw GPU per tile | [Per-shape comparison with the two earlier campaigns](../results/p2final/transport-comparison.csv) · [Early grid](../results/p2t/) · [One-read relay grid](../results/p2f/) · [Request timelines](../results/tlfinal/) |
| Raw GPU on one stream | [Design and measurements](raw-single-stream.md) · [Grid](../results/p2ss/) · [Timelines](../results/tlss/) · [Campaign](../tools/ss_campaign.sh) · [Correctness checks](../logs/p4f_check_final_ss2.log) |
| Paired break-even study | [Latency breakdown and cause classification](../results/plain_sol_20261207/study.md) · [Matched runs and native profiler reproduction](../results/plain_sol_20261207/reproduction.md) · [Analysis and drivers](../tools/plain_sol/) · [Eos capture manifest](../results/eos-captures.md) |
| Hardware bandwidth and latency | [Microbenchmark summaries](../logs/p0/RESULTS.txt) · [Latency calibrations](../results/sol_lat/) · [Driver](../tools/p0.sh) |

The §4.2 CSV reports host-observed end-to-end milliseconds. The raw-versus-no-relay saving is the CPU-verbs time minus the raw-GPU time, divided by the CPU-verbs time for the percentage. The minimum-latency chart label retains the original noise treatment relative to basic verbs. The display label also applies the final preference for no-relay CPU verbs on ties with raw GPU. Its signed percentage uses the displayed implementation’s time relative to basic verbs. The figure generator derives the tolerance from the 95th percentile absolute difference between repeated basic-verbs measurements. [Selection code](../tools/p2t_report.py)

The Slurm campaign scripts use the original Eos mounts, container and compiled dependencies. The final-grid and single-stream drivers take an existing two-node allocation ID and accept `HPOC_CAMPAIGN_OUT` for the result root. The measured build revisions and GPU/NIC pairing are recorded in the [final campaign log](../logs/final_campaign.log) and [single-stream campaign log](../logs/ss_campaign.log).

## Open measurement

Extend both the break-even and cause matrices to the same finer history grid. The paired study includes 68 additional measured shapes near the crossings. Complete the missing batch/history combinations with matched fetch and recompute runs before filling the remaining cells. [Current near-break-even matrix](figs/rdma-cause-map-fine.png)

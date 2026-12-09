# Model M dense history sweep

The [six-panel figure](m-roofline-hbm-dense-grid.pdf) uses 39 measured histories and 253 modeled histories per batch, from 512 through 32,768 tokens per user. Each user has 256 candidates. The six batch sizes give 468 measured workflow/shape combinations and 11,621 timed, isolated requests. [PNG](m-roofline-hbm-dense-grid.png) · [Curve data](m-roofline-hbm-dense-grid.csv) · [Bandwidth projections](m-roofline-hbm-dense-grid-bandwidth.csv)

## Reading the curves

For each workflow, horizontal position is tensor FLOPs divided by modeled HBM reads and writes. Those bytes include weights, intermediates, outputs and, for fetch, both the incoming NIC deposit and the attention read of history KV. Solid request-rate curves join the measured host-clock means in history order. Dashed request-rate curves use the operator critical path evaluated every 128 tokens. The CSV leaves the measured columns empty between tested histories.

Panel B shows rates for both workflows at all six batch sizes, including the fetch movement-only SoL. Panel E shows the corresponding tensor work per batch. In A, C, D and F, aligned logarithmic rate and workload axes give latency through the ratio of workload to rate. The upper crossing in D brackets the last observed transition from recompute faster to fetch faster.

At B=1 the fetch intensity runs from 149.2 to 129.6 tensor FLOPs per HBM byte over the sweep. At B=4 it runs from 235.2 to 133.3. With 256 fixed candidates, each additional history row adds 128 tensor FLOPs per HBM byte when its NIC deposit and attention read are both counted. This incremental intensity sets the long-history limit for fetch.

## Measured upper crossings

The two endpoint differences are RDMA fetch minus full recompute in milliseconds. The tie estimate interpolates elapsed-time differences between adjacent tested histories. Sampling uses 256-token spacing from 12,288 to 16,384 tokens.

| Batch | Lower history | Difference (ms) | Upper history | Difference (ms) | Interpolated tie (tokens) |
|---:|---:|---:|---:|---:|---:|
| 1 | 12,800 | +0.042 | 13,056 | -0.025 | 12,962 |
| 2 | 13,056 | +0.127 | 13,312 | -0.026 | 13,268 |
| 4 | 13,568 | +0.413 | 13,824 | -0.013 | 13,816 |
| 8 | 14,080 | +0.584 | 14,336 | -0.103 | 14,298 |
| 16 | 14,336 | +0.330 | 14,592 | -1.203 | 14,391 |
| 32 | 14,336 | +1.555 | 14,592 | -2.031 | 14,447 |

At B=4 and 13,824 tokens, the mean fetch advantage is 12.8 µs. Across timed replays at that history, the sample standard deviations are 4.5 µs for fetch and 145.4 µs for recompute. The tabulated tie is an interpolation of the observed means from this allocation.

## Measurement and projection

Slurm job 6798591 used two Eos nodes, one inference H100 and one CX-7 connected to the remote host pool. All shapes use a 40 GiB host pool and a 40 GiB GPU destination window. Both workflow sweeps used the same inference GPU. The fetch block ran first and the recompute block ran second. Fetch used four CPU verbs queue pairs, split posting and per-tile publication without a GPU relay. Full recompute used the stock captured graph. Each shape ran 8–64 timed replays after warm-up and capture. Host time starts before posting or replay and ends when the host observes completion. Fetch checked the final replay’s KV contents for every shape and recorded zero mismatched words. Each curve represents one allocation and one sequential sweep per workflow. [Raw fetch](../data/M-verbs.t4s.tile-6798591.jsonl) · [Raw recompute](../data/M-recompute-6798591.jsonl)

The SoL model takes the largest resource time within each fused operator and follows dependencies between operators. In fetch, each 64-row attention tile waits for its publication group. The model accounts for concurrent NIC writes against HBM bandwidth and matches the recorded publication group at each tested shape. The movement-only curve retains the same dependency schedule with arithmetic and fixed notification times set to zero.

Panel F uses the 49.685 GB/s payload ceiling, a 63 GB/s PCIe ceiling and a hypothetical 99.369 GB/s end-to-end ingress path. The higher-bandwidth request latencies preserve each tested history’s measured fetch residual and recompute latency while rescheduling fetch at the new rate. The 99.369 GB/s case requires upgrading both link and host-to-GPU ingress. The uncapped transfer time is payload divided by bandwidth. The rate drawn on each workflow’s coordinates is its tensor work divided by that time, capped at the dense BF16 ceiling.

See the [reproduction instructions](../README.md#reproduction) for the renderer, benchmark and input files.

# BF16 history KV with 256 candidates

| Question | Evidence |
|---|---|
| Which measured transport wins? | [Final grid observations](transport/) and [comparison to basic CPU verbs](transport/transport-comparison.csv). Each of three models and six batch sizes uses the original twelve history lengths. Two L/B32 fetches exceed this campaign’s 40 GiB window, giving 214 feasible fetch comparisons. |
| How much does single-stream raw GDAKI change BF16 fetch latency? | [Separate 214-shape comparison](single-stream/README.md) against the side-stream GPU publisher and no-relay CPU verbs. |
| Why does fetch lose or win? | [282 one-to-one timing pairs and wire floors](paired/cells.csv), [cause classification](paired/root_causes.csv), [matched kernel and host breakdown](paired/paired_breakdown.csv), [controls](paired/ideal_controls.csv), [native producer timeline for M/B4/H4096](paired/m4k-timeline.pdf). The set adds 68 measurements around the crossovers to the 214 coarse points. |
| What changes with history and batch size? | [Dense rooflines and the batch-four guide](roofline/README.md). The dense sweep used extended windows for the large L/B32 inputs. |
| Does the consumer observe the correct KV? | [Delayed-publication checks](checks/p4f_check_final.txt) and [no-relay ordering checks](checks/p4g_check_v20.txt). |
| Which hardware values enter the bounds? | [Throughput calibration](hardware/throughput.txt), [IB read latency](hardware/ib_read_lat.txt), [PCIe round-trip calibration](hardware/pcie_pingpong.txt). |

The main report shows the [break-even, cause and fastest-transport figures](../../../docs/results.md). To redraw the coarse figures from this directory's data, run the following command from the POC root. The output directory receives the figures.

```sh
bash tools/c256/figures.sh /tmp/hstu-c256-figures
```

Run `bash bench/c256/final_grid.sh JOB_ID` from the POC to repeat the coarse transport comparison in a two-node allocation. Use the [runtime setup](../../../plain/README.md) and the H100/NDR configuration. The Slurm wrapper uses the Eos container and dependency paths by default. Every new allocation writes its own directory under `outputs/c256/`. The [raw archive](../../../docs/archive.md) preserves the original native build, control scripts and profiles.

The [near-crossing subset](../../../docs/figs/rdma-cause-map-fine.png) shows the additional measured causes at finer history intervals.

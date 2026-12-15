# Full-recompute projection time

The stock BF16 graph computes both projections for all history and candidate rows. Input projection normalizes each token, applies a bias GEMM, then applies SiLU in place. Output projection normalizes attention, gates it with U, applies the residual projection GEMM and adds bias. The source recipe identifies these operators and the associated Nsight node names verify the actual lowering. The model prices each group as a single operation using the maximum of its full-device resource demands. HSTU projection functions (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/dense-waits-20261210/source/hstu_poc/model.py:153`)

## GPU active time per request, µs

| Model / H | Pre measured / SoL | Post measured / SoL | Combined excess | GEMM nodes | Other nodes in both groups |
|---|---|---|---|---|---|
| S / 512 | 52.6 / 9.8 | 51.7 / 6.1 | 88.4 | 39.7 | 64.6 |
| S / 1,024 | 62.4 / 13.0 | 60.2 / 8.0 | 101.6 | 45.4 | 77.2 |
| S / 2,048 | 86.1 / 19.5 | 78.2 / 11.7 | 133.1 | 60.2 | 104.1 |
| M / 512 | 274.1 / 104.2 | 217.8 / 35.1 | 352.7 | 239.8 | 252.2 |
| M / 1,024 | 338.2 / 138.9 | 259.7 / 45.1 | 414.0 | 284.9 | 313.1 |
| M / 2,048 | 489.8 / 208.4 | 364.0 / 65.1 | 580.3 | 401.4 | 452.4 |

The measured values sum GPU node durations in one actual graph replay nearest the median profiled host time for each case. The excess compares those active durations to the two model groups. The GEMM and other-node columns partition actual GPU time. Allocating the whole non-GEMM column as an independent loss would double-count the normalization, activation and output traffic already present in the grouped SoL. Independent stock plain host replay means determine the reported end-to-end gaps. [All twelve projection groups](projection-phases.csv) · [Native node names, geometry and copy sizes](projection-launches.csv)

## H1,024 measured time per layer, µs

| Model | Stage | M × N × K | Group measured / SoL | GEMM | Norm | SiLU | Multiply | Copy | Bias add | Other |
|---|---|---|---|---|---|---|---|---|---|---|
| S | pre | 2048 × 2048 × 512 | 20.81 / 4.34 | 10.15 | 5.35 | 5.30 | 0.00 | 0.00 | 0.00 | 0.00 |
| S | post | 2048 × 512 × 512 | 20.07 / 2.66 | 4.99 | 5.26 | 0.00 | 3.96 | 1.83 | 4.03 | 0.00 |
| M | pre | 2048 × 4096 × 1024 | 42.28 / 17.36 | 26.53 | 6.66 | 9.08 | 0.00 | 0.00 | 0.00 | 0.00 |
| M | post | 2048 × 1024 × 1024 | 32.47 / 5.63 | 9.08 | 6.54 | 0.00 | 6.90 | 3.46 | 6.48 | 0.00 |

M denotes the GEMM row dimension in the shape column. A CUPTI copy record reports device memory space and bytes transferred by the graph node. It does not resolve whether an operand hit L2 or reached HBM. Other includes any observed initialization or remaining graph node inside the group's boundaries.

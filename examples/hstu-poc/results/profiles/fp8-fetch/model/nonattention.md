# Non-attention GPU time in the FP8 fetch request

The two projection groups account for **75.8–76.3 µs** of the S request gap and **275.1–281.5 µs** of the M request gap on the stock graph's node trace. Those are sums over three S layers or eight M layers. The corresponding projections process exactly 1,024 candidate rows at all three history lengths. Their near-constant cost explains part of the large fixed gap at short history.

| Model / H | Pre-attention projection measured / SoL, µs | Output projection measured / SoL, µs | Combined excess, µs | Fraction of non-attention operator excess |
|---|---:|---:|---:|---:|
| S / 512 | 42.0 / 6.7 | 45.2 / 4.3 | 76.3 | 58.9% |
| S / 1,024 | 41.7 / 6.7 | 45.0 / 4.3 | 75.8 | 58.9% |
| S / 2,048 | 41.8 / 6.7 | 45.1 / 4.3 | 76.0 | 58.8% |
| M / 512 | 197.7 / 69.5 | 172.2 / 25.4 | 275.1 | 74.3% |
| M / 1,024 | 199.0 / 69.5 | 172.9 / 25.4 | 277.0 | 74.4% |
| M / 2,048 | 198.7 / 69.5 | 177.6 / 25.4 | 281.5 | 74.8% |

Measured active time sums disjoint GPU graph-node intervals from the measured physical request with median profiled wall time at each shape. The SoL column sums the corresponding ideal operation intervals with simultaneous NIC HBM writes. The denominator for the last column is active operator excess across embedding, both projections, K/V scatter, candidate gather and scoring head. Graph bookkeeping, inter-node gaps and host time are accounted for separately in the request timeline. [Case-level operator breakdown](nonattention-phases.csv) · [Per-shape projection comparison](projections.csv) · [Full per-request node timings](../request/kernels.csv.gz)

## Where the projection excess comes from

| Model / stage at H1,024 | GEMM M × N × K | GEMM only, ideal at 989.4 TFLOP/s → measured | Other measured nodes in this stage | Whole stage SoL → measured, µs/layer |
|---|---|---:|---|---:|
| S pre-attention | 1,024 × 2,048 × 512 | 2.17 → 6.82 µs | Layer norm 3.58, SiLU 3.51 µs | 2.22 → 13.91 |
| S output | 1,024 × 512 × 512 | 0.54 → 3.94 µs | Layer norm 3.54, multiply 2.82, D2D copy 1.44, bias add 3.26 µs | 1.42 → 15.00 |
| M pre-attention | 1,024 × 4,096 × 1,024 | 8.68 → 15.11 µs | Layer norm 4.45, SiLU 5.31 µs | 8.68 → 24.87 |
| M output | 1,024 × 1,024 × 1,024 | 2.17 → 6.84 µs | Layer norm 4.50, multiply 4.07, D2D copy 2.12, bias add 4.08 µs | 3.17 → 21.61 |

**GEMM throughput.** The traced NVJET BF16 kernels achieved 315 and 136 TFLOP/s for S and 568 and 314 TFLOP/s for M's pre-attention and output projections at H1,024. Rates use 2MNK divided by the individual GEMM kernel duration. Each launch uses 128 CTAs of 384 threads on the 132-SM device. The grid alone would allow up to 96.97% of SMs to receive a CTA, so an explanation based solely on uncovered SMs does not account for this difference. S's output GEMM has only 0.537 GFLOPs. At peak it would finish in 0.54 µs, while the real kernel lasts 3.94 µs. The recorded kernel durations include startup, work and drain. The trace does not time those subphases independently. [Full NVJET symbols and launch grids](projection-launches.csv)

**Separate graph operations.** The ideal input projection combines normalization, GEMM and bias/SiLU. The deployed graph runs layer normalization, a GEMM with bias epilogue, and SiLU as three separate device nodes. For the output projection, the ideal combines normalization, gating, GEMM, residual and bias. The graph has five device nodes in sequence. Its D2D copy is exactly 1 MiB for S and 2 MiB for M, the size of the output-shaped residual tensor, and immediately precedes the GEMM. Individual global intermediates can remain in L2. The node trace measures their copy/operation time without resolving traffic across the HBM interface. Input projection implementation (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/dense-waits-20261210/source/hstu_poc/model.py:153`) · Output projection implementation (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/dense-waits-20261210/source/hstu_poc/model.py:162`)

**Other active operators.** At H1,024, M's K/V scatter takes 74.75 µs over sixteen `index_copy_` nodes versus 20.37 µs ideal. S's six scatters take 18.88 µs versus 3.83 µs ideal. Embedding adds 22.23 µs above SoL on S and 23.93 µs on M. Both are candidate-only operations; gathering the candidates for the scoring head adds about 1 µs per request. Cached forward and scatter (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/dense-waits-20261210/source/hstu_poc/model.py:205`) · [Measurements at every history](nonattention-phases.csv)

# Full-recompute request and attention SoL at batch 1

All six workloads use 1,024 candidate rows. History and candidates enter the native BF16 HSTU as a single sequence. M uses eight layers with four 256-dimensional heads. S uses three layers with four 128-dimensional heads. Each layer recomputes all Q, K and V. The producer loads BF16 operands with TMA on the same GPU as the two math warpgroups. No remote publication, FP8 conversion or helper-to-owner DSM transfer appears in this workflow.

## The released request model

Each operator is charged the largest of scheduled dense BF16 tensor work / 989.4 TFLOP/s, mandatory HBM bytes / 3.35 TB/s, SFU demand / 3.865 TOP/s and FP32 demand / 33.454 Tinst/s. One layer contains an input projection group, native attention and an output projection group. Embedding, the candidate gather and scoring head are on the request path. The two modeled host notifications cost 1.2 µs each. The total is the sum along these sequential dependencies. The plotted rate uses useful Tensor Core work divided by that total. All six summed SoLs, speeds, byte counts and both FLOP counts reproduce the frozen release. [Per-case values](cases.csv) · [Per-operator timeline and four resource times](operations.csv)

| Model / history | Released request / SoL (µs) | Attention SoL per layer (µs) | Limiting modeled resource | Both projection groups, all layers (µs SoL) |
|---|---:|---:|---|---:|
| S / 512 | 232.4 / 26.3 | 1.88 | HBM | 15.87 |
| S / 1,024 | 272.2 / 37.2 | 3.66 | Tensor | 21.01 |
| S / 2,048 | 359.6 / 64.9 | 9.22 | Tensor | 31.27 |
| M / 512 | 772.5 / 176.2 | 3.76 | HBM | 139.25 |
| M / 1,024 | 965.2 / 250.2 | 7.33 | Tensor | 183.99 |
| M / 2,048 | 1,417.5 / 430.1 | 18.45 | Tensor | 273.48 |

The attention HBM demand includes one BF16 read each of Q, K and V and one BF16 output write. It equals 8 × (history + candidates) × heads × head dimension bytes per layer at B1. Physical staging can repeatedly load an operand for different output CTAs with some cache reuse. The HBM terms are modeled byte volumes. At H512, the measured kernel can be limited by a sparse math grid even though the aggregate model's largest term is HBM.

## Native tile work and the size of the math grid

A query owner covers 128 query rows in one head. Each QK and PV visits dense key rectangles 128 rows wide for S or 64 rows wide for M. All six kernels select the non-overlap consumer branch. Each visited rectangle issues 4 × 128 × key tile height × head dimension = **8,388,608 BF16 Tensor Core FLOPs** across QK and PV. The 132-CTA persistent grid initially maps CTA IDs to heads and query tiles in reverse query order within a head. Only 48, 64 or 96 CTAs have valid output tiles at H512, H1,024 or H2,048. Each of those CTAs owns just one query output tile. Both math warpgroups are in that CTA on one SM. The other launched CTAs have no valid output tile for these six cases. Native grid and tile validity (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-cluster/build/bfreg80/objects/128/attn/hstu_hopper/tile_scheduler.hpp:115`) · Launch parameters (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-cluster/build/bfreg80/objects/128/attn/hstu_hopper/hstu_fwd_launch_template.h:116`)

For H history, C candidates and query height Mq=128, the useful number of score pairs per head is H(H+1)/2 + C(H+1). Since Q and K both begin at history row zero, candidate query tiles visit every history tile and only their own 128-row candidate block. A later candidate owner jumps directly to history after its diagonal candidate block. That block has 128 valid candidate-to-self entries. No candidate owner visits a completely masked candidate rectangle in the six workloads. The scheduled pair count per head is H(H+Mq)/2 + C(H+Mq). Its excess (Mq−1)(H/2+C) comes from causal padding in history query blocks and off-diagonal entries within the candidates' diagonal blocks. The retained masked fractions of scheduled pair work are 19.84%, 11.02%, and 5.84% at the three histories. The released SoL already includes every scheduled rectangle. Native bounds and jump predicate (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-cluster/build/bfreg80/objects/128/attn/hstu_hopper/hstu_fwd_kernel.h:147`) · Consumer tile loop (`/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/fp8-cluster/build/bfreg80/objects/128/attn/hstu_hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp:1318`) · [Every owner and visited tile ID](owner-work.csv)

| Model / H | Valid owners | Useful / scheduled attention GFLOPs per layer | Scheduled key rectangles for a busiest owner | Tensor-only floor of that owner at reference clock (µs) | Floor at 1.98 GHz (µs) |
|---|---:|---:|---:|---:|---:|
| S / 512 | 48 | 1.345 / 1.678 | 5 | 5.60 | 5.17 |
| S / 1,024 | 64 | 3.224 / 3.624 | 9 | 10.07 | 9.31 |
| S / 2,048 | 96 | 8.594 / 9.127 | 17 | 19.03 | 17.58 |
| M / 512 | 48 | 2.690 / 3.355 | 10 | 11.19 | 10.34 |
| M / 1,024 | 64 | 6.449 / 7.248 | 18 | 20.14 | 18.62 |
| M / 2,048 | 96 | 17.188 / 18.254 | 34 | 38.05 | 35.17 |

The busiest owner has (H + 128) / key tile height key rectangles and stays on one SM. The reference bound divides that owner's issued Tensor FLOPs by one SM's share of the release peak, 989.4 / 132 = 7.495 TFLOP/s. Its 1.98 GHz sensitivity uses 4,096 issued FLOPs/clock/SM and the H100 device-property ceiling. These are bounds at specified clocks. Finite TMA service, barriers, scaling, masking, SiLU, casting, output writeback and idle intervals can lengthen the native kernel. Kernel tracing can identify exposed phase times. Summing wall times across CTAs or across a producer and two concurrent consumers would double-count overlap.

## Provenance

Each selected BF16 library SHA-256 was read from the Eos shared object and compared to the native control job and roofline row. The selected register budgets for S were 24/240, 80/208 and 24/240. M used 80/208, 80/208 and 64/216. All raw selected samples were recovered from job 6864701 with three blocks of 48 host-timed replays per case. Their means equal the release. In each block the selected graph executed all layers, and its 8,192 BF16 scores agreed bitwise with the stock reference. Separate native attention-only measurements at H1,024 gave 22.70 µs for S and 34.14 µs for M in that job. [Original request receipts and binary hashes](release-blocks.csv) · [H1,024 attention-only receipts](release-isolated-H1024.csv)

## Measured attention and the owner bound

Measured medians of the unmodified kernel at H512/H1,024/H2,048 are **14.46/20.61/35.01 µs for S** and **21.68/32.35/54.94 µs for M**. The excess of the longest owner's tensor-only floor above the published ideal, as a share of (measured − ideal), is **29/38/38% for S** and **41/51/54% for M** at the release reference clock. Repeating the calculation at the device-reported 1.98 GHz ceiling gives **26/33/32% for S** and **37/45/46% for M**. This establishes the portion that the retained grid and tile ownership alone make unavoidable under the specified clock and tile count. Dynamic instruction ranges and their overlap cannot be assigned additional independent percentages from these two bounds. [Measured/floor comparison](native-attention-bound.csv) · [Device properties](../request/hardware.csv)

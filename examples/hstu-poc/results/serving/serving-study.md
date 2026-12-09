# HSTU serving throughput with remote KV storage

Each arrival represents one user scoring 256 candidates. The inference GPU fetches the user’s full cached history from remote host memory over InfiniBand. The curve gives the highest measured completion rate that met each p99 latency budget in a majority of five runs with zero observed request errors in every qualifying run.

![Stable requests per second versus p99 latency target for S, M and L](serving_capacity.png)

Dots mark the tightest measured p99 budget with a qualifying load. A blank entry means none of the tested loads qualified. Each horizontal segment uses the same measured operating point until a faster one qualifies. Rates are per inference GPU and its matched NIC.

## Measured capacity

| Model | History tokens | Tightest supported p99 (ms) | 10 ms (req/s) | 100 ms (req/s) | 1 s (req/s) | 2 s (req/s) |
|---|---:|---:|---:|---:|---:|---:|
| S | 1,024 | 0.345 | 7,065.7 | 7,451.9 | 7,451.9 | 7,451.9 |
| S | 4,096 | 0.620 | 1,570.2 | 1,935.1 | 1,935.1 | 1,935.1 |
| S | 8,192 | 1.178 | 707.8 | 970.3 | 970.3 | 970.3 |
| S | 16,384 | 2.491 | 265.3 | 473.3 | 481.5 | 481.5 |
| S | 32,768 | 5.293 | 48.8 | 220.3 | 236.6 | 236.6 |
| M | 1,024 | 0.815 | 1,177.8 | 1,457.1 | 1,457.1 | 1,457.1 |
| M | 4,096 | 3.293 | 143.0 | 349.0 | 355.9 | 355.9 |
| M | 8,192 | 7.014 | 14.2 | 146.9 | 177.0 | 177.0 |
| M | 16,384 | 13.944 | — | 73.0 | 85.6 | 85.6 |
| M | 32,768 | 27.799 | — | 27.2 | 44.0 | 44.0 |
| L | 1,024 | 1.553 | 478.4 | 725.1 | 728.0 | 728.0 |
| L | 4,096 | 7.017 | 14.2 | 146.9 | 177.0 | 177.0 |
| L | 8,192 | 13.946 | — | 73.0 | 85.6 | 85.6 |
| L | 16,384 | 27.808 | — | 27.2 | 44.0 | 44.0 |
| L | 32,768 | 55.504 | — | 4.6 | 21.9 | 21.9 |

## What limited the curves

| Serving path | Repeated runs | Requests sent / completed (including warm-up) | Runs with request errors | Runs outside stability bounds |
|---|---:|---:|---:|---:|
| Per-tile CPU verbs | 2,395 | 9,799,900 / 9,799,900 | 0 | 469 |
| Whole-layer CPU verbs | 1,030 | 4,808,680 / 4,808,680 | 0 | 183 |

Every completed per-tile confirmation run recorded zero request errors. The lower ends of the curves therefore mark where the measured p99 or stability criterion ceased to qualify. The experiment did not observe a latency at which outputs started failing.

The load refinement added 180 per-tile runs. For the 10, 100 and 1,000 ms budgets, each of two rounds tested the geometric midpoint between the highest qualifying offered rate and its next tested neighbor when their ratio exceeded 1.15. Each new load used five seeds per policy and a paired whole-layer control. These runs used a separate two-node allocation with the same GPU/NIC indices. The resulting rates retain the same majority rule.

For S at 1,024 tokens, at least 1% of batches reached the cap of eight in a majority of repeats at one or more high loads. Those loads also tested batch caps of four and sixteen at X=16, with five seeds and both fetch paths. These policies are included in the capacity curves.

## Per-tile and whole-layer waits at a 100 ms budget

The per-tile path publishes progress for each request and layer through GDRCopy. The attention kernel waits directly on that progress before reading a tile. The control uses the same CPU verbs transport with a GPU relay and a whole-layer wait. The control uses the best screened per-tile policy at each load, so this compares a matched configuration with the tuned per-tile envelope. Model, candidate IDs, arrival seeds, absolute offered rates and GPU/NIC assignment are paired.

| Model | History tokens | Per-tile req/s | Whole-layer req/s | Per-tile X / batch cap | Observed mean batch at selected point |
|---|---:|---:|---:|---:|---:|
| S | 1,024 | 7,451.9 | 7,587.5 | 16 / 4 | 3.25 |
| S | 4,096 | 1,935.1 | 1,944.4 | 8 / 8 | 1.88 |
| S | 8,192 | 970.3 | 974.3 | 4 / 4 | 1.01 |
| S | 16,384 | 473.3 | 476.4 | 16 / 8 | 1.00 |
| S | 32,768 | 220.3 | 220.3 | 8 / 8 | 1.00 |
| M | 1,024 | 1,457.1 | 1,459.5 | 8 / 8 | 1.83 |
| M | 4,096 | 349.0 | 349.0 | 16 / 8 | 1.00 |
| M | 8,192 | 146.9 | 146.9 | 4 / 4 | 1.00 |
| M | 16,384 | 73.0 | 73.0 | 4 / 4 | 1.00 |
| M | 32,768 | 27.2 | 24.8 | 4 / 4 | 1.00 |
| L | 1,024 | 725.1 | 727.6 | 8 / 8 | 1.05 |
| L | 4,096 | 146.9 | 146.9 | 8 / 8 | 1.00 |
| L | 8,192 | 73.0 | 73.0 | 16 / 8 | 1.00 |
| L | 16,384 | 27.2 | 24.8 | 8 / 8 | 1.00 |
| L | 32,768 | 4.6 | 4.6 | 8 / 8 | 1.00 |

At 1% offered load, per-tile waiting gave a lower median run p99 in 15 of 15 matched cases. The median relative change across cases was -2.4%. Each pair used the same X, batch cap and arrival seeds. [Low-load p99 by case](low_load_p99.csv)

At 100 ms, the median change in supported throughput across 15 cases was +0.0% for per-tile relative to whole-layer waiting. The case-level changes ranged from -1.8% to +9.6%. These are differences on the measured load grid.

## In-flight requests and auto-batching

At each matched load, X=1 admits one request through GPU completion. The B=1 control admits the screened number of concurrent requests and runs one at a time on the GPU. Auto uses the same X and enables server-side batching. The examples below use 90% of each cell’s calibrated ceiling. Each p99 is the median of five run-level p99s, including overloaded runs. The last column gives the number of stable, error-free runs for each policy in the same order.

| Case | Offered req/s | Auto X / batch cap | X=1 p99 (ms) | B=1 p99 (ms) | Auto p99 (ms) | Auto mean batch | Stable runs (of 5) |
|---|---:|---:|---:|---:|---:|---:|---|
| S, 1,024 | 7,066.7 | 8 / 8 | 4137.13 | 3165.02 | 5.58 | 1.86 | 0 / 0 / 5 |
| M, 4,096 | 331.3 | 16 / 8 | 71.83 | 56.66 | 56.67 | 1.00 | 5 / 5 / 5 |
| L, 32,768 | 20.7 | 4 / 4 | 428.57 | 426.59 | 426.56 | 1.00 | 3 / 3 / 3 |

The [matched controls](concurrency_controls.csv) cover all 15 cells at 45%, 90% and 98% load. When the screened policy selects X=1, the policies coincide.

## Measurement

- **Inputs.** Random-weight BF16 HSTU models S (3 layers, 512 hidden), M (8, 1,024) and L (8, 2,048). The CPU load generator schedules one arrival at a time inside the serving process. It draws Poisson arrival times conditional on a fixed request count in each window. The measured latency runs from scheduled arrival through queueing, remote fetch and GPU forward to host observation of completion. Each run includes the output check in the timed path. External RPC overhead is outside the timing.
- **Serving.** X bounds requests admitted to ring slots through GPU completion. Additional arrivals wait in the FIFO and contribute to p99. When the GPU is idle it can start a single request immediately. It can combine consecutive slots into power-of-two batches up to the selected cap. Two batches can be outstanding on the GPU. Each case screens X ∈ {1, 2, 4, 8, 16}, subject to memory, with batching enabled or capped at one. A separate arrival seed screens at 45%, 88% and 100% of the lower of the NIC and resident-compute ceilings.
- **Rates and repeats.** Twelve offered rates span 1%–103% of the estimated ceiling. Five arrival seeds confirm the shortlisted policies, with additional X=1 and batch-cap=1 controls at three loads. The throughput denominator includes the entire measured arrival window and time to drain its last completion. A run must drain all arrivals, achieve ≥97% of its offered rate, and limit second-half p99 growth to the larger of two nominal service intervals and 1% of the observation window. Windows run for at least 5 s and target 220 measured requests, or 120 at the lightest load. Reported capacities are bounds on this finite load and policy grid.
- **Acceptance.** At one load and policy, at least three of five runs must be stable, record zero errors and meet the stated p99 target. The reported rate is the third-highest completion rate among these same runs. A request may exceed the p99 budget and still return a correct output. Short sparse-load samples limit the precision of the tightest cutoffs.
- **Correctness.** Histories alternate on every ring revolution. Every request’s BF16 output is compared with a precomputed forward using stock attention and a fully landed, byte-verified remote history. Each slot’s two histories must yield distinguishable outputs. A delayed-producer check poisons the slots and starts a consumer before posting any reads, including multi-user batches and slot reuse.
- **Placement.** Two Eos DGX H100 nodes serve as inference and remote host-memory storage. Each lane uses one H100 and one paired NIC with four verbs queue pairs. Up to eight experiments run concurrently on separate GPU/NIC pairs, sharing node memory bandwidth and fabric. The curves measure this placement.

The [full target table](capacity_by_target.csv), [exact step boundaries](capacity_breakpoints.csv) and [individual runs](confirmation_runs.csv) retain the selected concurrency, batch cap and observed run counts.

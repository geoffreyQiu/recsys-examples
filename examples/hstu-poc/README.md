# Remote history KV for HSTU inference

This proof of concept measures the latency of one recommendation request on an H100. An inference GPU either rebuilds each user’s history or pulls its cached keys and values from a second server’s host memory over 400 Gb/s InfiniBand. The BF16 fetch study transfers BF16 history K/V and consumes it directly in BF16 attention. The companion FP8 study transfers compressed history and decodes it on the GPU. Both compare against full BF16 recompute on the same candidates. The study covers three model sizes, batches of 1–32 users, and histories of 512–32,768 tokens per user.

**Model M with four users and 4,096 history tokens illustrates the decision.** At 1,024 candidates per user, fetching BF16 history took 10.964 ms and recompute took 8.989 ms. Storing the history in FP8 reduced the fetch to 5.649 ms against an 8.954 ms BF16 recompute control in that campaign. The same CPU-verbs transport and per-tile waits were used for both fetch measurements. [Results and figures](docs/results.md) · [Results PDF](docs/results.pdf)

| Purpose | Entry point |
|---|---|
| Build, run and check the implementation | [Plain-run implementation](plain/README.md) |
| Understand the transfer, completion and attention dependency | [Per-tile walkthrough](docs/per-tile-walkthrough.md) · [RDMA mechanisms](docs/rdma-101.md) |
| Compare BF16 break-even, causes, implementations and rooflines | [BF16 remote KV fetch study at 256, 1,024 and 2,048 candidates](results/bf16/README.md) |
| Inspect FP8 accuracy, transport choices and kernel performance | [Numerical checks](results/fp8/c1024/accuracy/README.md) · [FP8 matrices and rooflines](results/fp8/c1024/README.md) |
| Diagnose an individual attention kernel | [BF16 per-tile timeline](results/profiles/bf16-tile-wait/b4/m-b4-4k-warpgroup-waits.pdf) · [FP8 fetch](results/profiles/fp8-fetch/fp8-b1-gap.pdf) · [Full recompute](results/profiles/bf16-recompute/bf16-recompute-b1.pdf) |
| Locate original observations and captures | [Eos archive](docs/archive.md) |

The reported latency starts before request submission and ends when the candidate scores are ready on the GPU. Input staging, graph capture and output transfer to the host occur outside that interval. Comparisons use the measured shape, KV precision and implementation designated in each figure.

The overview figure can be regenerated from the checked-in CSVs with `python tools/report/candidate_comparison.py` (Matplotlib). Render its eight-page report with `python tools/report/render.py` (Python-Markdown and WeasyPrint).

## Repository layout

| Directory | Contents |
|---|---|
| [plain/](plain/README.md) | Release build, BF16 and FP8 benchmark entry points, fused kernels, frozen dispatch policies and correctness tests |
| [hstu_poc/](hstu_poc/), [attn/](attn/) and [csrc/](csrc/) | HSTU model and KV sources, Hopper attention, native RDMA transports |
| [bench/](bench/) and [scripts/](scripts/) | Isolated request harness, original 256-candidate grid and two-node launcher |
| [results/](results/README.md) | Measurements organized by history precision and candidate count, followed by matched kernel profiles |
| [docs/](docs/results.md) and [tools/](tools/) | Technical report and diagrams, roofline models, figure generators and evidence checks |

From this directory, run `python3 tools/verify_release.py` to verify the packaged measurements, model identities, trace anchors and local documentation links.

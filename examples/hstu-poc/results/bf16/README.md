# BF16 remote KV fetch versus full recompute

The storage node holds BF16 history K/V in registered host memory. Fetch reads those bytes over one 400 Gb/s InfiniBand link into H100 memory, where BF16 attention consumes them directly. Full recompute rebuilds the history on the H100 and scores the same candidates. All measurements below use isolated CUDA Graph requests.

| Candidates per user | Measured transport comparisons | Results |
|---:|---:|---|
| 256 | 214 feasible shapes | [Transport timings and paired cause controls](c256/README.md) · [Dense S/M/L rooflines](c256/roofline/README.md) |
| 1,024 | 216 shapes | [Six figures](c1024/plain-c1024.pdf) · [Measurements and controls](c1024/README.md) |
| 2,048 | 216 shapes | [Six figures](c2048/plain-c2048.pdf) · [Measurements and controls](c2048/README.md) |

The coarse grids cover S/M/L, six batch sizes from 1 to 32, and twelve history lengths from 512 to 32,768. At 256 candidates, the original 40 GiB window excluded L/B32 with 24,576 and 32,768 history tokens. All three campaigns compare basic CPU verbs, CPU per-tile verbs without a GPU relay, and raw GPU per-tile GDAKI. The dense fetch rooflines use CPU per-tile verbs throughout. [Cross-campaign report](../../docs/results.md)

The [BF16 launch instructions](../../plain/README.md#run-bf16-fetch-and-recompute) reproduce a single shape or the full sweeps. The [measured CTA timelines](../profiles/bf16-tile-wait/README.md) show when tile readiness permits attention to start. A [supplementary single-stream GDAKI comparison](c256/single-stream/README.md) measures the effect of changing the GPU posting and completion path at 256 candidates.

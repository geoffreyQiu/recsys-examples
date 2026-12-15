# Batch-one BF16 recompute on H100

S and M each cover 1,024 candidates and histories of 512, 1,024 and 2,048. The native release anchors match the binaries and register caps of the published [request rooflines](../../fp8/c1024/roof/speed-rooflines.pdf).

The input and output projections produce the largest aggregate operator gap in all six cases. Only 48, 64 and 96 of the 132 attention CTAs compute output tiles. The longest measured consumer phase is scale/mask/SiLU/cast on S and QK/PV issue and retirement on M.

The uninstrumented binary supplies absolute request and kernel latencies. CTA/SM envelopes establish output ownership. Sparse probes measure operation classes in separate replays. Detailed instrumentation resolves ordering and changes execution time. Elapsed ranges on overlapping lanes cannot be added as independent contributions to the request critical path.

[Report](bf16-recompute-b1.pdf) · [Six measured timelines](attention/attention-timelines.pdf) · [Phase breakdown](breakdown.csv) · [Stock request observations](request/summary.csv) · [Release anchor checks](release-check.csv) · [Trace method](attention/METHOD.md) · [Operator model](model/METHOD.md) · [Reproduction](REPRODUCE.md)

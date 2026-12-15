# Batch-one FP8 fetch on H100

S and M each cover 1,024 candidates and histories of 512, 1,024 and 2,048. The native release anchors match the binaries and register caps of the published [request rooflines](../../fp8/c1024/roof/speed-rooflines.pdf).

Pre-delivering history removes 3.7–10.3 µs of exposed delivery in paired host measurements. Most of the request gap remains with all packed KV ready before dispatch. The traces separate the decoder, local operand waits and math on the busiest attention CTAs.

The uninstrumented binary supplies absolute request and kernel latencies. CTA/SM envelopes establish output ownership. Sparse probes measure operation classes in separate replays. Detailed instrumentation resolves ordering and changes execution time. Elapsed ranges on overlapping lanes cannot be added as independent contributions to the request critical path.

[Report](fp8-b1-gap.pdf) · [Six measured timelines](attention/attention-timelines.pdf) · [Phase breakdown](stock-request-groups.csv) · [Stock request observations](request/summary.csv) · [Release anchor checks](release-check.csv) · [Trace method](attention/METHOD.md) · [Operator model](model/METHOD.md) · [Reproduction](REPRODUCE.md)

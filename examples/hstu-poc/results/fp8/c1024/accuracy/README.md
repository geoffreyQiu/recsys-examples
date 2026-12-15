# FP8 representation and error

The released format uses one FP32 scale per token and head, independently for K and V. The independent E4M3FN encoder comparison covers 8,298,176 stored bytes each on CPU and GPU, including ties, subnormals, signed zero and padded tails. [Codec checks](codec-checks.csv)

Quantization-only error compares native BF16 attention on original KV with native BF16 attention on independently dequantized KV. Implementation error compares the fused kernel and native attention on identical dequantized inputs. Legacy kernel results in the format study are tagged by input and history split. Final released kernel families were checked separately with delayed GPU and system-scope publication. [Attention and KV error distributions](attention-errors.csv) · [Multilayer score errors](multilayer-errors.csv) · [Release readiness gates](../readiness-gates.csv)

| M scale group, tokens per head | Median quantization-only relative L2 | Worst quantization-only relative L2 |
|---:|---:|---:|
| 1 | 0.326% | 0.520% |
| 16 | 0.301% | 0.524% |
| 64 | 0.293% | 0.538% |

The M sample spans three seeds, three layers and three histories with random POC weights. At M/B4/H4,096, grouping by 16 reduces scale bytes by 93.75% and total payload by 1.44%. All published release timings use group 1. [Physical pilot records](physical-pilots.csv) · [Publication checks](delayed-publication.csv)

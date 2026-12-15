# Plain-run measurements

The [BF16 remote KV fetch study](bf16/README.md) covers all three candidate counts. The [cross-workload report](../docs/results.md) also compares BF16 fetch with FP8 storage. Each campaign below has its own timing boundary, measured comparison and reproduction inputs. Candidate counts are per user.

| Remote history format | Candidates | Campaign |
|---|---:|---|
| BF16 | 256 | [Coarse transport matrix, matched cause controls and dense rooflines](bf16/c256/README.md) |
| BF16 | 1,024 | [Six figures, observations and controls](bf16/c1024/README.md) |
| BF16 | 2,048 | [Six figures, observations and controls](bf16/c2048/README.md) |
| FP8 E4M3FN with BF16 attention | 1,024 | [Matched register study, three transport timings, rooflines and accuracy](fp8/c1024/README.md) |

## Kernel and request profiles

| Diagnostic | Evidence |
|---|---|
| BF16 tile readiness, warpgroup waiting and overlap | [M/B4 and S/M/L at B1](profiles/bf16-tile-wait/README.md) |
| FP8 fused fetch at short histories | [S and M, B1, 512–2,048 history tokens](profiles/fp8-fetch/README.md) |
| Full recompute at the same shapes | [Request breakdown and measured CTA/SM timelines](profiles/bf16-recompute/README.md) |

The [analysis commands](../tools/plain_results/README.md) regenerate the larger-candidate figures and validate the evidence. Raw native captures and superseded experiments have a separate [Eos index](../docs/archive.md).

[H100 release checks](verification/README.md) cover the packaged build and launch paths.

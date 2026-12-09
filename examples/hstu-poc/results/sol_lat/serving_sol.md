M/D/1 at 90% load: mean 5.50 S, p99 22.8 S (median of 5 runs of 2 M requests)

| config | history | NIC ceiling | GPU ceiling (fetch) | recompute SoL ceiling | fetch at p99 ≤ 100 ms, SoL (M/D/1) | fetch latency at 90% load, mean / p99 | measured fetch: sustained / p99 ≤ 100 ms | recompute SoL ÷ measured (sustained) |
|---|---|---|---|---|---|---|---|---|
| M | 1k | 1,481 /s | 26,311 /s | 7,144 /s | 1,465 /s | 3.7 / 15 ms | 1,464 / 1,458 /s | 3.0× |
| M | 4k | 370 /s | 14,694 /s | 1,430 /s | 346 /s | 14.9 / 62 ms | 362 / 364 /s | 2.5× |
| M | 16k | 93 /s | 5,312 /s | 165 /s | 68 /s | 59.4 / 246 ms | 90 / 64 /s | 1.9× |
| M | 32k | 46 /s | 2,869 /s | 48 /s | 24 /s | 118.9 / 493 ms | 46 / 18 /s | 1.7× |
| L | 1k | 740 /s | 8,470 /s | 2,040 /s | 721 /s | 7.4 / 31 ms | 731 / 729 /s | 2.4× |
| L | 4k | 185 /s | 5,613 /s | 473 /s | 160 /s | 29.7 / 123 ms | 184 / 147 /s | 2.5× |
| L | 16k | 46 /s | 2,389 /s | 67 /s | 24 /s | 118.9 / 493 ms | 46 / 18 /s | 1.8× |
| L | 32k | 23 /s | 1,353 /s | 21 /s | 4 /s | 237.7 / 985 ms | 16 / – /s | 1.8× |

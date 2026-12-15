# Remote FP8 KV with 1,024 candidates

Historical K and V use E4M3FN and separate FP32 scales per token and head. Each native query output tile keeps one owner CTA. Owners decode privately or consume a decoded tile from cluster shared memory according to the frozen route. Candidate attention and full recompute use BF16. Each paired full-recompute control uses the register caps of the fetch implementation being compared.

| Figure | Measurements and interpretation |
|---|---|
| [Break-even](breakeven/breakeven-matrices.pdf) | [450 shapes per comparison](breakeven/breakeven-matrices.csv). CPU per-tile wins at 417 shapes. The fastest of three physical transports wins at 418. |
| [Packed-payload floor](breakeven/causes.pdf) | [Per-shape bounds and six pre-delivery controls](breakeven/causes.csv). In all 33 CPU-tile losses, the peak-bandwidth wire floor fits inside measured recompute time. Further causal attribution needs matched controls. |
| [Fastest implementation versus basic CPU verbs](fastest/fastest-vs-basic.pdf) | [Three measured transport timings](fastest/fastest-vs-basic.csv). With the 0.46% tie preference, basic, CPU per-tile and raw GDAKI win at 8, 417 and 25 shapes. Strict mean winners are 5, 384 and 61. |
| [18 speed rooflines](roof/speed-rooflines.pdf) | [Plotted values](roof/speed-rooflines.csv) and [model](roof/roofline-method.md). Each model and batch has 25 measured and 253 modeled histories. Fetch measurements use the CPU per-tile path. |

The grid covers S, M and L, six powers-of-two batches from 1 to 32 and histories from 512 to 32,768. Final physical request measurements use three independent held-out blocks. The median FP8 fetch achieves 87.12% of modeled request SoL. The end-to-end median improvement against the preceding on-chip release is 4.22% with equal weighting of shapes. [Matched request ablations](paired-comparison.csv) · [Ablation summary](comparison-summary.csv)

The three transports use the same FP8 decoder configuration at 87 shapes. Other shapes compare complete installed combinations of decoder and transport. The held-out records identify captured routes, the native binaries and block timings. [Transport measurements](transport-full/transport-heldout.csv) · [Per-block receipts](transport-full/transport-heldout-blocks.csv) · [BF16 controls](recompute-final-controls.csv)

[Request observations](observations.csv) · [Whole-grid model routing](policy-grid.csv) · [Frozen choices](selection.json) · [Accuracy and storage validation](accuracy/README.md) · [Final delayed-readiness checks](readiness-gates.csv) · [Raw archive](raw-archive.csv) · [Transport archive](transport-full/transport-archive.csv) · [Reproduction](../../../tools/plain_results/README.md)

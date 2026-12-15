# When does fetching history KV beat full recompute?

A request scores 256 candidates per user on one H100 SXM. Full recompute rebuilds the history on the GPU. Fetch reads BF16 history K/V from a remote host-memory pool over one 400 Gb/s InfiniBand link. CPU verbs posts the reads, and attention consumes incoming tiles as their progress is published directly to GPU memory. The comparison uses isolated CUDA graph replays and measures host issue to score completion. [Plain-run implementation](../../../../docs/results.md) · [Speed-of-light model](../../../../docs/sol.md)

At **Model M, four users and 4,096 tokens per user**, the 512 MiB payload alone takes **10.806 ms** at peak link bandwidth. The dense sweep measured **10.919 ms** for fetch and **7.366 ms** for full recompute. Even eliminating every fetch overhead would leave the transfer slower at this shape. The ordering reverses as history grows: payload increases linearly, while full recompute also incurs quadratic causal attention work. [Model M curve data](figures/m-roofline-hbm-dense-grid.csv)

## Measured upper crossovers

Each interval brackets the last measured transition from recompute leading to fetch leading at batch four. The tie interpolates the difference between the two mean request latencies. Model S changes lead three times near its upper crossover. Each model was measured in one allocation. [S measurements](figures/s-roofline-hbm-dense-grid.md) · [M measurements](figures/m-roofline-hbm-dense-grid.md) · [L measurements](figures/l-roofline-hbm-dense-grid.md)

| Model | Histories tested per batch | B=4 measured bracket, tokens/user | Interpolated tie | Dense roofline |
|---|---:|---:|---:|---|
| S | 48 | 12,544–12,800 | 12,604 | [PDF](figures/s-roofline-hbm-dense-grid.pdf) · [PNG](figures/s-roofline-hbm-dense-grid.png) |
| M | 39 | 13,568–13,824 | 13,816 | [PDF](figures/m-roofline-hbm-dense-grid.pdf) · [PNG](figures/m-roofline-hbm-dense-grid.png) |
| L | 55 | 9,216–9,472 | 9,296 | [PDF](figures/l-roofline-hbm-dense-grid.pdf) · [PNG](figures/l-roofline-hbm-dense-grid.png) |

![Model M measured and modeled tensor rates, workload, latency crossover and bandwidth sensitivity](figures/m-roofline-hbm-dense-grid.png)

## Reading the six panels

- **A, C and D** use four users. A places tensor rate and work at the same arithmetic intensity. C emphasizes the work and D gives the measured latency bracket. Each workflow has its own tensor work $F$ and measured rate $R$. Its elapsed time is $F/R$. Equal decade spacing on the two log axes makes the vertical gap a latency ruler. A higher achieved TFLOP/s alone cannot identify the faster workflow.
- **B and E** show rates and work for batches of 1, 2, 4, 8, 16 and 32 users. HBM intensity is $F/D$, where $D$ includes modeled reads and writes for weights, intermediate activations and outputs. Fetch also charges the NIC deposit of history KV and the later attention read. Larger batches generally amortize weight reads. At batch four, fetch intensity falls with history while recompute intensity grows over most of the sweep. Model S at batch one is an exception: fetch intensity rises toward its long-history limit. [Per-model curves and exceptions](figures/s-roofline-hbm-dense-grid.md)
- **F** projects how the last crossover changes with ingress bandwidth. It reschedules fetch at the new bandwidth and retains the measured residual for each shape. For M at batch four, raising ingress from 49.685 GB/s to the 63 GB/s PCIe ceiling moves the projected tie to about **7,482** tokens. At a hypothetical **99.369 GB/s**, fetch leads at all tested M histories. That case requires a wider NIC-to-GPU path. Only the 49.685 GB/s configuration was measured. [Projection data](figures/m-roofline-hbm-dense-grid-bandwidth.csv)

**Where there is performance headroom.** At histories of at least 4,096, measured M fetch achieves 97.5–99.7% of its modeled request rate across the six batches. Recompute achieves 33.4–57.8%. The model assumes ideally fused operators, peak service rates and modeled traffic. The gap measures headroom against those assumptions. It does not isolate GPU occupancy or measure HBM traffic with hardware counters. [Model M results](figures/m-roofline-hbm-dense-grid.csv)

## From logical KV to modeled HBM traffic

The [batch-four figure guide](batch4.md) walks through the one-pass logical-KV roof, the latency-gap diagram and the dependency-aware HBM grid using 12 measured histories. These come from an earlier paired campaign. Its coarse B=4 crossover at 14,162 tokens and the dense sweep’s 13,816-token estimate use different measurements and history spacing.

## Reproduction

Run from `examples/hstu-poc`. Python 3.10+, NumPy and Matplotlib suffice to regenerate the six figures, their PDFs and PNGs, the curve CSVs and the per-model notes. The packaged plots were rendered with Matplotlib 3.9.4. Each dense table has 253 modeled histories per batch. Measured columns are populated only at tested histories.

```bash
python tools/roofline/batch4.py
for model in S M L; do
    python tools/roofline/dense.py --model "$model"
done
```

The [input data](data/) include individual host timing samples, exact means, iteration counts, payload bytes, validation results and publication sizes from the three dense sweeps. Each pair of workflow logs was checked to use the same inference GPU. Machine identifiers in the published extracts are represented by a job-local device label. The coarse inputs contain the M/B4 paired cells, timeline and kernel summaries, and the profile specializations used to recover attention tile sizes. [History grids](../../../../tools/roofline/dense_sweep.py) · [Operator and tile scheduler](../../../../tools/sol.py)

**Collecting fresh measurements.** Use the [POC runtime and build instructions](../../../../plain/README.md) on two H100/CX-7 nodes with GDRCopy and the Hopper attention extension. Plain runs use one inference GPU, four QPs, split posting, eight rotating remote user sets and no GPU relay. Each workflow warms up and replays a captured graph 8–64 times per shape. The sample timer excludes graph capture, request-input staging and score copy-out. All dense fetch shapes passed final-replay KV validation. The collection order is fetch followed by recompute. L/B32 requires a larger local and remote window for the four longest histories.

```bash
sbatch tools/roofline/measure.sbatch M
# After completion, substitute the new allocation ID.
python tools/roofline/dense.py --model M --job JOB_ID \
    --observations outputs/roofline/JOB_ID --out outputs/roofline/JOB_ID/figures
```

Submit from the POC directory with your site's partition and account. Both ranks need the POC and its runtime dependencies at the same paths. For Pyxis, set `ROOFLINE_IMAGE` and `ROOFLINE_MOUNTS` to your image and shared mounts. Set `ROOFLINE_WRAPPER` if the environment uses an entrypoint to configure the compiled extensions. The collector uses the POC’s existing `HPOC_BUILD_DIR`, `HPOC_ATTN_BUILD_DIR` and `HPOC_DOCA_LIB` configuration. Each new job writes a separate output directory. [Collector](../../../../tools/roofline/measure.py) · [Slurm launcher](../../../../tools/roofline/measure.sbatch)

**Native build provenance.** The archived benchmark build also contained a serving-only attention mode and a verbs submission entry point. The isolated fetch used the existing system-scope no-relay mode. The four native source differences from base commit `818c925` are preserved in the [measured-build patch](data/measured-native.patch) because they can affect compiled code layout. For a historical rebuild, apply the patch in a fresh checkout at the roofline commit, from the repository root, before building the POC extensions.

```bash
git apply examples/hstu-poc/results/bf16/c256/roofline/data/measured-native.patch
```

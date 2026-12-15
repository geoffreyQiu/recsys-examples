# Plain-run measurements and figures

Run from the POC root. The table verifier uses Python 3 and its standard library. The figure code also uses NumPy, Matplotlib and pypdf. The source under `profiles/` contains the original instrumented-kernel preparation, controls and trace exporters for the selected H100 cases. Historical Slurm capture scripts use the original Eos study and build paths.

## Rebuild the BF16 six-figure sets

Each command reads isolated observations and measured comparison matrices from the checkout, recalculates modeled HBM bytes and times, and writes the six-page PDF with numerical tables into the specified output directory.

```sh
python3 tools/plain_results/bf16/figures.py 1024 results/bf16/c1024 /tmp/bf16-c1024
python3 tools/plain_results/bf16/figures.py 2048 results/bf16/c2048 /tmp/bf16-c2048
```

The original per-replay data and paired publisher/deadline controls remain on Eos. To reclassify each cell from those captures, run the following command with the corresponding candidate count and campaign.

```sh
python3 tools/plain_results/bf16/matrices.py 1024 /lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/work/plain-c1024 /tmp/bf16-c1024-controls
```

## Rebuild the FP8 figures

The roofline and packed-wire-bound commands use only the published observations and frozen routing grid. The fastest and break-even commands also read the archived per-request samples through the raw indexes and verify hashes, the captured route and register pairs. These last two commands require the Eos archive mounted at the recorded locations. All results go to scratch output directories.

```sh
rel=results/fp8/c1024
python3 tools/plain_results/fp8/roof/render.py "$rel/observations.csv" "$rel/policy-grid.csv" /tmp/fp8-roof
python3 tools/plain_results/fp8/causes.py "$rel" results/profiles /tmp/fp8-causes
python3 tools/plain_results/fp8/fastest.py "$rel" --out /tmp/fp8-fastest
python3 tools/plain_results/fp8/breakeven.py "$rel" --out /tmp/fp8-breakeven
```

## Check the release

The verifier checks shape products, native control quotas and binary IDs, measured observation joins, roofline arithmetic, physical wire bounds, readiness checks and trace anchor identity. The checksums cover the curated campaign artifacts. The optional raw indexes identify the original native captures for a separate Eos audit.

```sh
python3 tools/plain_results/verify.py results
```

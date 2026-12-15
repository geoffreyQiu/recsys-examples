# Plain-run latency benchmarks

The [BF16 suite](../results/bf16/README.md) measures BF16 remote KV fetch and full recompute at 256, 1,024 and 2,048 candidates. For FP8, the published shape grid comprises S/M/L, six batch sizes, 25 measured histories, and 1,024 candidates. Each timed request starts before submission and ends when its output completes. CUDA Graph replay uses one inference GPU and eight rotating request variants. Startup, compilation, numerical comparisons and transport integrity checks happen outside the latency samples.

## Environment and source

Run commands from the POC root in the Eos H100 benchmark container. The tested stack uses PyTorch 26.07, CUDA 13.3, [CUTLASS at 571edeb](https://github.com/NVIDIA/cutlass/commit/571edeb2d0ac872a8392fc49285b156b07884b4e) and the FBGEMM HSTU package at d6249db5f885da62ef43d9d0b31e14e72972f264. The RDMA transports require GDRCopy, libibverbs, the NCCL build and its DOCA GPUNetIO library. The Eos launcher supplies the HSTU import path. For other installations, set `PYTHONPATH` to include FBGEMM's `fbgemm_gpu/experimental/hstu`, `HPOC_CUTLASS` to the CUTLASS checkout, `HPOC_NCCL_HOME` to its NCCL build and `HPOC_DOCA_LIB` to the directory containing `libhpoc_doca.so`.

`plain/run.sh` prepares the release in `build/plain`. Override `HPOC_PLAIN_CACHE` to use another shared writable directory. BF16 outputs default to `build/plain-runs`. A source manifest and a textual patch recover the benchmark-specific C++, CUDA and Python sources from the POC. The measurements used the f87d774 transport and the benchmark's host-sample capture and wait hooks. The optional bank verification callback executes after the timer. The materializer checks every input and output by SHA-256. If a later checkout changes a base file, the materializer can recover it from the local Git history. The BF16 transport benchmark builds its original stock attention separately from the instrumented source used to generate the fused FP8 kernel. Published runs loaded transport `ext_v20` (SHA-256 `500abfcd0ea92936759e4a112fc26ce11575ffbe5e568cc5363acd7e1b3cf059`) and stock attention `attn_v6` (`4e108257b60d9153c86a70b0a188f73f3aa3d4f3369810f8be635de87f9838e5`). Fresh runs build from source. Reproducing a binary byte-for-byte also depends on the toolchain and build paths.

A clean checkout can rebuild the DOCA shim inside the container before the first physical run. Set the NCCL path to the build whose libraries the container loads. The measured NCCL checkout was 351f33fd087e0c4d0cfb99f1c61dc13da7996c28.

```bash
export HPOC_NCCL_HOME=/lustre/fsw/coreai_devtech_all/junyiq/src/nccl/build
bash plain/build-doca.sh
```

The shim defaults to `build/doca/libhpoc_doca.so` under this checkout. To use the archived Eos library, export `HPOC_DOCA_LIB=/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/repos/recsys-examples/examples/hstu-poc/build/doca` before launching the job. The wrapper passes both settings to the ranks.

The external BF16 HSTU package can be built with the [reduced forward build](../tools/build-hstu-attn.sh). The two-node launcher accepts `HPOC_SITE_ROOT`, `IMG`, `HPOC_FBGEMM_HSTU`, `HPOC_CONTAINER_MOUNTS` and `HPOC_CONTAINER_WRAPPER` for site-specific locations.

## Selected implementations

| Runtime entry | Work |
|---|---|
| [BF16 physical benchmark](bf16/measure.py) | Reads BF16 K/V from remote host memory. Basic CPU verbs waits for each full layer. CPU per-tile verbs publishes progress from the CPU directly into GPU memory. With raw GDAKI, a GPU warp publishes progress for attention. |
| [BF16 cache and model](../hstu_poc/kvsource.py) · [Forward paths](../hstu_poc/model.py) | Fetch runs the candidate forward with transferred BF16 history. Full recompute processes the history and candidates locally. The resident-KV control starts with history already in GPU memory. |
| [Codec](fp8/codec.py) | Encodes K and V independently as E4M3FN and FP32 scales. The release uses one scale per token per head for each plane. Sixty-four encoded rows and scales form a wire record. |
| [FP8 transport](fp8/transport.py) | Places packed records directly in GPU memory using basic verbs, CPU verbs with system-scope per-tile progress and no GPU relay, or raw GDAKI with its pre-launched posting graph and device progress. The raw implementation measured here is `raw.pl.tile`. |
| [FP8 dispatcher](fp8/followup_dispatch.py) | Resolves the frozen transport/model/batch/history policy before capture. A query CTA owns its output tile throughout the history. The selected producers use CTA-private decoding or Hopper cluster shared memory for chosen history tiles. Decoded BF16 history tiles stay on chip. |
| [Matched BF16 control](fp8/registers/recompute.py) | Measures native BF16 recomputation and verifies output equality at the producer and math register quotas of the selected CPU per-tile FP8 implementation. |
| [Physical benchmark](fp8/physical.py) | Checks actual packed bytes, rotating inputs, the selected producer and wait mode in each captured layer, and output identity across comparable arms. Host samples and binary hashes are retained in the JSONL output. |

The compatibility templates provide the native emitter used in the measurements. The FP8 launchers select only the measured decoder families. Register quotas apply to both arms of the paired study. The physical three-transport matrices time the installed policy independently for each transport.

## Run BF16 fetch and recompute

From the POC root in a two-node Eos allocation, these commands measure Model M, batch 4, 4,096 history tokens and 1,024 candidates. The verbs run includes basic and no-relay per-tile waits at this coarse-grid shape. The raw run uses the pre-launched GPU posting graph (`raw.pl.tile`). The single-node reference runs full recompute and resident-GPU KV.

```bash
export HPOC_CANDIDATES=1024
scripts/srun2.sh -j "$JOB" -- bash plain/run.sh python plain/bf16/measure.py M verbs regular --batch 4 --history 4096
scripts/srun2.sh -j "$JOB" -- bash plain/run.sh python plain/bf16/measure.py M raw regular --batch 4 --history 4096
scripts/srun2.sh -j "$JOB" -1 -- bash plain/run.sh python plain/bf16/measure.py M reference regular --batch 4 --history 4096
```

Set `HPOC_CANDIDATES=2048` for the 2,048-candidate campaign. Omit the batch and history filters for each model’s complete sweep. Model L also requires the `extended` phase for both physical fetch backends at the large L/B32 shapes. Outputs under `$HPOC_RUN_OUTPUT/c1024` and `c2048` support resuming completed cases. The separate [256-candidate coarse grid](../bench/c256/final_grid.sh) runs with `bash bench/c256/final_grid.sh "$JOB"`. [Dense BF16 C256 collection](../results/bf16/c256/roofline/README.md#reproduction)

After collecting the full C1024 or C2048 grid, build the ideal-link controls with `plain/bf16/build_controls.py` and run `plain/bf16/controls.py deadlines M` and `plain/bf16/controls.py publisher M` on one GPU through the same launcher and candidate setting.

## Run FP8 fetch and matched recompute

Inside an existing Eos allocation, pass its Slurm ID as `$JOB`. The following commands use M, B1 and H1,024. Absolute paths to the CUTLASS repository and, when needed, the shared output directory should be visible inside the container. These examples assume the POC checkout is under the Eos launcher's shared mount. Each FP8 physical output path must be new.

```bash
export HPOC_CUTLASS=/lustre/fsw/coreai_devtech_all/junyiq/hstu-kv-rdma/repos/cutlass
scripts/srun2.sh -j "$JOB" -- bash plain/run.sh python plain/fp8/physical.py M build/plain-runs/m-b1-h1024-tile.jsonl --mode verbs.t4s.tile --batch 1 --history 1024
scripts/srun2.sh -j "$JOB" -- bash plain/run.sh python plain/fp8/physical.py M build/plain-runs/m-b1-h1024-basic.jsonl --mode verbs.b.5a --batch 1 --history 1024
scripts/srun2.sh -j "$JOB" -- bash plain/run.sh python plain/fp8/physical.py M build/plain-runs/m-b1-h1024-raw.jsonl --mode raw.pl.tile --batch 1 --history 1024
scripts/srun2.sh -j "$JOB" -1 -- bash plain/run.sh python plain/fp8/registers/recompute.py --model M --batch 1 --history 1024 --out build/plain-runs/m-b1-h1024-recompute.jsonl
```

Omit the batch and history filters to run the model grid. FP8 full-recompute output can be sharded with `--shard` and `--nshards`. The physical launch uses four queue pairs, 128-row minimum publications and three blocks per shape by default.

## Verification

* `bash plain/run.sh python plain/tests/check_sources.py` rebuilds the CUDA source inputs on CPU for all 27 released FP8 routes and 11 BF16 register pairs. It checks the hashes of the 32 distinct translation-unit trees, including CUTLASS cluster overrides, against the original H100 build directories.
* `python plain/fp8/check_codec.py --device cpu` checks packed codes, FP32 scales, padding, saturation, rounding and decoded values against an independent reference. The same command accepts `--device cuda`. It writes its verification record under `data/` in the working directory.
* `plain/fp8/validate.py --model M` and `plain/fp8/propagate.py M` compare the reference fused decoder to independently decoded BF16 and measure the difference from unquantized inputs. Run inside the H100 environment with `data/` in the working directory.
* `plain/fp8/registers/gates.py --manifest plain/fp8/selected.csv --shard 0 --nshards 1 --out build/plain-runs/readiness.jsonl` exercises all selected model/route combinations against delayed publication with poisoned landing buffers. Run on one H100 through the same environment. The physical comparison additionally checks every tested shape on the actual transport.
